"""Exact retrieval-time sums of common/residual document adapters.

P-RAG sums document *weight updates*. Averaging document routes and applying a
single Poly adapter is different because the A/B factor product is quadratic in
the route. This module preserves the sum, including the residual-squared term.

Capture each trained bank before unloading it, then use any same-architecture
``poly2cr`` model as the inference wrapper::

    banks["bank_0"] = capture_common_residual_bank(trained_model)
    # Other banks can be loaded and captured sequentially on the same backbone.
    model.eval()
    with retrieved_common_residual(
        model, banks, [("bank_0", "doc_a"), ("bank_1", "doc_b")]
    ):
        output = model.generate(**inputs, do_sample=False)

One retrieved document set is shared by every item in a generation batch. Use
one context per question when different questions retrieve different documents.
The context is for inference, is not thread safe, and must enclose the entire
generation call. It restores the original methods even if generation raises.
"""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import math
from types import MethodType
from typing import Mapping, Sequence, Tuple

import torch


def merged_common_residual_factors(common_a, common_b, residual_a, residual_b, q):
    """Return rank-at-most-2r factors for the unscaled sum of document updates.

    With ``A_d=Ac+q_d*Da`` and ``B_d=Bc+q_d*Db``, this returns ``A, B`` such that
    ``A @ B == sum(A_d @ B_d)`` in exact arithmetic. The caller must multiply
    the resulting update by the bank's original ``alpha / rank``; the doubled
    representation rank does not change that scale. Repeated routes count as
    repeated retrieved documents. This helper remains differentiable.
    """
    factors = (common_a, common_b, residual_a, residual_b)
    if not all(
        isinstance(value, torch.Tensor) and value.ndim == 2 for value in factors
    ):
        raise ValueError("Common and residual factors must be matrices")
    if common_a.shape != residual_a.shape or common_b.shape != residual_b.shape:
        raise ValueError("Common and residual factor shapes must match")
    if not common_a.shape[1] or common_a.shape[1] != common_b.shape[0]:
        raise ValueError("A and B must share a positive inner rank")
    if any(
        value.dtype != common_a.dtype or value.device != common_a.device
        for value in factors
    ) or not all(value.is_floating_point() for value in factors):
        raise ValueError("All factors must have the same floating dtype and device")
    q = torch.as_tensor(q, dtype=common_a.dtype, device=common_a.device)
    if q.ndim != 1 or q.numel() == 0 or not torch.isfinite(q).all().item():
        raise ValueError("q must be a finite, nonempty one-dimensional route vector")
    count = q.numel()
    first_moment = q.sum()
    second_moment = q.square().sum()
    a = torch.cat((common_a, residual_a), dim=1)
    b = torch.cat(
        (
            count * common_b + first_moment * residual_b,
            first_moment * common_b + second_moment * residual_b,
        ),
        dim=0,
    )
    return a, b


@dataclass(frozen=True)
class CommonResidualLayerBank:
    """Detached factors and document routes for one adapted linear layer."""

    common_a: torch.Tensor
    common_b: torch.Tensor
    residual_a: torch.Tensor
    residual_b: torch.Tensor
    q_by_document: Mapping[str, float]
    scaling: float


@dataclass(frozen=True)
class CommonResidualBank:
    """An adapter-only snapshot; no backbone weights or optimizer state."""

    document_ids: Tuple[str, ...]
    layers: Mapping[str, CommonResidualLayerBank]


def _common_residual_containers(model):
    # Keep the pure merge helper usable with torch alone, without importing MTTL.
    from .common_residual import CommonResidualLoRAContainer

    containers = {
        module.layer_name: module
        for module in model.modules()
        if isinstance(module, CommonResidualLoRAContainer)
    }
    if not containers:
        raise ValueError("Expected a model containing common/residual Poly layers")
    return containers


@torch.no_grad()
def capture_common_residual_bank(model, device="cpu"):
    """Copy all adaptation factors and known-document routes from a trained bank.

    CPU storage is the default so multiple banks can be captured sequentially
    without keeping multiple copies of the backbone or all banks on the GPU.
    Subsequent model updates or unloading do not alter the snapshot.
    """
    containers = _common_residual_containers(model)
    document_ids = None
    layers = {}
    for name, container in containers.items():
        selector = container.selector
        current_ids = tuple(selector.config.task_names or ())
        if not current_ids or len(set(current_ids)) != len(current_ids):
            raise ValueError("Bank document IDs must be nonempty and unique")
        if document_ids is None:
            document_ids = current_ids
        elif current_ids != document_ids:
            raise ValueError("Every bank layer must use the same document ID order")
        weights = selector._get_weights(task_names=list(current_ids))
        if tuple(weights.shape) != (len(current_ids), 1, 2):
            raise ValueError("Expected one split and two skills for every document")
        q = (weights[:, 0, 0] - weights[:, 0, 1]).detach().cpu().tolist()
        if not all(math.isfinite(value) for value in q):
            raise ValueError("Document routes must be finite")
        layers[name] = CommonResidualLayerBank(
            **{
                key: getattr(container, key).detach().to(device=device).clone()
                for key in ("common_a", "common_b", "residual_a", "residual_b")
            },
            q_by_document=dict(zip(current_ids, q)),
            scaling=float(container.scaling),
        )
    return CommonResidualBank(document_ids=document_ids, layers=layers)


def _prepare_retrieved_layers(containers, banks, retrieved_documents):
    grouped = defaultdict(list)
    for reference in retrieved_documents:
        if not isinstance(reference, (tuple, list)) or len(reference) != 2:
            raise ValueError("Each retrieval reference must be (bank_id, document_id)")
        bank_id, document_id = reference
        if bank_id not in banks:
            raise ValueError(f"Unknown adapter bank: {bank_id}")
        bank = banks[bank_id]
        if not isinstance(bank, CommonResidualBank):
            raise ValueError("Every bank must be a CommonResidualBank snapshot")
        if document_id not in bank.document_ids:
            raise ValueError(f"Unknown document {document_id} in bank {bank_id}")
        grouped[bank_id].append(document_id)
    if not grouped:
        raise ValueError("At least one retrieved document is required")

    prepared = {name: [] for name in containers}
    for bank_id, document_ids in grouped.items():
        bank = banks[bank_id]
        if set(bank.layers) != set(containers):
            raise ValueError(f"Bank {bank_id} target layers do not match the model")
        for name, container in containers.items():
            layer = bank.layers[name]
            if not math.isfinite(layer.scaling):
                raise ValueError("Adapter scaling must be finite")
            factors = []
            for key in ("common_a", "common_b", "residual_a", "residual_b"):
                value = getattr(layer, key)
                if value.shape != getattr(container, key).shape:
                    raise ValueError(f"Bank {bank_id} factor shape differs at {name}")
                factors.append(
                    value.to(
                        device=container.common_a.device,
                        dtype=container.common_a.dtype,
                    )
                )
            try:
                q = [layer.q_by_document[doc] for doc in document_ids]
            except KeyError as error:
                raise ValueError(
                    f"Bank {bank_id} is missing a layer document route"
                ) from error
            a, b = merged_common_residual_factors(*factors, q)
            prepared[name].append((a.detach(), b.detach(), layer.scaling))
    return prepared


def _retrieved_forward(terms):
    def forward(container, input, **kwargs):
        output = container.layer(input)
        inputs = input.to(dtype=container.common_a.dtype)
        update = None
        for a, b, scaling in terms:
            contribution = inputs.matmul(a).matmul(b) * scaling
            update = contribution if update is None else update + contribution
        return output + update.to(dtype=input.dtype)

    return forward


@contextmanager
def retrieved_common_residual(
    model,
    banks: Mapping[str, CommonResidualBank],
    retrieved_documents: Sequence[Tuple[str, str]],
):
    """Temporarily sum the adapters of a query's retrieved documents exactly.

    ``retrieved_documents`` is an ordered sequence of ``(bank_id, document_id)``
    pairs. Documents in the same bank share a rank-at-most-2r representation;
    contributions from different banks are added. Duplicate references retain
    their multiplicity, matching a literal sum of the supplied updates.

    All bank layers must match the inference wrapper. Evaluation mode is
    required, including adapter dropout being disabled. No factor, router,
    enabled flag, or train/eval state is changed. Contexts cannot be nested on
    the same model. Ordinary task names need not be passed during generation:
    the retrieved routes are fixed for this context and bypass selector caches.
    """
    if model.training:
        raise ValueError("Retrieved adapter contexts require model.eval()")
    if getattr(model, "_retrieved_common_residual_active", False):
        raise ValueError("Retrieved adapter contexts cannot be nested on one model")
    containers = _common_residual_containers(model)
    if any(
        container.training or not container._enabled
        for container in containers.values()
    ):
        raise ValueError(
            "All common/residual layers must be enabled and in evaluation mode"
        )
    # Validate and prepare everything before changing any module method.
    with torch.no_grad():
        prepared = _prepare_retrieved_layers(containers, banks, retrieved_documents)
    missing = object()
    previous = []
    previous_active = model.__dict__.get("_retrieved_common_residual_active", missing)
    model._retrieved_common_residual_active = True
    try:
        for name, container in containers.items():
            previous.append(
                (container, container.__dict__.get("container_forward", missing))
            )
            container.container_forward = MethodType(
                _retrieved_forward(prepared[name]), container
            )
        yield model
    finally:
        for container, original in reversed(previous):
            if original is missing:
                delattr(container, "container_forward")
            else:
                container.container_forward = original
        if previous_active is missing:
            delattr(model, "_retrieved_common_residual_active")
        else:
            model._retrieved_common_residual_active = previous_active
