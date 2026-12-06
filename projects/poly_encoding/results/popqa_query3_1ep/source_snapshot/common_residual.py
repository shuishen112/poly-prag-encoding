"""Poly-2 in common/residual coordinates, retaining MTTL's document router.

A_d = A_c + (w_d0 - w_d1) D_A and B_d = B_c + (w_d0 - w_d1) D_B.
The common pair is an ordinary shared LoRA in its own optimization coordinates.
No materialized A_1/A_2 or B_1/B_2 parameters are retained in the model.
"""

import hashlib
import math

import torch
from torch import nn

from mttl.models.containers.base import ExpertContainer
from mttl.models.containers.lora_containers import LoRAExpertContainer
from mttl.models.containers.selectors.poly_selector import PolySelector
from mttl.models.containers.selectors.selector_output import ALL_EXPERTS


class CommonResidualLoRAContainer(LoRAExpertContainer):
    """A two-skill container with directly optimized common and residual factors.

    The case-study checkpoint format stores these four coordinates directly.
    Generic MTTL expert merging/export is deliberately unsupported; use
    ``materialized_skills`` to inspect the two algebraic skill factors.
    """

    def __init__(self, source, common_a, common_b, residual_a):
        # Bypass LoRAExpertContainer.__init__: it creates legacy bank modules.
        ExpertContainer.__init__(self, source.config, source.layer, source.selector)
        self.__layer_name__ = source.layer_name
        self.expert_infos = dict(source.expert_infos)
        self._default_expert_name = source.default_expert_name
        self._enabled = source._enabled
        self.merged_expert_names = []
        self.weight = self.layer.weight
        self.bias = self.layer.bias
        device = self.layer.weight.device
        self.common_a = nn.Parameter(common_a.to(device=device).clone())
        self.common_b = nn.Parameter(common_b.to(device=device).clone())
        self.residual_a = nn.Parameter(residual_a.to(device=device).clone())
        self.residual_b = nn.Parameter(torch.zeros_like(self.common_b))
        self.scaling = float(self.config.lora_alpha) / self.config.lora_rank
        self.dropout_layer = nn.Dropout(self.config.lora_dropout)

    def container_forward(self, input, **kwargs):
        selection = self.selector(input, container=self, **kwargs)
        weights = selection.weights
        if selection.experts is not ALL_EXPERTS or weights.ndim != 3:
            raise ValueError("Expected known-document Poly routing over both skills")
        if tuple(weights.shape[1:]) != (1, 2):
            raise ValueError("Common/residual Poly requires n_splits=1 and two skills")
        q = (weights[:, 0, 0] - weights[:, 0, 1]).to(
            device=self.common_a.device, dtype=self.common_a.dtype
        )
        layer_out = self.layer(input)
        inputs = self.dropout_layer(input.to(dtype=self.common_a.dtype))
        # Preserve q's graph at q=0: routing must begin to learn after B moves.
        # The single-document path uses exactly the shared LoRA's matmul order.
        if q.numel() == 1:
            a = self.common_a + q[0] * self.residual_a
            b = self.common_b + q[0] * self.residual_b
            adapter_out = torch.matmul(torch.matmul(inputs, a), b) * self.scaling
        else:
            if inputs.ndim not in (2, 3) or inputs.shape[0] != q.numel():
                raise ValueError("Batch size and document routing IDs differ")
            a = self.common_a[None] + q[:, None, None] * self.residual_a[None]
            b = self.common_b[None] + q[:, None, None] * self.residual_b[None]
            if inputs.ndim == 2:
                adapter_out = inputs[:, None].bmm(a).bmm(b).squeeze(1)
            else:
                adapter_out = inputs.bmm(a).bmm(b)
            adapter_out = adapter_out * self.scaling
        return layer_out + adapter_out.to(dtype=input.dtype)

    def materialized_skills(self, detach=False):
        """Return A_c +/- D_A and B_c +/- D_B without registering bank weights."""
        skills = {}
        for index, name in enumerate(self.expert_names):
            sign = 1 if index == 0 else -1
            a = self.common_a + sign * self.residual_a
            b = self.common_b + sign * self.residual_b
            skills[name] = {
                "lora_a": a.detach().clone() if detach else a,
                "lora_b": b.detach().clone() if detach else b,
            }
        return skills

    def __getitem__(self, key):
        raise NotImplementedError(
            "Common/residual coordinates use materialized_skills(), not bank views"
        )

    def on_add_expert(self, *args, **kwargs):
        raise NotImplementedError("Common/residual Poly has a fixed two-skill bank")

    def merge_expert(self, *args, **kwargs):
        raise NotImplementedError("Export materialized_skills() before expert merging")

    def merge_with_layer(self):
        raise NotImplementedError(
            "Task-dependent common/residual Poly cannot be merged"
        )


def is_common_residual_model(model):
    return any(
        isinstance(module, CommonResidualLoRAContainer) for module in model.modules()
    )


def parameter_groups(model):
    """Return disjoint common/residual/router lists covering every trainable tensor."""
    containers = [
        module
        for module in model.modules()
        if isinstance(module, CommonResidualLoRAContainer)
    ]
    if not containers:
        raise ValueError("Model has no common/residual Poly containers")
    groups = {"common": [], "residual": [], "router": []}
    groups["common"] = [
        parameter
        for container in containers
        for parameter in (container.common_a, container.common_b)
        if parameter.requires_grad
    ]
    groups["residual"] = [
        parameter
        for container in containers
        for parameter in (container.residual_a, container.residual_b)
        if parameter.requires_grad
    ]
    groups["router"] = [
        parameter
        for name, parameter in model.named_parameters()
        if "module_logits" in name.split(".") and parameter.requires_grad
    ]
    identifiers = [id(parameter) for values in groups.values() for parameter in values]
    all_trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if len(identifiers) != len(set(identifiers)) or set(identifiers) != all_trainable:
        raise ValueError("Common/residual optimizer groups must cover trainables once")
    return groups


def convert_to_common_residual(model, reference_factors, residual_scale=1.0, seed=42):
    """Replace a built standard Poly-2 bank in place; return initialization metadata.

    Reference factors must come from a single shared model. A private CPU RNG
    samples D_A with RMS(D_A)=residual_scale*RMS(A_c), matching the centered
    initializer's noise protocol. D_B starts at zero, and gates start uniform.
    Existing selectors, wrapper routing context, expert names and frozen layers
    are retained. The returned diagnostics are ordinary JSON-serializable data.
    """
    if (
        not isinstance(residual_scale, (int, float))
        or not math.isfinite(residual_scale)
        or residual_scale < 0
    ):
        raise ValueError("residual_scale must be finite and nonnegative")
    if is_common_residual_model(model):
        raise ValueError("Model already uses common/residual coordinates")
    sources = list(model.experts_containers)
    if not sources or {item.layer_name for item in sources} != set(reference_factors):
        raise ValueError("Reference and model target layers must match exactly")
    prepared = {}
    for source in sources:
        selector = source.selector
        if (
            type(source) is not LoRAExpertContainer
            or type(selector) is not PolySelector
            or len(source.expert_names) != 2
            or selector.n_experts != 2
            or selector.expert_names != source.expert_names
            or selector.config.n_splits != 1
            or not selector.config.task_names
            or selector.config.allow_unknown_tasks
            or selector.config.lora_merge_after
        ):
            raise ValueError(
                "Expected a standard known-document, two-skill, factor-first Poly bank"
            )
        if source.merged_expert_names:
            raise ValueError("Cannot convert a bank already merged into the backbone")
        reference = reference_factors[source.layer_name]
        if not isinstance(reference, dict) or set(reference) != {"a", "b"}:
            raise ValueError(f"Invalid reference factors for {source.layer_name}")
        factors = {}
        for key, bank_name in (("a", "lora_a"), ("b", "lora_b")):
            value = reference[key]
            if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
                raise ValueError("Reference factors must be finite tensors")
            if any(p.shape != value.shape for p in getattr(source, bank_name).values()):
                raise ValueError(f"Reference shape mismatch in {source.layer_name}")
            factors[key] = value.detach().float().cpu().clone()
        prepared[source.layer_name] = factors

    digest = hashlib.sha256()
    for name, factors in sorted(prepared.items()):
        digest.update(name.encode("utf-8"))
        for key in ("a", "b"):
            digest.update(key.encode("ascii"))
            digest.update(str(tuple(factors[key].shape)).encode("ascii"))
            digest.update(factors[key].contiguous().numpy().tobytes())
    generator = torch.Generator(device="cpu").manual_seed(seed)
    paths = {id(module): name for name, module in model.model.named_modules()}
    replacements = []
    diagnostics = {}
    for source in sources:
        a0, b0 = prepared[source.layer_name]["a"], prepared[source.layer_name]["b"]
        a_rms = a0.double().square().mean().sqrt().item()
        if residual_scale == 0 or a_rms == 0:
            residual = torch.zeros_like(a0)
        else:
            residual = torch.randn(a0.shape, generator=generator)
            noise_rms = residual.double().square().mean().sqrt().item()
            residual.mul_(residual_scale * a_rms / noise_rms)
        replacement = CommonResidualLoRAContainer(source, a0, b0, residual)
        relative_path = paths[id(source)]
        parent_path, child_name = (
            relative_path.rsplit(".", 1)
            if "." in relative_path
            else ("", relative_path)
        )
        parent = model.model.get_submodule(parent_path) if parent_path else model.model
        replacements.append((parent, child_name, replacement))
        diagnostics[source.layer_name] = {
            "common_A_max_abs_error_vs_reference": (
                replacement.common_a.detach().cpu() - a0
            )
            .abs()
            .max()
            .item(),
            "common_B_max_abs_error_vs_reference": (
                replacement.common_b.detach().cpu() - b0
            )
            .abs()
            .max()
            .item(),
            "residual_A_rms_ratio": residual.double().square().mean().sqrt().item()
            / a_rms
            if a_rms
            else 0.0,
            "residual_B_is_zero": bool(
                torch.count_nonzero(replacement.residual_b).item() == 0
            ),
            "common_B_is_zero": bool(torch.count_nonzero(b0).item() == 0),
            "initial_routing_weights": [0.5, 0.5],
        }
    with torch.no_grad():
        for _, _, replacement in replacements:
            replacement.selector.module_logits.zero_()
    for parent, child_name, replacement in replacements:
        setattr(parent, child_name, replacement)
    groups = parameter_groups(model)
    return {
        "type": "poly2_common_residual_coordinates",
        "formula": "q=w0-w1; A=common_a+q*residual_a; B=common_b+q*residual_b",
        "seed": seed,
        "residual_scale": residual_scale,
        "reference_factors_sha256": digest.hexdigest(),
        "scope": "Cold reference initialization; common and residual coordinates are independent parameters; optimizer/clipping alignment is configured by the trainer",
        "layers": len(sources),
        "parameter_counts": {
            key: sum(p.numel() for p in values) for key, values in groups.items()
        },
        "max_common_A_abs_error_vs_reference": max(
            value["common_A_max_abs_error_vs_reference"]
            for value in diagnostics.values()
        ),
        "max_common_B_abs_error_vs_reference": max(
            value["common_B_max_abs_error_vs_reference"]
            for value in diagnostics.values()
        ),
        "per_layer": diagnostics,
    }
