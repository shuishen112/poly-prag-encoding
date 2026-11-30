"""Match Poly's initial effective factors to a shared LoRA without tying skills.

This changes initialization only. It does not change Poly's forward formula or
force subsequent optimizer updates to follow a shared-adapter trajectory.
"""

import hashlib
import math


def _containers(model):
    containers = {item.layer_name: item for item in model.experts_containers}
    if not containers:
        raise ValueError("Model has no LoRA expert containers")
    return containers


def capture_reference_factors(model):
    """Capture independent CPU float32 factors from a one-expert shared model."""
    result = {}
    for name, container in _containers(model).items():
        if len(container.expert_names) != 1:
            raise ValueError("Reference model must have exactly one expert per layer")
        expert = container.expert_names[0]
        result[name] = {
            "a": container.lora_a[expert].detach().float().cpu().clone(),
            "b": container.lora_b[expert].detach().float().cpu().clone(),
        }
    return result


def initialize_centered_skills(model, reference_factors, residual_scale=1.0, seed=42):
    """Use A0 +/- D for two skills, B_i=B0, and trainable uniform routers.

    D has ``residual_scale * RMS(A0)`` magnitude. For three skills, a bank of
    random residuals is centered and rescaled collectively. A private CPU RNG
    makes these residuals reproducible without changing global RNG streams.
    """
    import torch

    if (
        not isinstance(residual_scale, (int, float))
        or not math.isfinite(residual_scale)
        or residual_scale < 0
    ):
        raise ValueError("residual_scale must be finite and nonnegative")
    containers = _containers(model)
    if set(containers) != set(reference_factors):
        raise ValueError("Reference and model target layers must match exactly")
    bank_sizes = {len(item.expert_names) for item in containers.values()}
    if len(bank_sizes) != 1 or next(iter(bank_sizes)) not in (1, 2, 3):
        raise ValueError("Expected a consistent bank of one, two, or three skills")
    skill_count = next(iter(bank_sizes))
    prepared = {}
    # Validate every layer before modifying any model tensor.
    for name, container in containers.items():
        selector = container.selector
        if (
            not hasattr(selector, "module_logits")
            or getattr(selector.config, "n_splits", None) != 1
            or not selector.config.task_names
        ):
            raise ValueError(
                "Centered initialization requires known-task Poly routing with n_splits=1"
            )
        reference = reference_factors[name]
        if not isinstance(reference, dict) or set(reference) != {"a", "b"}:
            raise ValueError(f"Invalid reference factors for {name}")
        factors = {}
        for key, bank_name in (("a", "lora_a"), ("b", "lora_b")):
            value = reference[key]
            if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
                raise ValueError(f"Reference {name}.{key} must be a finite tensor")
            bank = getattr(container, bank_name)
            if any(parameter.shape != value.shape for parameter in bank.values()):
                raise ValueError(f"Reference shape mismatch for {name}.{key}")
            factors[key] = value.detach().float().cpu().clone()
        prepared[name] = factors
    reference_digest = hashlib.sha256()
    for name, factors in sorted(prepared.items()):
        reference_digest.update(name.encode("utf-8"))
        for key in ("a", "b"):
            reference_digest.update(key.encode("ascii"))
            reference_digest.update(str(tuple(factors[key].shape)).encode("ascii"))
            reference_digest.update(factors[key].contiguous().numpy().tobytes())
    generator = torch.Generator(device="cpu").manual_seed(seed)
    diagnostics = {}
    with torch.no_grad():
        for name, container in containers.items():
            a0, b0 = prepared[name]["a"], prepared[name]["b"]
            a0_rms = a0.double().square().mean().sqrt().item()
            target_rms = residual_scale * a0_rms
            if skill_count == 1 or target_rms == 0:
                residuals = torch.zeros(
                    (skill_count,) + tuple(a0.shape), dtype=torch.float32
                )
            elif skill_count == 2:
                noise = torch.randn(a0.shape, generator=generator)
                noise.mul_(target_rms / noise.double().square().mean().sqrt().item())
                residuals = torch.stack((noise, -noise))
            else:
                residuals = torch.randn(
                    (skill_count,) + tuple(a0.shape), generator=generator
                )
                residuals.sub_(residuals.mean(dim=0, keepdim=True))
                residuals.mul_(
                    target_rms / residuals.double().square().mean().sqrt().item()
                )
            for index, expert in enumerate(container.expert_names):
                container.lora_a[expert].copy_(a0 + residuals[index])
                container.lora_b[expert].copy_(b0)
            container.selector.module_logits.zero_()
            weights = (
                container.selector._get_weights(
                    task_names=[container.selector.config.task_names[0]]
                )[0, 0]
                .detach()
                .float()
                .cpu()
            )
            bank_a = torch.stack(
                [
                    container.lora_a[expert].detach().float().cpu()
                    for expert in container.expert_names
                ]
            )
            bank_b = torch.stack(
                [
                    container.lora_b[expert].detach().float().cpu()
                    for expert in container.expert_names
                ]
            )
            effective_a = torch.einsum("k,kir->ir", weights, bank_a)
            effective_b = torch.einsum("k,kro->ro", weights, bank_b)
            a_error = effective_a - a0
            b_error = effective_b - b0
            error_rms = a_error.double().square().mean().sqrt().item()
            actual_residual_rms = (
                (bank_a - a0.unsqueeze(0)).double().square().mean().sqrt().item()
            )
            diagnostics[name] = {
                "effective_A_max_abs_error_vs_reference": a_error.abs().max().item(),
                "effective_A_rms_error_vs_reference": error_rms,
                "effective_A_relative_rms_error_vs_reference": error_rms / a0_rms
                if a0_rms
                else 0.0,
                "effective_A_rms_ratio_vs_reference": effective_a.double()
                .square()
                .mean()
                .sqrt()
                .item()
                / a0_rms
                if a0_rms
                else None,
                "effective_B_max_abs_error_vs_reference": b_error.abs().max().item(),
                "all_B_zero": bool(torch.count_nonzero(bank_b).item() == 0),
                "residual_rms_ratio": actual_residual_rms / a0_rms if a0_rms else 0.0,
                "routing_weights": weights.tolist(),
            }
    return {
        "type": "shared_centered_initialization",
        "seed": seed,
        "reference_factors_sha256": reference_digest.hexdigest(),
        "n_skills": skill_count,
        "residual_scale": residual_scale,
        "formula": "K=2: A1=A0+D, A2=A0-D, Bi=B0, initial routing weights=1/2",
        "scope": "Initialization alignment only; skills and routers remain learnable; no claim of matched future optimizer trajectories",
        "reference_is_zero_B": all(
            value["all_B_zero"] for value in diagnostics.values()
        ),
        "max_effective_A_abs_error_vs_reference": max(
            value["effective_A_max_abs_error_vs_reference"]
            for value in diagnostics.values()
        ),
        "max_effective_A_relative_rms_error_vs_reference": max(
            value["effective_A_relative_rms_error_vs_reference"]
            for value in diagnostics.values()
        ),
        "per_layer": diagnostics,
    }
