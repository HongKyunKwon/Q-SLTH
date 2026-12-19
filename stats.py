"""Summaries of frozen weights, trained scores and mask statistics."""

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn as nn


def clone_state_dict_to_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def tensor_distribution_stats(tensor: torch.Tensor, hist_bins: int = 60) -> dict[str, Any]:
    flat = tensor.detach().cpu().to(torch.float64).flatten()
    if flat.numel() == 0:
        return {"numel": 0}

    min_value = float(flat.min().item())
    max_value = float(flat.max().item())
    abs_flat = flat.abs()
    quantile_points = torch.tensor(
        [0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0],
        dtype=torch.float64,
    )
    quantile_values = torch.quantile(flat, quantile_points)

    stats: dict[str, Any] = {
        "numel": int(flat.numel()),
        "mean": float(flat.mean().item()),
        "std": float(flat.std(unbiased=False).item()),
        "min": min_value,
        "max": max_value,
        "abs_mean": float(abs_flat.mean().item()),
        "abs_max": float(abs_flat.max().item()),
        "l1_norm": float(abs_flat.sum().item()),
        "l2_norm": float(torch.linalg.vector_norm(flat, ord=2).item()),
        "zero_fraction": float((flat == 0).to(torch.float64).mean().item()),
        "positive_fraction": float((flat > 0).to(torch.float64).mean().item()),
        "negative_fraction": float((flat < 0).to(torch.float64).mean().item()),
        "quantiles": {
            f"q{int(point * 100):02d}": float(value.item())
            for point, value in zip(quantile_points, quantile_values)
        },
    }

    if hist_bins > 0:
        if min_value == max_value:
            stats["histogram"] = {
                "bin_edges": [min_value, max_value],
                "counts": [int(flat.numel())],
            }
        else:
            counts = torch.histc(flat, bins=hist_bins, min=min_value, max=max_value)
            edges = torch.linspace(min_value, max_value, hist_bins + 1, dtype=torch.float64)
            stats["histogram"] = {
                "bin_edges": [float(value.item()) for value in edges],
                "counts": [int(value.item()) for value in counts],
            }

    return stats


def concatenate_tensors(tensors: Iterable[torch.Tensor]) -> torch.Tensor:
    flat_tensors = [tensor.detach().cpu().flatten() for tensor in tensors if tensor is not None]
    if not flat_tensors:
        return torch.empty(0)
    return torch.cat(flat_tensors)


def named_tensor_report(
    named_tensors: Iterable[tuple[str, torch.Tensor]],
    hist_bins: int,
) -> dict[str, Any]:
    return {
        name: tensor_distribution_stats(tensor, hist_bins=hist_bins)
        for name, tensor in named_tensors
        if tensor is not None
    }


def build_trainable_parameter_report(
    model: nn.Module,
    metadata: Mapping[str, Any],
    hist_bins: int,
    groups: Mapping[str, Sequence[torch.Tensor]] | None = None,
) -> dict[str, Any]:
    named_parameters = [
        (name, param)
        for name, param in model.named_parameters()
        if param.requires_grad
    ]
    group_report = {
        "all_trainable": tensor_distribution_stats(
            concatenate_tensors([param for _, param in named_parameters]),
            hist_bins=hist_bins,
        )
    }
    if groups is not None:
        for name, tensors in groups.items():
            group_report[name] = tensor_distribution_stats(
                concatenate_tensors(tensors),
                hist_bins=hist_bins,
            )

    return {
        "metadata": dict(metadata),
        "groups": group_report,
        "parameters": named_tensor_report(named_parameters, hist_bins=hist_bins),
    }


def slth_entry(
    name: str,
    fixed: torch.Tensor,
    score: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, Any]:
    hard_mask = mask.detach().cpu().to(torch.bool)
    fixed_cpu = fixed.detach().cpu()
    score_cpu = score.detach().cpu()
    effective = fixed_cpu * hard_mask.to(dtype=fixed_cpu.dtype)
    return {
        "name": name,
        "fixed": fixed_cpu,
        "score": score_cpu,
        "mask": hard_mask,
        "effective": effective,
    }


def build_slth_parameter_report(
    entries: Sequence[dict[str, Any]],
    metadata: Mapping[str, Any],
    hist_bins: int,
    extra_named_tensors: Iterable[tuple[str, torch.Tensor]] | None = None,
    extra_groups: Mapping[str, Sequence[torch.Tensor]] | None = None,
) -> dict[str, Any]:
    fixed_tensors = [entry["fixed"] for entry in entries]
    score_tensors = [entry["score"] for entry in entries]
    mask_tensors = [entry["mask"].to(torch.float32) for entry in entries]
    effective_tensors = [entry["effective"] for entry in entries]

    kept_scores = []
    pruned_scores = []
    kept_fixed = []
    pruned_fixed = []
    kept_effective = []
    for entry in entries:
        mask = entry["mask"].to(torch.bool)
        score = entry["score"]
        fixed = entry["fixed"]
        effective = entry["effective"]
        kept_scores.append(score[mask])
        pruned_scores.append(score[~mask])
        kept_fixed.append(fixed[mask])
        pruned_fixed.append(fixed[~mask])
        kept_effective.append(effective[mask])

    groups = {
        "fixed_all": fixed_tensors,
        "score_all": score_tensors,
        "mask_all": mask_tensors,
        "effective_all": effective_tensors,
        "kept_scores": kept_scores,
        "pruned_scores": pruned_scores,
        "kept_fixed": kept_fixed,
        "pruned_fixed": pruned_fixed,
        "kept_effective": kept_effective,
    }
    if extra_groups is not None:
        groups.update(extra_groups)

    group_report = {
        name: tensor_distribution_stats(concatenate_tensors(tensors), hist_bins=hist_bins)
        for name, tensors in groups.items()
    }

    parameter_report = {}
    for entry in entries:
        name = entry["name"]
        mask = entry["mask"].to(torch.bool)
        parameter_report[name] = {
            "mask_stats": {
                "numel": int(mask.numel()),
                "kept": int(mask.sum().item()),
                "pruned": int((~mask).sum().item()),
                "sparsity": float((~mask).to(torch.float64).mean().item()),
            },
            "fixed": tensor_distribution_stats(entry["fixed"], hist_bins=hist_bins),
            "score": tensor_distribution_stats(entry["score"], hist_bins=hist_bins),
            "mask": tensor_distribution_stats(mask.to(torch.float32), hist_bins=hist_bins),
            "effective": tensor_distribution_stats(entry["effective"], hist_bins=hist_bins),
            "kept_scores": tensor_distribution_stats(entry["score"][mask], hist_bins=hist_bins),
            "pruned_scores": tensor_distribution_stats(entry["score"][~mask], hist_bins=hist_bins),
            "kept_fixed": tensor_distribution_stats(entry["fixed"][mask], hist_bins=hist_bins),
            "pruned_fixed": tensor_distribution_stats(entry["fixed"][~mask], hist_bins=hist_bins),
        }

    if extra_named_tensors is not None:
        parameter_report["extra_trainable"] = named_tensor_report(
            extra_named_tensors,
            hist_bins=hist_bins,
        )

    return {
        "metadata": dict(metadata),
        "groups": group_report,
        "parameters": parameter_report,
    }


def resolve_stats_path(stats_path: str, checkpoint_path: str, suffix: str = "_param_stats.json") -> str:
    if stats_path == "auto":
        if not checkpoint_path:
            return ""
        path = Path(checkpoint_path)
        return str(path.with_name(f"{path.stem}{suffix}"))
    return stats_path


def save_report_json(report: Mapping[str, Any], path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)
    return output_path
