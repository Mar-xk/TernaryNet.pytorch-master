import copy
import json
import math

import torch
import torch.nn as nn


DEFAULT_RUNTIME = {
    "quantization_enable": True,
    "threshold_mode": "symmetric",
    "high_threshold": 0.05,
    "low_threshold": -0.05,
    "layer_thresholds": {},
    "activation_enable": False,
    "vread": 1.0,
    "mapping_enable": False,
    "current_phase": "train",
    "variations": {
        "d2d": {"enable": False, "magnitude": 0.0, "phase": "test", "layers": "all"},
        "c2c": {"enable": False, "magnitude": 0.0, "phase": "test", "layers": "all"},
        "endurance": {"enable": False, "magnitude": 0.0, "phase": "test", "layers": "all"},
        "retention": {"enable": False, "magnitude": 0.0, "phase": "test", "layers": "all"},
    },
}

_runtime = copy.deepcopy(DEFAULT_RUNTIME)
_stats = {}


def reset_runtime():
    global _runtime, _stats
    _runtime = copy.deepcopy(DEFAULT_RUNTIME)
    _stats = {}


def configure_runtime(config):
    global _runtime
    merged = copy.deepcopy(DEFAULT_RUNTIME)
    for key, value in config.items():
        if key == "variations":
            merged["variations"].update(value)
        else:
            merged[key] = value
    _runtime = merged


def set_runtime_phase(phase):
    _runtime["current_phase"] = phase


def get_runtime():
    return copy.deepcopy(_runtime)


def reset_stats():
    global _stats
    _stats = {}


def get_stats():
    return copy.deepcopy(_stats)


def save_runtime_snapshot(path):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_runtime, handle, indent=2, ensure_ascii=False)


def assign_runtime_names(model):
    for name, module in model.named_modules():
        if hasattr(module, "set_runtime_name"):
            module.set_runtime_name(name)


def _layer_variation_enabled(spec, layer_name):
    layers = spec.get("layers", "all")
    if layers == "all":
        return True
    if isinstance(layers, str):
        layers = [item.strip() for item in layers.split(",") if item.strip()]
    return layer_name in set(layers)


def _phase_match(spec):
    phase = spec.get("phase", "both")
    current = _runtime.get("current_phase", "train")
    return phase in ("both", "train_test", current)


def resolve_thresholds(weight, layer_name):
    layer_cfg = _runtime.get("layer_thresholds", {}).get(layer_name)
    if layer_cfg:
        return float(layer_cfg.get("high", _runtime["high_threshold"])), float(
            layer_cfg.get("low", _runtime["low_threshold"])
        )

    mode = _runtime.get("threshold_mode", "symmetric")
    high = float(_runtime.get("high_threshold", 0.05))
    low = float(_runtime.get("low_threshold", -0.05))
    if mode == "symmetric":
        delta = abs(high)
        return delta, -delta
    if mode == "mean":
        delta = float(weight.detach().abs().mean().item()) * abs(high)
        return delta, -delta
    return high, low


def _as_threshold_tensor(value, reference):
    if torch.is_tensor(value):
        return value.to(dtype=reference.dtype, device=reference.device)
    return torch.tensor(float(value), dtype=reference.dtype, device=reference.device)


def quantize_weight(
    weight,
    layer_name="unnamed",
    high_threshold=None,
    low_threshold=None,
    threshold_temperature=0.02,
    learnable_threshold=False,
):
    if not _runtime.get("quantization_enable", True):
        return weight

    if high_threshold is None or low_threshold is None:
        high, low = resolve_thresholds(weight, layer_name)
    else:
        high, low = high_threshold, low_threshold

    high_tensor = _as_threshold_tensor(high, weight)
    low_tensor = _as_threshold_tensor(low, weight)
    ternary_forward = torch.where(
        weight > high_tensor,
        torch.ones_like(weight),
        torch.where(weight < low_tensor, -torch.ones_like(weight), torch.zeros_like(weight)),
    )
    effective_forward = apply_fefet_effects(
        ternary_forward,
        layer_name,
        float(high_tensor.detach().item()),
        float(low_tensor.detach().item()),
    ).to(dtype=weight.dtype)

    if not learnable_threshold:
        return weight + (effective_forward - weight).detach()

    # Keep hard ternary in forward but use smooth surrogate in backward,
    # so threshold parameters can receive gradients.
    temperature = max(float(threshold_temperature), 1e-4)
    pos_prob = torch.sigmoid((weight - high_tensor) / temperature)
    neg_prob = torch.sigmoid((low_tensor - weight) / temperature)
    surrogate = pos_prob - neg_prob
    return surrogate + (effective_forward - surrogate).detach()


def apply_fefet_effects(ternary_weight, layer_name, high, low):
    effective_forward = ternary_weight.to(dtype=torch.float32)
    variations = _runtime.get("variations", {})

    for name, spec in variations.items():
        if not spec.get("enable", False):
            continue
        if not _phase_match(spec):
            continue
        if not _layer_variation_enabled(spec, layer_name):
            continue
        magnitude = float(spec.get("magnitude", 0.0))
        if magnitude == 0.0:
            continue
        if name in ("d2d", "c2c"):
            effective_forward = effective_forward + torch.randn_like(effective_forward) * magnitude
        elif name == "endurance":
            effective_forward = effective_forward * max(0.0, 1.0 - magnitude)
        elif name == "retention":
            effective_forward = effective_forward * math.exp(-magnitude)

    _stats[layer_name] = build_layer_stats(ternary_weight, high, low)
    return effective_forward


def build_layer_stats(ternary_weight, high, low):
    total = int(ternary_weight.numel())
    pos = int((ternary_weight > 0).sum().item())
    zero = int((ternary_weight == 0).sum().item())
    neg = int((ternary_weight < 0).sum().item())
    return {
        "counts": {"-1": neg, "0": zero, "+1": pos},
        "ratios": {
            "-1": neg / total if total else 0.0,
            "0": zero / total if total else 0.0,
            "+1": pos / total if total else 0.0,
        },
        "thresholds": {"high": float(high), "low": float(low)},
        "mapping": {"PRG-ERS": pos, "ERS-ERS": zero, "ERS-PRG": neg},
    }


def summarize_stats(stats=None):
    stats = stats if stats is not None else _stats
    total = sum(
        item["counts"]["-1"] + item["counts"]["0"] + item["counts"]["+1"]
        for item in stats.values()
    )
    neg = sum(item["counts"]["-1"] for item in stats.values())
    zero = sum(item["counts"]["0"] for item in stats.values())
    pos = sum(item["counts"]["+1"] for item in stats.values())
    return {
        "total_layers": len(stats),
        "counts": {"-1": neg, "0": zero, "+1": pos},
        "ratios": {
            "-1": neg / total if total else 0.0,
            "0": zero / total if total else 0.0,
            "+1": pos / total if total else 0.0,
        },
        "layers": stats,
    }


class VoltageActivation(nn.Module):
    def __init__(self, vread=1.0):
        super().__init__()
        self.vread = float(vread)

    def forward(self, x):
        if not _runtime.get("activation_enable", False):
            return x
        vread = float(_runtime.get("vread", self.vread))
        return torch.where(x > 0, torch.full_like(x, vread), torch.zeros_like(x))


def inject_voltage_activation(model):
    for name, module in list(model.named_children()):
        if isinstance(module, (nn.Hardtanh, nn.ReLU)):
            setattr(model, name, nn.Sequential(module, VoltageActivation()))
        else:
            inject_voltage_activation(module)
