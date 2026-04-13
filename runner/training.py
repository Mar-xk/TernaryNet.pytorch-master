import logging
import random
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import models
from runner.datasets import create_loaders
from runner.io import save_checkpoint, setup_logging, write_json
from runner.runtime import (
    assign_runtime_names,
    configure_runtime,
    get_runtime,
    get_stats,
    inject_voltage_activation,
    reset_runtime,
    reset_stats,
    save_runtime_snapshot,
    set_runtime_phase,
    summarize_stats,
)


OPTIMIZERS = {
    "SGD": torch.optim.SGD,
    "Adam": torch.optim.Adam,
    "AdamW": torch.optim.AdamW,
    "RMSprop": torch.optim.RMSprop,
}


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.val = value
        self.sum += value * n
        self.count += n
        self.avg = self.sum / self.count if self.count else 0.0


def accuracy(output, target, topk=(1, 5)):
    maxk = min(max(topk), output.size(1))
    batch_size = target.size(0)
    _, pred = output.float().topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    scores = []
    for k in topk:
        k = min(k, output.size(1))
        correct_k = correct[:k].reshape(-1).float().sum(0)
        scores.append(correct_k.mul_(100.0 / batch_size))
    return scores


def build_runtime_config(args: Namespace):
    return {
        "quantization_enable": not args.disable_quantization,
        "threshold_mode": args.threshold_mode,
        "high_threshold": args.high_threshold,
        "low_threshold": args.low_threshold,
        "activation_enable": args.activation_enable,
        "vread": args.vread,
        "variations": {
            "d2d": {"enable": args.d2d > 0.0, "magnitude": args.d2d, "phase": args.variation_phase},
            "c2c": {"enable": args.c2c > 0.0, "magnitude": args.c2c, "phase": args.variation_phase},
            "endurance": {
                "enable": args.endurance > 0.0,
                "magnitude": args.endurance,
                "phase": args.variation_phase,
            },
            "retention": {
                "enable": args.retention > 0.0,
                "magnitude": args.retention,
                "phase": args.variation_phase,
            },
        },
    }


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available.")
    return requested


def build_model(task, args):
    kwargs = dict(task.model_kwargs)
    kwargs.update({"dataset": task.dataset, "num_classes": task.num_classes, "input_size": task.input_size})
    model = getattr(models, task.model_name)(**kwargs)
    assign_runtime_names(model)
    if args.activation_enable:
        inject_voltage_activation(model)
    return model


def build_criterion(model):
    if getattr(model, "returns_log_probs", False):
        return nn.NLLLoss()
    return nn.CrossEntropyLoss()


def _optimizer_kwargs(name, config, args):
    kwargs = {
        "lr": float(config.get("lr", args.lr if args.lr is not None else 1e-3)),
        "weight_decay": float(config.get("weight_decay", args.weight_decay)),
    }
    if name in {"SGD", "RMSprop"}:
        kwargs["momentum"] = float(config.get("momentum", args.momentum))
    if name == "Adam" and "betas" in config:
        kwargs["betas"] = tuple(config["betas"])
    return kwargs


def build_optimizer(model, args):
    regime = getattr(model, "regime", None)
    if args.optimizer:
        name = args.optimizer
        config = {"lr": args.lr if args.lr is not None else 1e-3, "weight_decay": args.weight_decay, "momentum": args.momentum}
    elif regime:
        first_epoch = min(regime)
        config = regime[first_epoch]
        name = config.get("optimizer", "SGD")
    else:
        name = "Adam"
        config = {"lr": args.lr if args.lr is not None else 1e-3, "weight_decay": args.weight_decay, "momentum": args.momentum}

    optimizer_cls = OPTIMIZERS[name]
    optimizer = optimizer_cls(model.parameters(), **_optimizer_kwargs(name, config, args))
    return optimizer, regime


def apply_regime(optimizer, regime, epoch, args):
    if not regime or args.optimizer or args.lr is not None:
        return optimizer
    if epoch not in regime:
        return optimizer

    config = regime[epoch]
    optimizer_name = config.get("optimizer", optimizer.__class__.__name__)
    optimizer_cls = OPTIMIZERS[optimizer_name]
    new_optimizer = optimizer_cls(optimizer.param_groups, **_optimizer_kwargs(optimizer_name, config, args))
    for group in new_optimizer.param_groups:
        for key, value in config.items():
            if key in group:
                group[key] = value
    return new_optimizer


def _max_batches(training, args):
    return args.max_train_batches if training else args.max_test_batches


def run_epoch(loader, model, criterion, optimizer, device, training, args):
    if training:
        model.train()
        set_runtime_phase("train")
    else:
        model.eval()
        set_runtime_phase("test")

    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    max_batches = _max_batches(training, args)

    for batch_idx, (inputs, targets) in enumerate(loader, start=1):
        if max_batches and batch_idx > max_batches:
            break
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.set_grad_enabled(training):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        prec1, prec5 = accuracy(outputs.detach(), targets, topk=(1, 5))
        losses.update(loss.item(), inputs.size(0))
        top1.update(prec1.item(), inputs.size(0))
        top5.update(prec5.item(), inputs.size(0))

        if args.log_batches and batch_idx % args.print_freq == 0:
            phase = "train" if training else "test"
            logging.info(
                "%s batch %d/%d | loss %.4f | top1 %.2f | top5 %.2f",
                phase,
                batch_idx,
                len(loader),
                losses.avg,
                top1.avg,
                top5.avg,
            )

    return {"loss": losses.avg, "top1": top1.avg, "top5": top5.avg}


def _default_run_name():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _prepare_output_dir(task, args, mode):
    base = Path(args.results_root) / task.name
    if mode == "train":
        return base / (args.run_name or _default_run_name())
    if args.output_dir:
        return Path(args.output_dir)
    if args.checkpoint:
        return Path(args.checkpoint).resolve().parent
    return base / "evaluation"


def _serialize_args(args):
    return {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}


def train(task, args):
    args.device = resolve_device(args.device)
    set_seed(args.seed)
    output_dir = _prepare_output_dir(task, args, "train")
    setup_logging(output_dir / "train.log")
    logging.info("task=%s device=%s", task.name, args.device)

    reset_runtime()
    configure_runtime(build_runtime_config(args))
    write_json(output_dir / "runtime.json", get_runtime())
    write_json(output_dir / "args.json", _serialize_args(args))
    logging.info("metrics: top1=top-1 accuracy, top5=top-5 accuracy")

    model = build_model(task, args).to(args.device)
    criterion = build_criterion(model).to(args.device)
    optimizer, regime = build_optimizer(model, args)
    train_loader, test_loader = create_loaders(task, args)
    best_top1 = float("-inf")
    final_epoch_summary = None
    final_ternary_stats = None

    for epoch in range(args.epochs or task.epochs):
        optimizer = apply_regime(optimizer, regime, epoch, args)
        reset_stats()
        train_metrics = run_epoch(train_loader, model, criterion, optimizer, args.device, True, args)
        reset_stats()
        test_metrics = run_epoch(test_loader, model, criterion, optimizer, args.device, False, args)
        stats_snapshot = summarize_stats(get_stats()) if task.quantization == "ternary" else None

        final_epoch_summary = {
            "epoch": epoch + 1,
            "total_epochs": args.epochs or task.epochs,
            "test_loss": test_metrics["loss"],
            "test_top1": test_metrics["top1"],
            "test_top5": test_metrics["top5"],
        }

        is_best = test_metrics["top1"] >= best_top1
        best_top1 = max(best_top1, test_metrics["top1"])
        checkpoint = {
            "epoch": epoch + 1,
            "task": task.name,
            "model_name": task.model_name,
            "state_dict": model.state_dict(),
            "best_top1": best_top1,
            "optimizer": optimizer.state_dict(),
            "runtime": get_runtime(),
        }
        save_checkpoint(checkpoint, output_dir, is_best=is_best)
        if stats_snapshot:
            final_ternary_stats = stats_snapshot
        logging.info(
            "epoch %d/%d | train_loss %.4f | test_loss %.4f | test_top1 %.2f | test_top5 %.2f",
            epoch + 1,
            args.epochs or task.epochs,
            train_metrics["loss"],
            test_metrics["loss"],
            test_metrics["top1"],
            test_metrics["top5"],
        )

    save_runtime_snapshot(output_dir / "runtime_final.json")
    if final_epoch_summary is not None:
        write_json(output_dir / "final_epoch_test.json", final_epoch_summary)
    if final_ternary_stats is not None:
        write_json(output_dir / "final_ternary_stats.json", final_ternary_stats)
    return output_dir


def evaluate(task, args):
    if not args.checkpoint:
        raise ValueError("Testing requires --checkpoint.")

    args.device = resolve_device(args.device)
    set_seed(args.seed)
    output_dir = _prepare_output_dir(task, args, "test")
    setup_logging(output_dir / "test.log")
    logging.info("task=%s device=%s checkpoint=%s", task.name, args.device, args.checkpoint)

    reset_runtime()
    configure_runtime(build_runtime_config(args))

    model = build_model(task, args).to(args.device)
    criterion = build_criterion(model).to(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(checkpoint["state_dict"])
    _, test_loader = create_loaders(task, args)

    reset_stats()
    metrics = run_epoch(test_loader, model, criterion, optimizer=None, device=args.device, training=False, args=args)
    payload = {
        "task": task.name,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "metrics": metrics,
        "runtime": get_runtime(),
    }
    if task.quantization == "ternary":
        payload["ternary_stats"] = summarize_stats(get_stats())
    write_json(output_dir / "test_summary.json", payload)
    logging.info("test loss %.4f | top1 %.2f | top5 %.2f", metrics["loss"], metrics["top1"], metrics["top5"])
    return output_dir
