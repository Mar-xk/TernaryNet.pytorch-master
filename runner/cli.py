import argparse

from runner.task_specs import TASKS
from runner.training import evaluate, train


def _add_common_args(parser):
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--optimizer", choices=["SGD", "Adam", "AdamW", "RMSprop"], default="")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--print-freq", type=int, default=50)
    parser.add_argument("--log-batches", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-test-batches", type=int, default=0)
    parser.add_argument("--disable-quantization", action="store_true")
    parser.add_argument("--threshold-mode", choices=["symmetric", "mean", "manual"], default="symmetric")
    parser.add_argument("--high-threshold", type=float, default=0.05)
    parser.add_argument("--low-threshold", type=float, default=-0.05)
    parser.add_argument("--activation-enable", action="store_true")
    parser.add_argument("--vread", type=float, default=1.0)
    parser.add_argument("--variation-phase", choices=["train", "test", "both"], default="test")
    parser.add_argument("--d2d", type=float, default=0.0)
    parser.add_argument("--c2c", type=float, default=0.0)
    parser.add_argument("--endurance", type=float, default=0.0)
    parser.add_argument("--retention", type=float, default=0.0)


def run_named_task(task_name: str, mode: str):
    task = TASKS[task_name]
    parser = argparse.ArgumentParser(description=f"{mode} {task.name}")
    _add_common_args(parser)
    if mode == "test":
        parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    if not args.batch_size:
        args.batch_size = task.batch_size
    if not args.epochs:
        args.epochs = task.epochs
    if mode == "train":
        return train(task, args)
    return evaluate(task, args)
