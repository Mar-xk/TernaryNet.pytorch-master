import json
import logging
import shutil
from pathlib import Path

import pandas as pd
import torch


def setup_logging(log_file: Path):
    log_file.parent.mkdir(parents=True, exist_ok=True)
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


class MetricsLogger:
    def __init__(self, csv_path: Path):
        self.csv_path = csv_path
        self.rows = []

    def add(self, **kwargs):
        self.rows.append(kwargs)

    def save(self):
        if not self.rows:
            return
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)


def save_checkpoint(state: dict, output_dir: Path, is_best: bool):
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint_last.pth"
    torch.save(state, checkpoint_path)
    if is_best:
        shutil.copyfile(checkpoint_path, output_dir / "checkpoint_best.pth")


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
