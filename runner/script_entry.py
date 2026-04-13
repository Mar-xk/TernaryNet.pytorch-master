import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from runner.cli import run_named_task  # noqa: E402


def main(task_name: str, mode: str):
    return run_named_task(task_name, mode)
