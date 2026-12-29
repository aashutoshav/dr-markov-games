import json
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


class Logger:
    def __init__(self, run_dir: Path):
        self.tb = SummaryWriter(str(run_dir))
        self.file = open(run_dir / "metrics.jsonl", "a")

    def log(self, frames: int, metrics: dict[str, float | str]):
        for key, value in metrics.items():
            if isinstance(value, str):
                self.tb.add_text(key, value, frames)
            else:
                self.tb.add_scalar(key, value, frames)
        self.file.write(json.dumps({"frames": frames, **metrics}) + "\n")
        self.file.flush()

    def close(self):
        self.tb.close()
        self.file.close()
