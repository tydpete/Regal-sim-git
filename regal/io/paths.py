from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime

@dataclass(frozen=True)
class ProjectPaths:
    root: Path

    @property
    def data_raw(self) -> Path: return self.root / "data" / "raw"
    @property
    def data_interim(self) -> Path: return self.root / "data" / "interim"
    @property
    def data_output(self) -> Path: return self.root / "data" / "output"

    def new_run_dir(self, tag: str | None = None) -> Path:
        ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        name = ts if not tag else f"{ts}_{tag}"
        run_dir = self.data_output / "runs" / name
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "figures").mkdir(exist_ok=True)
        return run_dir
