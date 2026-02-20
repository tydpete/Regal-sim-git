from __future__ import annotations
import logging
import logging.config
from pathlib import Path
import yaml

def setup_logging(config_path: str | Path) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    logging.config.dictConfig(cfg)
