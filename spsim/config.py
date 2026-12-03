"""Run configuration (YAML)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None) -> dict:
    p = Path(path) if path else ROOT / "config" / "base.yaml"
    cfg = yaml.safe_load(p.read_text())
    for k in ("data_dir", "results_dir", "images_dir", "tables_dir"):
        cfg[k] = str((ROOT / cfg[k]) if not Path(cfg[k]).is_absolute() else Path(cfg[k]))
        Path(cfg[k]).mkdir(exist_ok=True)
    return cfg
