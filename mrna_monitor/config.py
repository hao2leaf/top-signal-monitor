from pathlib import Path
from typing import Any

import yaml


def load_config(path: str = "config.yaml") -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise TypeError("config.yaml must contain a YAML mapping")
    required = ("symbol", "data", "market", "indicators", "thresholds", "state")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError("Missing config sections: " + ", ".join(missing))
    return config
