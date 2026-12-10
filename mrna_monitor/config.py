from pathlib import Path
from typing import Any

import yaml

from .l3_policy import validate_l3_policy


def load_config(path: str = "config.yaml") -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise TypeError("config.yaml must contain a YAML mapping")
    if "extends" in config:
        # A rule overlay inherits the normal monitor without copying pricing or secrets.
        keys = set(config) - {"extends"}
        if not keys or keys - {"l2_l3_variants", "level_reset_below_sma200", "l3_alert_mode"} or config["extends"] != "config.yaml":
            raise ValueError("Rule overlays must extend config.yaml using supported L2/L3 switches")
        base = Path(path).resolve().with_name("config.yaml")
        if base == Path(path).resolve():
            raise ValueError("config.yaml cannot extend itself")
        config = {**load_config(str(base)), **{k:v for k,v in config.items() if k != "extends"}}
        from .l3_rules import switches
        switches(config)
    validate_l3_policy(config)
    required = ("symbol", "data", "market", "indicators", "thresholds", "state")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError("Missing config sections: " + ", ".join(missing))
    return config
