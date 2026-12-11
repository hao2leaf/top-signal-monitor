"""Settings for frozen single-symbol equity studies. Live alerts use cli.config_at."""
from pathlib import Path

import yaml


def load_config(path="config.yaml"):
    path = Path(path)
    with path.open(encoding="utf8") as stream:
        config = yaml.safe_load(stream)
    if config.get("extends") == "config.yaml" and path.name != "config.yaml":
        parent = load_config(path.with_name("config.yaml"))
        return {**parent, **{k: v for k, v in config.items() if k != "extends"}}
    with Path(__file__).resolve().parents[1].joinpath("research", "mrna_study.yaml").open(encoding="utf8") as stream:
        historical = yaml.safe_load(stream)
    return {**config, **historical}
