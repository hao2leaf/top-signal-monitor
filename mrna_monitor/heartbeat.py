"""Record a runner start even if the subsequent dependency installation fails."""
import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


def write_json(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(path)


def stamp(state, now):
    state["last_run_utc"] = now.astimezone(timezone.utc).isoformat()
    state.setdefault("monitoring_since", now.astimezone(ZoneInfo("America/New_York")).date().isoformat())


if __name__ == "__main__":
    path = Path("state.json")
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    stamp(state, datetime.now(timezone.utc))
    write_json(path, state)
