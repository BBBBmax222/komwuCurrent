from __future__ import annotations

import json
from pathlib import Path


def latest_summary(output_dir: str = "outputs/rt_komwu_audit") -> dict:
    path = Path(output_dir) / "summary.json"
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


if __name__ == "__main__":
    data = latest_summary()
    print(json.dumps({
        "games": data.get("games", []),
        "families": sorted(data.get("long_run", {}).keys()),
        "note": "This cleaned repo evaluates current-profile exploitability on the original game and does not switch to average-profile CCE evaluation.",
    }, indent=2))
