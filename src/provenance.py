"""Record what produced an output directory (versions, config, timestamp)."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_V2 = ROOT / "data" / "processed_v2"
RESULTS = ROOT / "results"


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def write_run_info(out_dir: Path, script: str, config: dict) -> None:
    versions = {}
    for mod in ["numpy", "pandas", "sklearn", "xgboost", "fairlearn", "torch", "shap",
                "statsmodels", "scipy"]:
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            pass
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"script": script, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_head": _git_head(), "python": sys.version.split()[0],
            "platform": platform.platform(), "versions": versions, "config": config}
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2, default=str))
