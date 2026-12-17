import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

TRACKED = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "xgboost",
    "lightgbm",
    "torch",
    "lightning",
    "shap",
    "pytorch-tabnet",
)


def _versions():
    import importlib.metadata as md

    out = {}
    for name in TRACKED:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = None
    return out


def _commit(root):
    try:
        sha = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return {"sha": sha, "clean": dirty == ""}
    except Exception:
        return {"sha": None, "clean": None}


def digest(path, limit=None):
    path = Path(path)
    if not path.is_file():
        return None
    h = hashlib.sha256()
    read = 0
    with path.open("rb") as fh:
        while True:
            block = fh.read(1 << 20)
            if not block:
                break
            if limit is not None and read + len(block) > limit:
                h.update(block[: limit - read])
                break
            h.update(block)
            read += len(block)
    return {"sha256": h.hexdigest(), "bytes": path.stat().st_size, "partial": limit is not None}


def write(out_dir, inputs=(), extra=None, root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": _commit(root),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libraries": _versions(),
        "inputs": {str(p): digest(p) for p in inputs},
    }
    if extra:
        record["run"] = extra
    target = out_dir / "environment.json"
    target.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return target
