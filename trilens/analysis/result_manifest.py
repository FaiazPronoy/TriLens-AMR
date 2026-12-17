import argparse
import json
from pathlib import Path

from trilens.utils.provenance import digest

ROOT = Path(__file__).resolve().parents[2]
LIMIT = 64 << 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/manifest.json")
    a = ap.parse_args()
    base = ROOT / a.results
    folders = {}
    for path in sorted(p for p in base.rglob("*") if p.is_file()):
        rel = path.relative_to(base)
        if rel.parts[0] == "manifest.json":
            continue
        folder = rel.parts[0] if len(rel.parts) > 1 else "."
        entry = digest(path, limit=LIMIT if path.stat().st_size > LIMIT else None)
        folders.setdefault(folder, {})[str(rel)] = entry
    summary = {
        "folders": len(folders),
        "files": sum(len(v) for v in folders.values()),
        "bytes": sum(e["bytes"] for v in folders.values() for e in v.values() if e),
        "with_config": sorted(
            f for f, v in folders.items() if any(k.endswith("config_used.yaml") for k in v)
        ),
        "with_environment": sorted(
            f for f, v in folders.items() if any(k.endswith("environment.json") for k in v)
        ),
    }
    out = ROOT / a.out
    out.write_text(json.dumps({"summary": summary, "folders": folders}, indent=1) + "\n", encoding="utf-8")
    print(f"{summary['files']} files in {summary['folders']} folders, {summary['bytes'] / 1e6:.1f} MB")
    print(f"folders recording their config:      {len(summary['with_config'])}")
    print(f"folders recording their environment: {len(summary['with_environment'])}")


if __name__ == "__main__":
    main()
