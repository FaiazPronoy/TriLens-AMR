from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PORTAL = "https://ftp.ebi.ac.uk/pub/databases/amr_portal/releases"
DRUGS = {
    "AMP": "ampicillin",
    "CIP": "ciprofloxacin",
    "AMC": "amoxicillin-clavulanic acid",
    "SXT": "trimethoprim-sulfamethoxazole",
    "GEN": "gentamicin",
    "CTX": "cefotaxime",
    "CAZ": "ceftazidime",
}
RESISTANT = {"resistant", "intermediate"}
SUSCEPTIBLE = {"susceptible", "susceptible-dose dependent"}
MIN_RESISTANT = 100


def fetch(url, attempts=5):
    import time
    import urllib.request

    errors = []
    for i in range(attempts):
        try:
            import requests

            r = requests.get(url, timeout=600, headers={"User-Agent": "trilens-amr"})
            r.raise_for_status()
            return r.content
        except Exception as exc:
            errors.append(f"attempt {i + 1} requests: {exc}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "trilens-amr"})
            with urllib.request.urlopen(req, timeout=600) as handle:
                return handle.read()
        except Exception as exc:
            errors.append(f"attempt {i + 1} urllib: {exc}")
        time.sleep(5 * (i + 1))
    raise SystemExit(f"cannot fetch {url}\n" + "\n".join(errors[-4:]))


def list_files(release):
    import re

    html = fetch(f"{PORTAL}/{release}/").decode("utf-8", "replace")
    return sorted(set(re.findall(r'href="([^"?/][^"]*)"', html)))


def list_releases():
    import re

    html = fetch(PORTAL + "/").decode("utf-8", "replace")
    found = sorted(set(re.findall(r"(\d{4}-\d{2})/", html)))
    if not found:
        raise SystemExit("no release folders found at " + PORTAL)
    return found


def arcadia_identifiers():
    g = pd.read_csv(ROOT / "results" / "data_inventory" / "genome_ids.csv", dtype=str)
    return set(g["biosample"].dropna()), set(g["sra"].dropna())


def external_identifiers():
    path = ROOT / "results" / "external_cohort_screen" / "candidates.tsv.gz"
    with gzip.open(path, "rt") as handle:
        c = pd.read_csv(handle, sep="\t", dtype=str)
    return set(c["biosample_acc"].dropna()), set(c["Run"].dropna())


def normalise(series):
    return series.fillna("").str.strip().str.lower()


def load_phenotype(source):
    if not source.startswith("http"):
        return pd.read_parquet(Path(source))
    import io

    return pd.read_parquet(io.BytesIO(fetch(source)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", default="", help="release folder such as 2025-11; empty uses --source")
    ap.add_argument("--source", default="", help="explicit parquet path or URL")
    ap.add_argument("--out", default="results/cabbage_prepare")
    ap.add_argument("--list-releases", action="store_true")
    a = ap.parse_args()
    if a.list_releases:
        print("\n".join(list_releases()))
        return
    release = a.release
    if not a.source and not release:
        release = list_releases()[-1]
        print(f"latest release: {release}")
    if not a.source:
        files = list_files(release)
        print(f"files in {release}: {files}")
        match = [f for f in files if f.lower().startswith("phenotype") and f.lower().endswith(".parquet")]
        if not match:
            raise SystemExit(f"no phenotype parquet in release {release}; files are {files}")
        source = f"{PORTAL}/{release}/{match[0]}"
    else:
        source = a.source

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    p = load_phenotype(source)

    seen = {
        "rows": int(len(p)),
        "columns": list(p.columns),
        "organism_values_sampled": sorted(p["organism"].dropna().astype(str).unique())[:40],
        "eucast_values": sorted(normalise(p["Updated_phenotype_EUCAST"].astype(str)).unique())[:40],
        "antibiotic_values_sampled": sorted(p["antibiotic_name"].dropna().astype(str).str.lower().unique())[:80],
    }
    (out / "source_inventory.json").write_text(json.dumps(seen, indent=1), encoding="utf-8")

    ecoli = p[normalise(p["organism"].astype(str)).str.contains("escherichia coli")].copy()
    ecoli["phenotype"] = normalise(ecoli["Updated_phenotype_EUCAST"].astype(str))
    ecoli["drug_name"] = normalise(ecoli["antibiotic_name"].astype(str))

    arc_bs, arc_run = arcadia_identifiers()
    ext_bs, ext_run = external_identifiers()
    bs = ecoli["BioSample_ID"].astype(str)
    run = ecoli["SRA_accession"].astype(str)
    ecoli["in_arcadia"] = bs.isin(arc_bs) | run.isin(arc_run)
    ecoli["in_external"] = bs.isin(ext_bs) | run.isin(ext_run)
    kept = ecoli[~ecoli["in_arcadia"] & ~ecoli["in_external"]].copy()

    rows = []
    for code, name in DRUGS.items():
        d = kept[kept["drug_name"] == name]
        resistant = int(d["phenotype"].isin(RESISTANT).sum())
        susceptible = int(d["phenotype"].isin(SUSCEPTIBLE).sum())
        other = int(len(d) - resistant - susceptible)
        rows.append(
            dict(
                drug=code,
                antibiotic_name=name,
                isolates=int(d["BioSample_ID"].nunique()),
                labelled=resistant + susceptible,
                resistant=resistant,
                susceptible=susceptible,
                unlabelled_or_other=other,
                keeps_drug=resistant >= MIN_RESISTANT,
            )
        )
    counts = pd.DataFrame(rows)
    counts.to_csv(out / "counts.csv", index=False)

    manifest = dict(
        source=source,
        min_resistant=MIN_RESISTANT,
        resistant_values=sorted(RESISTANT),
        susceptible_values=sorted(SUSCEPTIBLE),
        ecoli_rows=int(len(ecoli)),
        ecoli_biosamples=int(ecoli["BioSample_ID"].nunique()),
        removed_in_arcadia=int(ecoli["in_arcadia"].sum()),
        removed_in_external=int(ecoli["in_external"].sum()),
        kept_rows=int(len(kept)),
        kept_biosamples=int(kept["BioSample_ID"].nunique()),
        drugs_kept=[r["drug"] for r in rows if r["keeps_drug"]],
        drugs_dropped=[r["drug"] for r in rows if not r["keeps_drug"]],
        note="counts only: no model has read this collection",
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    kept[["BioSample_ID", "SRA_accession", "assembly_ID", "drug_name", "phenotype"]].to_csv(
        out / "kept_labels.csv.gz", index=False, compression="gzip"
    )
    print(counts.to_string(index=False))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
