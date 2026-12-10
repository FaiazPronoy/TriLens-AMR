from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

CLASS_NAMES = {
    "beta_lactam": ["ampC", "ftsI", "ompC", "ompF"],
    "quinolone": ["gyrA", "parC", "parE", "marR", "acrR", "soxR", "soxS"],
    "folate": ["folP"],
}
CLASS_TEXT = {
    "beta_lactam": ["beta-lactamase"],
    "aminoglycoside": ["aminoglycoside"],
    "quinolone": ["quinolone", "pentapeptide repeat"],
    "folate": ["dihydropteroate synthase", "dihydrofolate reductase"],
}
HARD, EASY = ["beta_lactam", "aminoglycoside"], ["quinolone", "folate"]


def locus_classes(eggnog_path):
    d = pd.read_csv(eggnog_path, sep="\t", low_memory=False)
    desc = d["Description"].astype(str).str.lower()
    name = d["Preferred_name"].astype(str)
    out = {}
    for cls in CLASS_TEXT:
        mask = name.isin(CLASS_NAMES.get(cls, []))
        for t in CLASS_TEXT[cls]:
            mask |= desc.str.contains(t, regex=False)
        out[cls] = set(d.loc[mask, "query"].astype(str))
    return out


def run(per_variant_path, eggnog_path, out_path):
    v = pd.read_csv(per_variant_path)
    v["locus"] = v["variant"].str.split(":").str[0]
    per_locus = v.groupby("locus")["missing_rate"].mean()
    classes = locus_classes(eggnog_path)
    hard = set().union(*(classes[c] for c in HARD))
    easy = set().union(*(classes[c] for c in EASY))
    both = hard & easy
    hard, easy = hard - both, easy - both
    res = {"overall_locus_mean": float(per_locus.mean()), "n_loci_with_variants": int(len(per_locus))}
    for cls, loci in classes.items():
        got = per_locus.reindex(sorted(loci)).dropna()
        mean = float(got.mean()) if len(got) else None
        res[cls] = {"n_loci": len(loci), "n_with_variants": int(len(got)), "mean": mean}
    h = per_locus.reindex(sorted(hard)).dropna()
    e = per_locus.reindex(sorted(easy)).dropna()
    res.update(
        m_hard=float(h.mean()) if len(h) else None,
        m_easy=float(e.mean()) if len(e) else None,
        n_hard=int(len(h)),
        n_easy=int(len(e)),
        n_dropped_both=len(both),
    )
    if res["m_hard"] is not None and res["m_easy"] is not None:
        res["m_hard_minus_m_easy_pp"] = 100 * (res["m_hard"] - res["m_easy"])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser(description="Missingness by resistance class, from the stage 1 per-variant table.")
    ap.add_argument("--per-variant", required=True)
    ap.add_argument("--eggnog", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run(a.per_variant, a.eggnog, a.out)


if __name__ == "__main__":
    main()
