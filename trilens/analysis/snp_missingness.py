"""Stage 1 of W19: how often does a genotype call fail, and where?

`genotype_column` turns an absent or negative call into a reference call, so the
built matrix cannot tell "not called" from "matches the reference". This streams
the same file with the same filters and records, per variant, how many calls were
absent before that substitution. It builds no matrix, so it is cheap.
"""
from __future__ import annotations

import argparse
import json
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from trilens.data.snp_matrix_from_vcf import MIN_MAF, PROGRESS_INTERVAL, select_samples

EQUIVALENCE_CHECK_VARIANTS = 5000


def missing_mask(genotypes, indices):
    """True where the call is absent or negative, i.e. where the build writes a 0."""
    out = np.zeros(len(indices), dtype=bool)
    for k, i in enumerate(indices):
        g = genotypes[i]
        if g is None:
            out[k] = True
            continue
        allele = g[0]
        if allele is None or allele < 0:
            out[k] = True
    return out


def measure(vcf_path, sra_map_path, pheno_path, out_dir, min_maf=MIN_MAF):
    from cyvcf2 import VCF

    sra_map = pd.read_csv(sra_map_path)
    pheno = pd.read_csv(pheno_path)
    vcf = VCF(vcf_path)
    indices, genomes, _ = select_samples(vcf.samples, sra_map, pheno)
    n = len(indices)
    if n == 0:
        raise SystemExit("no samples matched the phenotype table")

    positions, miss_counts = [], []
    per_sample = np.zeros(n, dtype=np.int64)
    n_streamed = n_indel = n_low_maf = 0
    start = datetime.now()
    for v in vcf:
        n_streamed += 1
        if n_streamed % PROGRESS_INTERVAL == 0:
            elapsed = (datetime.now() - start).total_seconds()
            print(f"  streamed {n_streamed:,}, kept {len(positions):,}, {elapsed:.0f} s", flush=True)
        ref = (v.REF or "").upper()
        alts = [(a or "").upper() for a in (v.ALT or [])]
        if len(ref) != 1 or not alts or any(len(a) != 1 for a in alts):
            n_indel += 1
            continue
        # The same MAF filter the build applies, computed the same way, so the
        # variant set measured here is the variant set the model sees.
        alleles = v.genotype.array()[indices, 0]
        miss = alleles < 0
        col = np.where(miss, 0, alleles).astype(np.int8)
        if n_streamed <= EQUIVALENCE_CHECK_VARIANTS:
            if not np.array_equal(miss, missing_mask(v.genotypes, indices)):
                raise SystemExit(f"vectorised read disagrees with the build's rule at record {n_streamed}")
        n_ref = int((col == 0).sum())
        n_alt = int((col > 0).sum())
        if min(n_ref, n_alt) / n < min_maf:
            n_low_maf += 1
            continue
        positions.append(f"{v.CHROM}:{v.POS}:{ref}>{','.join(alts)}")
        miss_counts.append(int(miss.sum()))
        per_sample += miss
    vcf.close()

    miss_counts = np.array(miss_counts, dtype=np.int64)
    rate = miss_counts / n
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"variant": positions, "n_missing": miss_counts, "missing_rate": rate}).to_csv(
        out_dir / "per_variant_missingness.csv.gz", index=False
    )
    with open(out_dir / "per_sample_missingness.pkl", "wb") as fh:
        pickle.dump({"genomes": np.array(genomes), "n_missing": per_sample, "n_variants": len(positions)}, fh)

    summary = {
        "n_samples": int(n),
        "n_variants_kept": int(len(positions)),
        "n_indels_removed": int(n_indel),
        "n_low_maf_removed": int(n_low_maf),
        "overall_missing_fraction": float(miss_counts.sum() / (len(positions) * n)) if positions else 0.0,
        "variant_missing_rate_mean": float(rate.mean()) if positions else 0.0,
        "variant_missing_rate_median": float(np.median(rate)) if positions else 0.0,
        "variant_missing_rate_p90": float(np.percentile(rate, 90)) if positions else 0.0,
        "variant_missing_rate_max": float(rate.max()) if positions else 0.0,
        "variants_over_5pc_missing": int((rate > 0.05).sum()),
        "variants_over_20pc_missing": int((rate > 0.20).sum()),
    }
    with open(out_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    for k, v2 in summary.items():
        print(f"  {k}: {v2}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Measure genotype missingness in the Arcadia variant file.")
    ap.add_argument("--vcf", required=True)
    ap.add_argument("--sra-map", required=True)
    ap.add_argument("--phenotypes", required=True)
    ap.add_argument("--out", default="results/snp_missingness")
    a = ap.parse_args()
    measure(a.vcf, a.sra_map, a.phenotypes, a.out)


if __name__ == "__main__":
    main()
