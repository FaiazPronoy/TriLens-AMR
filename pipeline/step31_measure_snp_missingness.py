from trilens.cli import module, run_step

if __name__ == "__main__":
    run_step(
        "Measure how often a genotype call fails, before the build turns it into a reference call.",
        module("trilens.analysis.snp_missingness"),
    )
