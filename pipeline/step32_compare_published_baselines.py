from trilens.cli import module, run_step

if __name__ == "__main__":
    run_step(
        "Score the full stack, a determinant rule and a sparse linear model on determinant calls "
        "on the same lineage holdout strains.",
        module("trilens.experiments.published_baselines"),
    )
