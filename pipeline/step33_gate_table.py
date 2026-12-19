from trilens.cli import module, run_step

if __name__ == "__main__":
    run_step(
        "Average the mixture-of-experts gate weights over the test strains and "
        "write one row per antibiotic.",
        module("trilens.experiments.gate_table"),
    )
