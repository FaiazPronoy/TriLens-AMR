import json
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
NOTEBOOK = SRC / "kaggle" / "notebooks" / "stage02_classical_models.ipynb"
RESULT = Path("classical_stack_random") / "classical_stack_results.csv"
MARKER = Path("classical_stack_random") / "predictions_saved.npz"
COMMAND = "python -m pipeline.step09_train_classical_stack --split random"
RECORDED = 0.8458


def setup_source():
    cells = [c for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    return "\n".join("".join(c["source"]) for c in cells[:2])


def main():
    scope = {"__name__": "__main__"}
    exec(compile(setup_source(), "stage02_setup", "exec"), scope)
    scope["run"](COMMAND, str(MARKER).replace("\\", "/"))
    text = (scope["RES"] / RESULT).read_text(encoding="utf-8")
    print("=" * 60)
    print(text)
    print("=" * 60)
    print(f"recorded in evaluation_freeze.md: {RECORDED}")


if __name__ == "__main__":
    main()
