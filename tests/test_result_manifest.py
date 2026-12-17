import json
import subprocess
import sys


def test_manifest_covers_every_file_and_reports_config_coverage(tmp_path):
    results = tmp_path / "results"
    (results / "run_a").mkdir(parents=True)
    (results / "run_b").mkdir(parents=True)
    (results / "run_a" / "metrics.csv").write_text("drug,nap\nAMP,0.9\n")
    (results / "run_a" / "config_used.yaml").write_text("seed: 42\n")
    (results / "run_b" / "summary.json").write_text('{"x": 1}\n')
    out = tmp_path / "manifest.json"
    subprocess.run(
        [sys.executable, "-m", "trilens.analysis.result_manifest", "--results", str(results), "--out", str(out)],
        check=True,
        capture_output=True,
    )
    d = json.loads(out.read_text())
    assert d["summary"]["folders"] == 2
    assert d["summary"]["files"] == 3
    assert d["summary"]["with_config"] == ["run_a"]
    assert d["summary"]["with_environment"] == []
    entry = d["folders"]["run_a"]["run_a/metrics.csv"]
    assert len(entry["sha256"]) == 64
    assert entry["bytes"] == 17
