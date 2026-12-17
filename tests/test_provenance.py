import json

from trilens.utils.provenance import digest, write


def test_digest_is_stable_and_reports_size(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("hello")
    d1 = digest(f)
    d2 = digest(f)
    assert d1 == d2
    assert d1["bytes"] == 5
    assert len(d1["sha256"]) == 64
    assert d1["partial"] is False


def test_digest_returns_none_for_a_missing_file(tmp_path):
    assert digest(tmp_path / "nope.txt") is None


def test_digest_changes_with_content(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_text("one")
    b.write_text("two")
    assert digest(a)["sha256"] != digest(b)["sha256"]


def test_write_records_inputs_libraries_and_commit(tmp_path):
    src = tmp_path / "in.csv"
    src.write_text("x,y\n1,2\n")
    out = write(tmp_path / "run", inputs=[src], extra={"split": "st_grouped_5fold"})
    record = json.loads(out.read_text())
    assert out.name == "environment.json"
    assert record["inputs"][str(src)]["bytes"] == 8
    assert "numpy" in record["libraries"]
    assert "sha" in record["git"]
    assert record["run"]["split"] == "st_grouped_5fold"
    assert record["written_at"].endswith("+00:00")


def test_write_creates_the_directory(tmp_path):
    out = write(tmp_path / "deep" / "nested")
    assert out.is_file()
