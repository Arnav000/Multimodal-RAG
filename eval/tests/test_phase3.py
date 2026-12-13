import csv

import pytest

from eval import judge_calibration as jc
from eval.tests.helpers import record, write_result


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(jc, "RESULTS_DIR", tmp_path)
    judge = ["correct", "correct", "partial", "wrong", "correct", "wrong"]
    write_result(tmp_path, "baseline", "dev", [record(f"q{i}", correctness=c) for i, c in enumerate(judge)])
    return tmp_path


def fill(path, labels):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["human_label"] = labels[row["id"]]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=jc.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def test_export_is_blind_and_deterministic(results):
    assert jc.main(["export", "--n", "4"]) == 0
    path = results / "judge_calibration__baseline.csv"
    first = path.read_text(encoding="utf-8-sig")
    assert "correctness" not in first and "reason" not in first  # judge labels hidden
    assert len(first.strip().splitlines()) == 5
    assert jc.main(["export", "--n", "4"]) == 0
    assert path.read_text(encoding="utf-8-sig") == first


def test_score_agreement_kappa_and_disagreements(results, capsys):
    jc.main(["export", "--n", "6"])
    path = results / "judge_calibration__baseline.csv"
    # judge: q0 c, q1 c, q2 p, q3 w, q4 c, q5 w ; human disagrees on q1 and q2
    fill(path, {"q0": "correct", "q1": "partial", "q2": "wrong", "q3": "wrong", "q4": "correct", "q5": "Wrong"})
    assert jc.main(["score"]) == 0
    out = (results / "judge_calibration__baseline.json").read_text(encoding="utf-8")
    import json
    data = json.loads(out)
    assert data["exact_agreement"]["display"] == "4/6 (66.7%)"
    assert data["correct_vs_not_agreement"]["display"] == "5/6 (83.3%)"
    # po = 4/6; human c2 p1 w3, judge c3 p1 w2 -> pe = (6+1+6)/36
    assert data["cohen_kappa"] == pytest.approx((4 / 6 - 13 / 36) / (1 - 13 / 36))
    assert [d["id"] for d in data["disagreements"]] == ["q1", "q2"]
    assert "you said partial, judge said correct" in capsys.readouterr().out


def test_refuses_to_overwrite_labels_and_rejects_bad_labels(results):
    jc.main(["export", "--n", "2"])
    path = results / "judge_calibration__baseline.csv"
    with path.open(newline="", encoding="utf-8-sig") as f:
        ids = [r["id"] for r in csv.DictReader(f)]
    fill(path, {ids[0]: "maybe", ids[1]: "correct"})
    assert jc.main(["export", "--n", "2"]) == 1
    assert jc.main(["score"]) == 1


def test_reads_excel_cp1252_csv(results):
    jc.main(["export", "--n", "1"])
    path = results / "judge_calibration__baseline.csv"
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rows[0]["human_label"], rows[0]["human_notes"] = "correct", "caf\u00e9"
    with path.open("w", newline="", encoding="cp1252") as f:
        writer = csv.DictWriter(f, fieldnames=jc.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    assert jc.main(["score"]) == 0
