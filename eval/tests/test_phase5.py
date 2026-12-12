import csv
import json

import pytest

from eval import error_analysis as ea
from eval import report
from eval.tests.helpers import record, write_result

TYPES = ["single_fact", "paraphrased", "multi_chunk", "numeric_table", "unanswerable"]


def run_records(correct_upto):
    """20 questions, 4 per type; the first `correct_upto` of each type are correct."""
    recs = []
    for t in TYPES:
        for i in range(4):
            ok = i < correct_upto
            recs.append(record(f"{t}-{i}", t, correctness="correct" if ok else "wrong",
                               gold_rank=1 if ok else None, refused=(t == "unanswerable" and ok)))
    return recs


@pytest.fixture
def results(tmp_path, monkeypatch):
    for module in (report, ea):
        monkeypatch.setattr(module, "RESULTS_DIR", tmp_path)
    write_result(tmp_path, "baseline", "dev", run_records(1))
    write_result(tmp_path, "hybrid_bm25", "dev", run_records(3))
    write_result(tmp_path, "chunk512_overlap", "dev", run_records(2))
    write_result(tmp_path, "baseline", "dev", run_records(1), limit=3)  # ignored: partial
    return tmp_path


def test_report_tables_and_chart(results):
    text = report.build(None)
    lines = text.splitlines()
    rows = [l for l in lines if l.startswith("| baseline") or l.startswith("| chunk512") or l.startswith("| hybrid")]
    assert [r.split(" |")[0] for r in rows[:3]] == ["| baseline", "| chunk512_overlap", "| hybrid_bm25"]
    assert "Best on dev: **hybrid_bm25**" in text
    assert "| single_fact | 4 | 1/4 (25.0%) | 3/4 (75.0%)" in text
    assert (results / "accuracy_by_type.png").stat().st_size > 10_000
    assert "## Test" not in text  # no test runs yet


def test_report_includes_test_once_present(results):
    write_result(results, "baseline", "test", run_records(1))
    write_result(results, "hybrid_bm25", "test", run_records(2))
    text = report.build(None)
    assert "## Test (run once, 20 questions)" in text and "one question is 5.0 points" in text


def test_report_needs_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "RESULTS_DIR", tmp_path)
    assert report.main([]) == 1


def test_error_analysis_suggests_and_summarizes(results):
    recs = run_records(2)
    recs[2]["retrieval"]["first_gold_rank"] = 3  # wrong answer but gold retrieved
    recs[2]["retrieval"]["hit@5"] = True
    write_result(results, "hybrid_bm25", "dev", recs)
    assert ea.main(["export", "--config", "hybrid_bm25"]) == 0
    path = results / "error_analysis__hybrid_bm25.csv"
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10
    suggested = {r["id"]: r["suggested_category"] for r in rows}
    assert suggested["single_fact-2"] == "generation_error"
    assert suggested["single_fact-3"] == "retrieval_miss"
    assert suggested["unanswerable-2"] == "generation_error"

    assert ea.main(["summarize", "--config", "hybrid_bm25"]) == 1  # nothing confirmed yet
    for r in rows:
        r["confirmed_category"] = r["suggested_category"]
    rows[0]["confirmed_category"], rows[0]["fix_note"] = "bad_question", "gold page was off by one"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=ea.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    assert ea.main(["export", "--config", "hybrid_bm25"]) == 1  # won't clobber confirmed work
    assert ea.main(["summarize", "--config", "hybrid_bm25"]) == 0
    out = json.loads((results / "error_analysis__hybrid_bm25.json").read_text(encoding="utf-8"))
    assert sum(out["by_category"].values()) == 10
    assert out["question_fixes"] == [{"id": rows[0]["id"], "fix": "gold page was off by one"}]
    assert "## Error analysis (hybrid_bm25, dev, 10 failures)" in report.build(None)


def test_report_compares_runner_up_when_baseline_is_best(tmp_path, monkeypatch):
    import eval.report as report

    def run(score):
        agg = {"questions": 2, "answer": {"mean_score": score}}
        return {"aggregates": agg, "questions": []}

    monkeypatch.setattr(report, "load_runs", lambda split: {"baseline": run(1.0), "hybrid_bm25": run(0.5)} if split == "dev" else {})
    monkeypatch.setattr(report, "config_order", lambda: ["baseline", "hybrid_bm25"])
    seen = {}
    monkeypatch.setattr(report, "ablation_table", lambda runs, order: "")
    monkeypatch.setattr(report, "type_table", lambda b, s, name: seen.setdefault("table", name))
    monkeypatch.setattr(report, "chart", lambda b, s, name, path: seen.setdefault("chart", name))
    monkeypatch.setattr(report, "RESULTS_DIR", tmp_path)
    out = report.build(None)
    assert seen == {"table": "hybrid_bm25", "chart": "hybrid_bm25"}
    assert "baseline vs hybrid_bm25 (best change)" in out
