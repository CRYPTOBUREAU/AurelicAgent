"""The full pipeline must be runnable without touching an internal object."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pbi.cli import main


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    return tmp_path


def test_synth_writes_records_and_truth_to_separate_files(workspace, capsys):
    assert main(["synth", "--scenario", "regime_sequence", "--out", str(workspace)]) == 0
    records = workspace / "regime_sequence.records.jsonl"
    truth = workspace / "regime_sequence.truth.json"
    assert records.exists() and truth.exists()

    payload = json.loads(truth.read_text())
    assert payload["scenario"] == "regime_sequence"
    assert payload["changepoints"]

    # no record carries a regime label
    for line in records.read_text().splitlines():
        record = json.loads(line)
        assert set(record) <= {
            "target_id", "sensor_id", "timestamp", "channel", "value", "unit", "attributes"
        }
        assert not record["attributes"]


def test_unknown_scenario_is_refused(workspace):
    with pytest.raises(SystemExit, match="unknown scenario"):
        main(["synth", "--scenario", "not_a_scenario", "--out", str(workspace)])


def test_end_to_end_cli_walkthrough(workspace, capsys):
    """synth -> ingest -> baseline -> analyze -> assess -> explain -> fingerprint."""
    db = str(workspace / "pbi.db")
    records = workspace / "regime_sequence.records.jsonl"

    main(["synth", "--scenario", "regime_sequence", "--out", str(workspace)])
    # trim to two regimes so the walkthrough stays quick
    lines = records.read_text().splitlines()
    kept = [line for line in lines if json.loads(line)["timestamp"] < 14400]
    records.write_text("\n".join(kept) + "\n")

    assert main(["ingest", "--db", db, "--records", str(records)]) == 0
    assert "accepted" in capsys.readouterr().out

    assert main(["baseline", "--db", db]) == 0
    baseline_out = capsys.readouterr().out
    assert "HISTORICAL" in baseline_out
    assert "contamination" in baseline_out

    assert main(["analyze", "--db", db]) == 0
    analyze_out = capsys.readouterr().out
    assert "assessment " in analyze_out
    assert "fingerprint " in analyze_out

    assert main(["assess", "--db", db]) == 0
    assessed = capsys.readouterr().out
    for section in ("OBSERVED", "DETECTED", "INFERRED", "HYPOTHESES", "PROVENANCE"):
        assert section in assessed

    assert main(["assess", "--db", db, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["is_conclusion"] is False
    assert payload["kind"] == "PBIAssessment"

    assert main(["explain", "--db", db]) == 0
    explained = capsys.readouterr().out
    assert "EXPLANATION OF" in explained
    assert "ROOT OBSERVATIONS" in explained

    assert main(["fingerprint", "--db", db]) == 0
    fingerprint = json.loads(capsys.readouterr().out)
    assert fingerprint["kind"] == "BehavioralFingerprint"
    assert fingerprint["temporal_signature"]["event_rate_per_s"] is not None


def test_compare_reports_no_causal_claim(workspace, capsys):
    db = str(workspace / "pbi.db")
    records = workspace / "regime_sequence.records.jsonl"
    main(["synth", "--scenario", "regime_sequence", "--out", str(workspace)])
    lines = records.read_text().splitlines()
    kept = [line for line in lines if json.loads(line)["timestamp"] < 14400]
    records.write_text("\n".join(kept) + "\n")

    main(["ingest", "--db", db, "--records", str(records)])
    main(["analyze", "--db", db])
    capsys.readouterr()
    main(["fingerprint", "--db", db])
    fingerprint_id = json.loads(capsys.readouterr().out)["id"]

    assert main(["compare", "--db", db, "--left", fingerprint_id, "--right", fingerprint_id]) == 0
    out = capsys.readouterr().out
    assert "overall similarity  1.0000" in out
    assert "causal_claim=NONE" in out
    assert "identity_claim=NONE" in out
    assert "does not establish common causation" in out


def test_analyze_without_ingest_is_refused(workspace):
    db = str(workspace / "empty.db")
    with pytest.raises(SystemExit, match="no target has been declared"):
        main(["analyze", "--db", db])
