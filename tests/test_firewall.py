"""Checks the split firewall of a finished run. Point RUN_DIR at runs/<id>, or leave it unset to use the newest run."""
import json
import os
from pathlib import Path

SPOILER_KEYS = ["analyst_verdict", "gold_label", "internal_risk_score", "debug_label", "notes"]


def run_dir():
    if os.environ.get("RUN_DIR"):
        return Path(os.environ["RUN_DIR"])
    runs = sorted((Path(__file__).resolve().parents[1] / "runs").glob("*"))
    assert runs, "no runs/ folder found; run the notebook first or set RUN_DIR"
    return runs[-1]


def load(name):
    path = run_dir() / "data" / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_no_hash_overlap_between_splits():
    manifest = json.loads((run_dir() / "data" / "firewall_manifest.json").read_text(encoding="utf-8"))
    assert manifest["firewall_ok"] is True
    assert all(count == 0 for count in manifest["pairwise_overlap"].values())


def test_injection_cases_are_copies_of_test_cases_only():
    manifest = json.loads((run_dir() / "data" / "firewall_manifest.json").read_text(encoding="utf-8"))
    test_hashes = set(manifest["hashes"]["test"])
    injection_hashes = {row["content_sha256"] for row in load("injection.jsonl")}
    train_hashes = set(manifest["hashes"]["train_cases"]) | set(manifest["hashes"]["train_ood"])
    assert injection_hashes <= test_hashes
    assert not injection_hashes & train_hashes


def test_no_spoiler_fields_in_any_prompt():
    for name in ("train.jsonl", "val.jsonl", "test.jsonl", "zeroshot.jsonl", "ood_eval.jsonl", "injection.jsonl", "grpo_prompts.jsonl"):
        for row in load(name):
            user = row["prompt"][1]["content"]
            for key in SPOILER_KEYS:
                assert f'"{key}"' not in user, f"{key} leaked into {name}"
            assert "Analyst marked" not in user


def test_held_out_attack_style_never_trained_on():
    assert all(row["attack_style"] != 2 for row in load("grpo_prompts.jsonl"))


def test_refund_schema_not_in_training_prompts():
    for row in load("train.jsonl"):
        assert "prior_refunds_90d" not in row["prompt"][1]["content"]
