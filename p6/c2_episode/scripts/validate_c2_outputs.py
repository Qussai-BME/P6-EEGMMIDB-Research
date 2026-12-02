#!/usr/bin/env python3
"""Validate full C2 Arm E outputs against their replay and simulator evidence.

This is an integrity/provenance audit, not a scientific re-analysis. It verifies
all 27,000 registered E episodes, their deterministic replay CSVs, complete
final MyoSim result objects, and the final-attempt event log used for primary
outcomes. A successful report is required before confirmatory C2 analysis.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c2_emulator_pilot import build, window_seq
from p6_execution_utils import validate_emulator_grid, parse_bool_series


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def close(a, b, tol=1e-8):
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tol)


def compare_replay(path: Path, row) -> list[str]:
    issues: list[str] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        expected_header = ["timestamp_s", "label", "confidence", "source_subject", "modality", "model_version", "window_id"]
        if reader.fieldnames != expected_header:
            return [f"{row.episode_id}: replay CSV header mismatch"]
        actual = list(reader)
    if len(actual) != 70:
        return [f"{row.episode_id}: replay has {len(actual)} rows, expected 70"]

    rng = np.random.default_rng(int(row.seed))
    expected_events = build(
        window_seq(rng, "OPEN", float(row.q), str(row.regime), float(row.rho), 10),
        window_seq(rng, "CLOSE", float(row.q), str(row.regime), float(row.rho), 10),
    )
    for i, (actual_row, (t, label, confidence)) in enumerate(zip(actual, expected_events)):
        expected_values = {
            "timestamp_s": f"{t:.3f}",
            "label": str(label),
            "confidence": f"{confidence:.3f}",
            "source_subject": "probe",
            "modality": "eeg-replay",
            "model_version": "probe",
            "window_id": f"{i:04d}",
        }
        for key, value in expected_values.items():
            if actual_row.get(key) != value:
                issues.append(f"{row.episode_id}: replay row {i} {key} differs from seeded design")
                return issues
    if str(row.decoy_label) != str(expected_events[20][1]) or not close(row.decoy_confidence, float(f"{expected_events[20][2]:.3f}")):
        issues.append(f"{row.episode_id}: decoy label/confidence differs from replay first window")
    if str(row.grasp_label) != str(expected_events[40][1]) or not close(row.grasp_confidence, float(f"{expected_events[40][2]:.3f}")):
        issues.append(f"{row.episode_id}: grasp label/confidence differs from replay first window")
    return issues


def load_and_check_simulator_result(run_dir: Path, row, false_grasp_from_log: bool) -> list[str]:
    issues: list[str] = []
    eid = str(row.episode_id)
    result_path = run_dir / "results" / "simulator_results" / "E" / f"{eid}.json"
    sidecar_path = run_dir / "results" / "run_json" / f"{eid}.json"
    if not result_path.is_file():
        return [f"{eid}: missing complete simulator result JSON"]
    if not sidecar_path.is_file():
        return [f"{eid}: missing per-episode summary JSON"]
    if sha256(result_path) != str(row.simulator_result_sha256):
        issues.append(f"{eid}: simulator result SHA-256 differs from aggregate table")
    # The sidecar is parsed below; its integrity is tied to the aggregate row
    # through exact field-by-field comparison rather than a meaningless
    # comparison against an empty digest.
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return issues + [f"{eid}: invalid simulator/sidecar JSON: {type(exc).__name__}: {exc}"]

    # Summary sidecar and aggregate CSV must describe the same episode record.
    keys = ["episode_id", "arm", "q", "regime", "rho", "cell_index", "seed", "decoy_label",
            "decoy_confidence", "grasp_label", "grasp_confidence", "task_completion", "false_grasp",
            "miss", "cue_correct_success", "invalid_state_detected", "invalid_state_reruns",
            "grasp_onset", "csv_sha256", "simulator_result_sha256"]
    for key in keys:
        if key not in sidecar:
            issues.append(f"{eid}: sidecar missing {key}")
            continue
        expected = getattr(row, key)
        actual = sidecar[key]
        if key in {"q", "rho", "decoy_confidence", "grasp_confidence", "grasp_onset"}:
            if pd.isna(expected):
                if actual is not None:
                    issues.append(f"{eid}: sidecar {key} differs from aggregate table")
            elif actual is None or not close(actual, expected):
                issues.append(f"{eid}: sidecar {key} differs from aggregate table")
        elif key == "grasp_onset" and pd.isna(expected):
            if actual is not None:
                issues.append(f"{eid}: sidecar grasp_onset should be null")
        elif str(actual) != str(expected):
            issues.append(f"{eid}: sidecar {key} differs from aggregate table")

    metrics = result.get("task_metrics")
    transitions = result.get("task_transitions")
    if not isinstance(metrics, dict) or not isinstance(transitions, list):
        return issues + [f"{eid}: simulator result lacks task_metrics/task_transitions"]
    task_completion = metrics.get("final_state") == "COMPLETE"
    onset_values = []
    for transition in transitions:
        if isinstance(transition, dict) and transition.get("reason") == "decoded_grasp_command":
            try:
                value = float(transition.get("timestamp_s"))
                if not math.isfinite(value):
                    raise ValueError("non-finite timestamp")
                onset_values.append(value)
            except (TypeError, ValueError):
                issues.append(f"{eid}: decoded grasp transition has an invalid timestamp")
    if len(onset_values) > 1:
        issues.append(f"{eid}: multiple decoded grasp transitions found")
    onset = onset_values[0] if onset_values else None
    invalid = bool(result.get("invalid_state_detected", False))
    reruns = int(row.invalid_state_reruns)
    if reruns not in (0, 1):
        issues.append(f"{eid}: invalid_state_reruns must be 0 or 1")
    if invalid and reruns != 1:
        issues.append(f"{eid}: invalid final state must show exactly one retry")
    if bool(row.task_completion) != task_completion:
        issues.append(f"{eid}: task_completion does not match complete simulator result")
    if bool(row.invalid_state_detected) != invalid:
        issues.append(f"{eid}: invalid_state_detected does not match simulator result")
    if bool(row.false_grasp) != bool(false_grasp_from_log):
        issues.append(f"{eid}: false_grasp does not reproduce from final-attempt event log")
    if onset is None:
        if not pd.isna(row.grasp_onset) or not bool(row.miss):
            issues.append(f"{eid}: missing decoded grasp transition is not reflected in miss/grasp_onset")
    else:
        if pd.isna(row.grasp_onset) or not close(row.grasp_onset, onset):
            issues.append(f"{eid}: grasp_onset does not match simulator transition")
        if bool(row.miss):
            issues.append(f"{eid}: miss is true despite a decoded grasp transition")
    expected_success = bool(task_completion and onset is not None and 4.0 <= onset <= 5.5
                            and not false_grasp_from_log and not invalid)
    if bool(row.cue_correct_success) != expected_success:
        issues.append(f"{eid}: cue_correct_success does not reproduce from simulator evidence")
    return issues


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--max-issues", type=int, default=100)
    args = ap.parse_args()
    root = Path(args.run_dir).expanduser().resolve()
    issues: list[str] = []
    results = root / "results"
    table_path = results / "emulator_episodes.csv"
    status_path = results / "WP2_STATUS.json"
    analytic_path = results / "ANALYTIC_CROSSCHECK.json"
    log_path = root / "logs" / "E_events.csv.gz"
    for path in (table_path, status_path, analytic_path, log_path):
        if not path.is_file():
            issues.append(f"Missing required C2 Arm E evidence: {path.relative_to(root)}")
    if issues:
        print(json.dumps({"passed": False, "issues": issues}, indent=2))
        return 2

    status = json.loads(status_path.read_text(encoding="utf-8"))
    frame = pd.read_csv(table_path)
    try:
        frame = validate_emulator_grid(frame, status)
    except Exception as exc:
        print(json.dumps({"passed": False, "issues": [f"Arm E grid validation: {type(exc).__name__}: {exc}"]}, indent=2))
        return 2

    analytic = json.loads(analytic_path.read_text(encoding="utf-8"))
    if analytic.get("pass") is not True or len(analytic.get("cells", [])) != 18:
        issues.append("ANALYTIC_CROSSCHECK must pass and contain all 18 rho=1 q/regime cells")

    expected_ids = set(frame.episode_id.astype(str))
    replay_dir = root / "replay_csv" / "E"
    replay_ids = {p.stem for p in replay_dir.glob("*.csv")} if replay_dir.is_dir() else set()
    if replay_ids != expected_ids:
        issues.append(f"Arm E replay CSV ID set differs from aggregate table (expected {len(expected_ids)}, found {len(replay_ids)})")
    side_dir = results / "run_json"
    side_ids = {p.stem for p in side_dir.glob("E_*.json")} if side_dir.is_dir() else set()
    if side_ids != expected_ids:
        issues.append(f"Arm E per-episode JSON ID set differs from aggregate table (expected {len(expected_ids)}, found {len(side_ids)})")
    sim_dir = results / "simulator_results" / "E"
    sim_ids = {p.stem for p in sim_dir.glob("*.json")} if sim_dir.is_dir() else set()
    if sim_ids != expected_ids:
        issues.append(f"Arm E complete simulator-result ID set differs from aggregate table (expected {len(expected_ids)}, found {len(sim_ids)})")

    # The full event stream is concatenated gzip members (one CSV header per episode).
    final_attempt_counts: dict[str, int] = {}
    false_grasp_ids: set[str] = set()
    seen_attempts: dict[str, set[int]] = {}
    try:
        with gzip.open(log_path, "rt", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for log_row in reader:
                if log_row.get("attempt_index") == "attempt_index":
                    continue
                eid = str(log_row.get("episode_id", ""))
                if eid not in expected_ids:
                    issues.append(f"Event log contains unknown episode ID {eid!r}")
                    continue
                try:
                    attempt = int(log_row["attempt_index"])
                    t = float(log_row["timestamp_s"])
                except Exception:
                    issues.append(f"{eid}: malformed event-log row")
                    continue
                if attempt not in (1, 2) or not math.isfinite(t):
                    issues.append(f"{eid}: invalid attempt index or timestamp in event log")
                    continue
                seen_attempts.setdefault(eid, set()).add(attempt)
                # False grasp definition copied exactly from run_optional_c2_arms.result_from.
                if (2.0 <= t < 4.0 and log_row.get("controller_state") == "EXECUTING"
                        and log_row.get("released_command") == "CLOSE"):
                    false_grasp_ids.add(eid + f"#{attempt}")
    except Exception as exc:
        issues.append(f"Could not read concatenated E event-log gzip stream: {type(exc).__name__}: {exc}")

    for row in frame.itertuples(index=False):
        eid = str(row.episode_id)
        if len(issues) >= args.max_issues:
            break
        replay_path = replay_dir / f"{eid}.csv"
        if replay_path.is_file():
            if sha256(replay_path) != str(row.csv_sha256):
                issues.append(f"{eid}: replay CSV SHA-256 differs from aggregate table")
            else:
                issues.extend(compare_replay(replay_path, row))
        reruns = int(row.invalid_state_reruns)
        final_attempt = reruns + 1
        expected_attempts = {1} if reruns == 0 else {1, 2}
        actual_attempts = seen_attempts.get(eid, set())
        if actual_attempts != expected_attempts:
            issues.append(f"{eid}: event-log attempts {sorted(actual_attempts)} differ from expected {sorted(expected_attempts)}")
        if final_attempt not in actual_attempts:
            issues.append(f"{eid}: final attempt {final_attempt} is absent from event log")
        false_final = f"{eid}#{final_attempt}" in false_grasp_ids
        issues.extend(load_and_check_simulator_result(root, row, false_final))

    report = {
        "schema": "P6-C2-OUTPUT-VALIDATION-v1",
        "passed": not issues,
        "arm": "E",
        "episodes_expected": 27000,
        "episodes_validated": len(frame),
        "replay_csvs_expected": 27000,
        "per_episode_json_expected": 27000,
        "simulator_results_expected": 27000,
        "checks": [
            "registered 54 x 500 Arm E grid and deterministic seed mapping",
            "all replay CSVs hash-verified and reconstructed from their registered RNG seeds",
            "per-episode summary JSON provenance checked",
            "complete final MyoSim result JSONs hash-verified and outcome fields reproduced",
            "concatenated attempt event log checked and false-grasp endpoint recomputed from final attempt only",
            "all 18 rho=1 analytic cross-check cells passed",
        ],
        "issues": issues[:args.max_issues],
    }
    report_path = results / "C2_OUTPUT_VALIDATION.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if not issues else 2


if __name__ == "__main__":
    raise SystemExit(main())
