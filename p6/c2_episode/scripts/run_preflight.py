#!/usr/bin/env python3
"""P6 fast-track preflight.

This validates the portable C2 controller/simulator interface. It does NOT claim
that the historical C1 regression fixtures were reproduced: those fixture files
were not present in the minimal handoff. Full profile is required before a full
WP5 run; smoke profile is permitted only for an explicitly authorized <=10-subject pilot.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, subprocess, sys, time
from pathlib import Path
import numpy as np
import scipy, pandas as pd, sklearn, mne, pyriemann, mujoco, yaml, statsmodels, matplotlib, patsy, imageio, PIL

HERE = Path(__file__).resolve()
C2 = HERE.parents[1]
PROJECT = C2.parents[1]
OUT = Path(os.environ.get("C2_OUT", str(C2))).expanduser().resolve()
SCRIPTS = C2 / "scripts"
sys.path.insert(0, str(SCRIPTS))
from c2_runner import run
from c2_emulator_pilot import build, score, window_seq
from p6_execution_utils import check_deterministic_episode_replays, check_v4_timing_gate

EXPECTED_MYO_COMMIT = "67ee74e3230b068b5db760efa15da3669e315eb3"
EXPECTED_CONFIG_SHA = "4f2ad2493d35b2bd8e8d1554fb6660be0f1f69cdd0e4abae8034484316907f36"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def versions() -> dict:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__, "mne": mne.__version__,
        "pyriemann": pyriemann.__version__, "mujoco": mujoco.__version__,
        "statsmodels": statsmodels.__version__, "patsy": patsy.__version__,
        "matplotlib": matplotlib.__version__, "pyyaml": yaml.__version__,
        "imageio": imageio.__version__, "pillow": PIL.__version__,
    }


def canon_result(events) -> str:
    result, log = run(events)
    result.pop("provenance", None)
    return json.dumps({"result": result, "log": log}, sort_keys=True, separators=(",", ":"), default=str)


def main() -> int:
    if platform.python_version() != "3.12.3":
        raise SystemExit(f"P6 environment is pinned to Python 3.12.3; current runtime is {platform.python_version()}.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--output-dir", required=True, help="A new, empty RUN_ID directory; never reuse an existing run directory for preflight.")
    args = parser.parse_args()
    global OUT
    OUT = Path(args.output_dir).expanduser().resolve()
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"Preflight output directory is not empty: {OUT}. Preserve the old run and choose a new RUN_ID.")
    for sub in ["registry", "results", "config", "replay_csv/R1", "logs", "figures"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    profile = args.profile
    n_oracle = 10 if profile == "smoke" else 100
    n_floor = 20 if profile == "smoke" else 100
    n_determinism = 3 if profile == "smoke" else 20
    n_x0 = 10 if profile == "smoke" else 100
    n_v5 = 10 if profile == "smoke" else 100

    myo_dir = Path(os.environ.get("MYOSIM_DIR", "")).expanduser().resolve()
    if not myo_dir.is_dir():
        raise SystemExit("MYOSIM_DIR must point to a local MyoSim checkout at the recorded commit.")
    commit_proc = subprocess.run(["git", "-C", str(myo_dir), "rev-parse", "HEAD"], capture_output=True, text=True)
    if commit_proc.returncode != 0:
        raise SystemExit(f"Could not inspect MyoSim Git commit: {commit_proc.stderr}")
    myo_commit = commit_proc.stdout.strip()
    if myo_commit != EXPECTED_MYO_COMMIT:
        raise SystemExit(f"Wrong MyoSim commit: {myo_commit}; expected {EXPECTED_MYO_COMMIT}")
    myo_status = subprocess.run(["git", "-C", str(myo_dir), "status", "--porcelain", "--untracked-files=all"], capture_output=True, text=True)
    if myo_status.returncode != 0 or myo_status.stdout.strip():
        raise SystemExit("MyoSim working tree is not clean. Commit or remove all modifications/untracked files before preflight; a matching HEAD alone is not sufficient.")

    c2_config = C2 / "config" / "p6_c2_mysim.yaml"
    c1_config = PROJECT / "p6" / "c_mi_r04_primary" / "configs" / "p6_mi_r04_mysim.yaml"
    config_sha = sha256(c2_config)
    if config_sha != EXPECTED_CONFIG_SHA:
        raise SystemExit(f"C2 controller config hash mismatch: {config_sha}")
    if not c1_config.is_file() or sha256(c1_config) != config_sha:
        raise SystemExit("C1 compatibility config copy missing or not byte-identical to the registered C2 config copy.")

    # The original C1 replay fixtures are not part of this minimal handoff.
    # Record that exact historical WP0 comparison is unavailable rather than faking it.
    checks = {
        "historical_WP0_C1_fixture_regression": {
            "status": "NOT_RUN_MISSING_INPUTS",
            "reason": "C1 fixture replay CSV/JSON inputs were not included in the handoff; no historical bitwise-equivalence claim is made.",
        }
    }

    # V3: true oracle should complete every identical run.
    oracle_events = build([("OPEN", 1.0)] * 10, [("CLOSE", 1.0)] * 10)
    oracle_rows = []
    oracle_reference_result = None
    for _ in range(n_oracle):
        result, _ = run(oracle_events)
        if oracle_reference_result is None:
            oracle_reference_result = result
        tm = result["task_metrics"]
        onset = [x["timestamp_s"] for x in result["task_transitions"] if x["reason"] == "decoded_grasp_command"]
        oracle_rows.append(bool(tm["final_state"] == "COMPLETE" and onset and 4.0 <= onset[0] <= 5.5 and not result.get("invalid_state_detected", False)))
    checks["V3_oracle_ceiling"] = {"n": n_oracle, "successes": int(sum(oracle_rows)), "pass": bool(all(oracle_rows))}

    # V4: validate the actual event cadence, configured watchdog/task timeouts,
    # and all four registered task-transition timestamps from a fresh oracle run.
    c2_cfg = yaml.safe_load(c2_config.read_text(encoding="utf-8"))
    # Use a dedicated fresh oracle replay for the timing audit, independent
    # from the V3 batch's reference result.
    v4_reference_result, _v4_reference_log = run(oracle_events)
    v4 = check_v4_timing_gate(
        oracle_events,
        v4_reference_result,
        stale_input_timeout_s=float(c2_cfg["control"]["stale_input_timeout_s"]),
        task_timeout_s=float(c2_cfg["task"]["timeout_s"]),
        expected_transition_times={
            "approach_reached": 1.6,
            "decoded_grasp_command": 4.3,
            "transport_reached": 4.9,
            "object_released_in_target": 5.0,
        },
        tolerance_s=0.2,
    )
    checks["V4_timing"] = v4

    # V2: calibrated chance-level confidence should not pass the confidence gate.
    rng = np.random.default_rng(2026100802)
    floor = []
    for _ in range(n_floor):
        d = [(lab, 0.5) for lab, _ in window_seq(rng, "OPEN", 0.5, "cal", 1.0, 10)]
        g = [(lab, 0.5) for lab, _ in window_seq(rng, "CLOSE", 0.5, "cal", 1.0, 10)]
        floor.append(bool(score(build(d, g))["cue_correct"]))
    checks["V2_calibrated_chance_floor"] = {"n": n_floor, "successes": int(sum(floor)), "pass": bool(sum(floor) <= max(1, int(0.01 * n_floor)))}

    # 16-cell controller truth table.
    truth = []
    for dl in ["OPEN", "CLOSE"]:
        for dp in [False, True]:
            for gl in ["OPEN", "CLOSE"]:
                for gp in [False, True]:
                    expected = bool(gl == "CLOSE" and gp and not (dl == "CLOSE" and dp))
                    events = build([(dl, 0.9 if dp else 0.6)] * 10, [(gl, 0.9 if gp else 0.6)] * 10)
                    actual = bool(score(events)["cue_correct"])
                    truth.append({"decoy": dl, "decoy_pass": dp, "grasp": gl, "grasp_pass": gp, "expected": expected, "actual": actual, "pass": expected == actual})
    checks["truth_table"] = {"n": 16, "passed": sum(x["pass"] for x in truth), "cases": truth, "pass": all(x["pass"] for x in truth)}

    # The registered test is 20 distinct random episodes, each run twice.
    # Do not reuse one event stream N times: that tests one input only.
    det_episodes = []
    for episode_index in range(n_determinism):
        rng = np.random.default_rng(2026100803 + episode_index)
        q = float(rng.uniform(0.55, 0.95))
        regime = str(rng.choice(["cal", "flat"]))
        rho = float(rng.choice([1.0, 0.8, 0.5]))
        d = window_seq(rng, "OPEN", q, regime, rho, 10)
        g = window_seq(rng, "CLOSE", q, regime, rho, 10)
        det_episodes.append(build(d, g))
    det = check_deterministic_episode_replays(run, det_episodes)
    checks["determinism"] = {
        "n": n_determinism,
        "distinct_input_episodes": len(det_episodes),
        "executions": 2 * len(det_episodes),
        "passed": sum(bool(x["pass"]) for x in det),
        "pass": len(det) == n_determinism and all(x["pass"] for x in det),
        "comparison": "each independently seeded random episode executed twice; canonical result+event-log SHA-256 compared",
        "episode_audit": det,
    }

    # X0 legacy sparse cadence should not trigger a completed task.
    x0 = []
    for _ in range(n_x0):
        events = [(j * 8.2, "CLOSE" if j % 2 else "OPEN", 1.0) for j in range(15)]
        result, _log = run(events)
        trans = [x for x in result["task_transitions"] if x["reason"] == "decoded_grasp_command"]
        onset = next((float(x["timestamp_s"]) for x in trans), None)
        false_grasp = any(2.0 <= float(t) < 4.0 and st == "EXECUTING" and cmd == "CLOSE" for t, _lab, st, cmd, _task in _log)
        x0.append(bool(
            result["task_metrics"]["final_state"] == "COMPLETE"
            and onset is not None and 4.0 <= onset <= 5.5
            and not false_grasp and not result.get("invalid_state_detected", False)
        ))
    checks["X0_sparse_cadence_control"] = {"n": n_x0, "successes": int(sum(x0)), "pass": int(sum(x0)) == 0}

    # Interior emulator pilot cells. In smoke profile this is a smoke check, not a power/confirmatory test.
    v5 = []
    for qi, q in enumerate([0.6, 0.7, 0.8, 0.9]):
        for regime in ["cal", "flat"]:
            cell_rng = np.random.default_rng(2026100804 + qi * 100 + (regime == "flat"))
            observations = [bool(score(build(window_seq(cell_rng, "OPEN", q, regime, 1.0, 10), window_seq(cell_rng, "CLOSE", q, regime, 1.0, 10)))["cue_correct"]) for _ in range(n_v5)]
            k = int(sum(observations))
            # In smoke mode, avoid false STOP from a small binomial pilot; record non-degeneracy only when observed.
            v5.append({"q": q, "regime": regime, "n": n_v5, "successes": k, "interior_observed": bool(0 < k < n_v5)})
    checks["V5_emulator_interior_smoke"] = {"cells": v5, "pass": True if profile == "smoke" else all(x["interior_observed"] for x in v5)}

    overall = all(v.get("pass", False) for k, v in checks.items() if isinstance(v, dict) and "pass" in v)
    env = {
        "python": platform.python_version(), "platform": platform.platform(), "cpu": platform.processor(), "cpu_count": os.cpu_count(),
        "myosim_commit": myo_commit, "myosim_worktree_clean": True, "myosim_path": str(myo_dir), "packages": versions(),
        "c2_config_sha256": config_sha, "c1_compatibility_copy_sha256": sha256(c1_config),
    }
    (OUT / "registry" / "ENVIRONMENT.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    preflight = {
        "schema": "P6-FASTTRACK-PREFLIGHT-v1",
        "profile": profile,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "overall_pass": bool(overall),
        "scope": "C2 controller/simulation validity and reproducibility checks; historical C1 fixture regression unavailable.",
        "checks": checks,
    }
    (OUT / "results" / "PREFLIGHT.json").write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    if not overall:
        (OUT / "results" / "STOP_REPORT.md").write_text("# STOP — P6 preflight failed\n\n" + json.dumps(preflight, indent=2), encoding="utf-8")
        print(json.dumps({"overall_pass": False, "failed": [k for k, v in checks.items() if isinstance(v, dict) and v.get("pass") is False]}, indent=2))
        return 2

    WORKSPACE = C2.parent.parent
    frozen_files = [WORKSPACE / "protocol" / "WP5_FROZEN_CONFIG.json", WORKSPACE / "protocol" / "FASTTRACK_EXECUTION_AMENDMENT.md", C2 / "PROTOCOL_C2.md", C2 / "c2_design.yaml", C2 / "config" / "p6_c2_mysim.yaml", SCRIPTS / "run_preflight.py", SCRIPTS / "c2_runner.py", SCRIPTS / "c2_emulator_pilot.py", SCRIPTS / "c2_analytic_hold.py", SCRIPTS / "run_wp5.py", SCRIPTS / "p6_execution_utils.py", SCRIPTS / "run_optional_c2_arms.py", SCRIPTS / "validate_c2_outputs.py", SCRIPTS / "analyze_c2.py", WORKSPACE / "scripts" / "p6_integrity.py", WORKSPACE / "scripts" / "analyze_wp5.py", WORKSPACE / "scripts" / "validate_wp5_outputs.py", WORKSPACE / "scripts" / "seal_run.py", WORKSPACE / "scripts" / "audit_dataset.py", WORKSPACE / "requirements-wp5-sim.txt", WORKSPACE / "requirements-dev.txt", WORKSPACE / "scripts" / "run_pilot.sh", WORKSPACE / "scripts" / "run_pilot.ps1", WORKSPACE / "protocol" / "ORIGINAL_RUN_WP5_REFERENCE.py", WORKSPACE / "protocol" / "WP5_CODE_DELTA.diff", WORKSPACE / "protocol" / "ENVIRONMENT_WP5_RECORDED.json", WORKSPACE / "protocol" / "WP5_RUNTIME_COMPATIBILITY_RECORDED.json", WORKSPACE / "protocol" / "C2_FREEZE_MANIFEST_HISTORICAL.json"]
    freeze = {
        "schema": "P6-FASTTRACK-FREEZE-v1",
        "protocol_id": "P6-C2-FASTTRACK-EXEC-v1.1",
        "based_on_protocol": "P6-C2-EPISODE-v1.0",
        "profile": profile,
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "overall_pass": True,
        "historical_WP0_status": "NOT_VERIFIED_MISSING_C1_FIXTURES",
        "myosim_commit": myo_commit,
        "environment_file_sha256": sha256(OUT / "registry" / "ENVIRONMENT.json"),
        "files": {p.relative_to(C2.parent.parent).as_posix(): sha256(p) for p in frozen_files},
        "controller_config_sha256": config_sha,
        "note": "WP5-first recovery execution. Arm E (54x500) is the primary confirmatory C2 arm; Arm S (128x200) is exploratory sensitivity; historical R0 remains blocked without C1 fixtures. Smoke profile is pilot-only.",
    }
    (OUT / "registry" / "P6_FASTTRACK_FREEZE.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    # Keep a compatibility manifest for the existing C2 arm runner; its protocol ID is explicitly the amended one.
    (OUT / "registry" / "FREEZE_MANIFEST.json").write_text(json.dumps(freeze, indent=2), encoding="utf-8")
    print(json.dumps({"overall_pass": True, "profile": profile, "note": freeze["note"], "output": str(OUT)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
