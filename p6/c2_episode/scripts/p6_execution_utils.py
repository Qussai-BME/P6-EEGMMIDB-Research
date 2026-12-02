"""Small execution helpers shared by P6 simulator runners and preflight."""
from __future__ import annotations
import json


def _call(run_fn, events, cfg=None):
    return run_fn(events) if cfg is None else run_fn(events, cfg=cfg)


def run_with_invalid_retry(run_fn, events, cfg=None):
    """Execute once; retry exactly once after invalid state.

    Returns (final_result, final_attempt_log, audit_log, retries, invalid_after_retry).
    Audit-log rows are (attempt_index, timestamp, label, controller_state,
    released_command, task_state). Primary metrics must use final_attempt_log only.
    """
    first_result, first_log = _call(run_fn, events, cfg)
    first_audit = [(1, *tuple(row)) for row in first_log]
    first_invalid = bool(first_result.get("invalid_state_detected", False))
    if not first_invalid:
        return first_result, list(first_log), first_audit, 0, False

    second_result, second_log = _call(run_fn, events, cfg)
    second_audit = [(2, *tuple(row)) for row in second_log]
    invalid = bool(second_result.get("invalid_state_detected", False))
    return second_result, list(second_log), first_audit + second_audit, 1, invalid


def canonical_run(run_fn, events) -> str:
    result, log = run_fn(events)
    result = dict(result)
    result.pop("provenance", None)
    return json.dumps({"result": result, "log": log}, sort_keys=True, separators=(",", ":"), default=str)


def check_deterministic_replays(run_fn, events, repeats: int) -> list[bool]:
    """Compare fresh simulator executions against one baseline execution."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    baseline = canonical_run(run_fn, events)
    return [canonical_run(run_fn, events) == baseline for _ in range(repeats)]


def check_deterministic_episode_replays(run_fn, episode_events: list) -> list[dict]:
    """Run each of N distinct episodes twice and compare canonical outputs.

    The registered preflight requires 20 independently sampled episodes, each
    replayed twice. This helper deliberately accepts a collection of distinct
    event sequences so a single repeated input cannot masquerade as that test.
    """
    if not episode_events:
        raise ValueError("episode_events must contain at least one distinct episode")
    records = []
    input_hashes = [
        __import__("hashlib").sha256(
            json.dumps(events, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest()
        for events in episode_events
    ]
    if len(set(input_hashes)) != len(input_hashes):
        raise ValueError("episode_events must contain distinct input sequences")
    for index, (events, input_hash) in enumerate(zip(episode_events, input_hashes), start=1):
        first = canonical_run(run_fn, events)
        second = canonical_run(run_fn, events)
        records.append({
            "episode_index": index,
            "input_sha256": input_hash,
            "first_output_sha256": __import__("hashlib").sha256(first.encode("utf-8")).hexdigest(),
            "second_output_sha256": __import__("hashlib").sha256(second.encode("utf-8")).hexdigest(),
            "pass": first == second,
        })
    return records


def expected_calibration_error(confidence, correct, *, n_bins: int = 10) -> float:
    """Compute the same fixed-bin ECE definition used by WP5 (0.5 to 1.0)."""
    import numpy as np

    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=bool)
    if conf.ndim != 1 or corr.ndim != 1 or len(conf) != len(corr) or len(conf) == 0:
        raise ValueError("confidence and correct must be non-empty aligned one-dimensional arrays")
    if not np.isfinite(conf).all() or np.any((conf < 0.5) | (conf > 1.0)):
        raise ValueError("confidence values must be finite and in [0.5, 1.0]")
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf >= lo) & (conf < (hi if hi < 1.0 else hi + 1e-9))
        if np.any(mask):
            ece += float(mask.mean()) * abs(float(corr[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def check_v4_timing_gate(
    events,
    result: dict,
    *,
    stale_input_timeout_s: float,
    task_timeout_s: float,
    expected_transition_times: dict[str, float] | None = None,
    tolerance_s: float = 0.2,
) -> dict:
    """Evaluate the registered V4 timing gate against a fresh oracle replay.

    Malformed/missing event or transition records are reported as failed checks
    instead of raising midway through preflight, so the run retains diagnostics.
    """
    import math

    expected_transition_times = expected_transition_times or {
        "approach_reached": 1.6,
        "decoded_grasp_command": 4.3,
        "transport_reached": 4.9,
        "object_released_in_target": 5.0,
    }
    event_errors = []
    time_values = []
    try:
        for index, row in enumerate(events):
            if not isinstance(row, (tuple, list)) or not row:
                raise ValueError(f"event row {index} is not a non-empty sequence")
            timestamp = float(row[0])
            if not math.isfinite(timestamp):
                raise ValueError(f"event row {index} has a non-finite timestamp")
            time_values.append(timestamp)
    except (TypeError, ValueError, IndexError) as exc:
        event_errors.append(str(exc))

    gaps = [b - a for a, b in zip(time_values, time_values[1:])]
    cadence_ok = bool(
        not event_errors
        and len(time_values) == 70
        and all(math.isclose(gap, 0.1, abs_tol=1e-9, rel_tol=0.0) for gap in gaps)
        and math.isclose(time_values[0], 0.0, abs_tol=1e-9, rel_tol=0.0)
        and math.isclose(time_values[-1] + 0.1, 7.0, abs_tol=1e-9, rel_tol=0.0)
        and 0.1 < float(stale_input_timeout_s)
    ) if time_values else False
    duration_s = (time_values[-1] - time_values[0] + 0.1) if len(time_values) >= 2 else 0.0
    try:
        duration_ok = bool(duration_s < float(task_timeout_s))
    except (TypeError, ValueError):
        duration_ok = False

    observed: dict[str, float] = {}
    duplicate_reasons: set[str] = set()
    transition_errors = []
    transitions = result.get("task_transitions", []) if isinstance(result, dict) else []
    if not isinstance(transitions, list):
        transition_errors.append("task_transitions is not a list")
        transitions = []
    for index, transition in enumerate(transitions):
        if not isinstance(transition, dict):
            transition_errors.append(f"transition {index} is not an object")
            continue
        reason = str(transition.get("reason", ""))
        if reason not in expected_transition_times:
            continue
        try:
            timestamp = float(transition.get("timestamp_s"))
            if not math.isfinite(timestamp):
                raise ValueError("non-finite timestamp")
        except (TypeError, ValueError):
            transition_errors.append(f"transition {reason} has a missing/invalid timestamp")
            continue
        if reason in observed:
            duplicate_reasons.add(reason)
        else:
            observed[reason] = timestamp

    milestone_checks = {}
    for reason, expected_s in expected_transition_times.items():
        actual_s = observed.get(reason)
        within_tolerance = bool(actual_s is not None and abs(actual_s - expected_s) <= tolerance_s)
        no_duplicate = reason not in duplicate_reasons
        milestone_checks[reason] = {
            "expected_s": float(expected_s),
            "observed_s": actual_s,
            "absolute_error_s": abs(actual_s - expected_s) if actual_s is not None else None,
            "tolerance_s": float(tolerance_s),
            "duplicate_marker": not no_duplicate,
            "pass": bool(within_tolerance and no_duplicate),
        }
    expected_order = list(expected_transition_times)
    observed_markers = [
        item for item in transitions
        if isinstance(item, dict) and str(item.get("reason", "")) in expected_transition_times
    ]
    observed_order = [str(item.get("reason", "")) for item in observed_markers]
    observed_times = []
    for item in observed_markers:
        try:
            observed_times.append(float(item.get("timestamp_s")))
        except (TypeError, ValueError):
            observed_times.append(float("nan"))
    chronological = all(math.isfinite(t) for t in observed_times) and all(
        b > a for a, b in zip(observed_times, observed_times[1:])
    )
    ordered_once = observed_order == expected_order and chronological
    oracle_complete = bool(
        isinstance(result, dict)
        and isinstance(result.get("task_metrics"), dict)
        and result["task_metrics"].get("final_state") == "COMPLETE"
    )
    checks = {
        "cadence_0.1s_below_stale_input_timeout": bool(cadence_ok),
        "episode_7.0s_below_task_timeout": bool(duration_ok),
        "oracle_task_complete": bool(oracle_complete),
        "transition_milestones_within_tolerance": all(x["pass"] for x in milestone_checks.values()),
        "transition_milestones_in_registered_order": bool(ordered_once),
    }
    return {
        "n_windows": len(time_values),
        "event_errors": event_errors,
        "transition_errors": transition_errors,
        "duplicate_transition_reasons": sorted(duplicate_reasons),
        "observed_transition_order": observed_order,
        "observed_transition_timestamps_s": observed_times,
        "expected_transition_order": expected_order,
        "observed_duration_s": float(duration_s),
        "cadence_s": 0.1 if cadence_ok else (float(max(gaps)) if gaps else None),
        "stale_input_timeout_s": float(stale_input_timeout_s),
        "task_timeout_s": float(task_timeout_s),
        "milestones": milestone_checks,
        "checks": checks,
        "pass": all(checks.values()),
        "source": "fresh MyoSim oracle replay task_transitions",
    }


def parse_bool_series(series, name: str):
    """Strictly parse CSV booleans; raise instead of truth-casting strings."""
    import pandas as pd

    mapping = {
        True: True, False: False, 1: True, 0: False,
        "true": True, "false": False, "1": True, "0": False,
        "yes": True, "no": False, "y": True, "n": False,
    }

    def parse(value):
        if pd.isna(value):
            raise ValueError(f"Missing boolean value in {name}")
        key = value.strip().lower() if isinstance(value, str) else value
        if key not in mapping:
            raise ValueError(f"Unrecognized boolean value in {name}: {value!r}")
        return bool(mapping[key])

    return series.map(parse).astype(bool)


def validate_emulator_grid(frame, status: dict):
    """Validate the complete, preregistered 54 x 500 primary Arm E grid."""
    import itertools
    import numpy as np
    import pandas as pd

    if (status.get("status") != "COMPLETED" or status.get("cells") != 54
            or status.get("episodes") != 27000 or status.get("episodes_per_cell") != 500
            or status.get("unique_episode_ids") is not True):
        raise ValueError("WP2_STATUS does not certify the exact registered 54 x 500 Arm E grid")
    required = {
        "episode_id", "arm", "q", "regime", "rho", "cell_index", "seed",
        "task_completion", "false_grasp", "miss", "cue_correct_success",
        "invalid_state_detected", "grasp_onset", "decoy_label", "decoy_confidence",
        "grasp_label", "grasp_confidence", "decoy_pass", "grasp_pass", "csv_sha256",
        "simulator_result_sha256", "invalid_state_reruns",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Arm E table missing columns: {sorted(missing)}")
    df = frame.copy()
    qs = [.50, .55, .60, .65, .70, .75, .80, .90, 1.00]
    regimes = ["cal", "flat"]
    rhos = [1.0, .8, .5]
    cells = list(itertools.product(qs, regimes, rhos))
    expected_ids = {f"E_c{c:02d}_{i:04d}" for c in range(54) for i in range(500)}
    ids = df.episode_id.astype(str)
    if len(df) != 27000 or ids.duplicated().any() or set(ids) != expected_ids:
        raise ValueError("Arm E rows/IDs do not exactly match the registered 27,000-episode worklist")
    if not (df.arm.astype(str) == "E").all():
        raise ValueError("Arm E contains incorrect arm labels")
    for col in ["q", "rho", "cell_index", "seed", "invalid_state_reruns"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[["q", "rho", "cell_index", "seed"]].isna().any().any():
        raise ValueError("Arm E contains non-numeric q/rho/cell_index/seed values")
    if not np.equal(df.cell_index.to_numpy(), np.floor(df.cell_index.to_numpy())).all():
        raise ValueError("Arm E cell_index must contain integers")
    if not np.equal(df.seed.to_numpy(), np.floor(df.seed.to_numpy())).all():
        raise ValueError("Arm E seeds must be integers")
    if not np.equal(df.invalid_state_reruns.to_numpy(), np.floor(df.invalid_state_reruns.to_numpy())).all() or not df.invalid_state_reruns.isin([0, 1]).all():
        raise ValueError("Arm E invalid_state_reruns must be 0 or 1")
    df["cell_index"] = df.cell_index.astype(int)
    df["invalid_state_reruns"] = df.invalid_state_reruns.astype(int)
    for col in ["task_completion", "false_grasp", "miss", "cue_correct_success", "invalid_state_detected", "decoy_pass", "grasp_pass"]:
        df[col] = parse_bool_series(df[col], col)
    for col in ["decoy_confidence", "grasp_confidence"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any() or not np.isfinite(df[col].to_numpy(dtype=float)).all() or ((df[col] < 0.5) | (df[col] > 1.0)).any():
            raise ValueError(f"Arm E {col} must be finite and lie in [0.5, 1.0]")
    if not set(df.decoy_label.astype(str)).issubset({"OPEN", "CLOSE"}) or not set(df.grasp_label.astype(str)).issubset({"OPEN", "CLOSE"}):
        raise ValueError("Arm E labels must be OPEN or CLOSE")
    if not np.array_equal(df.decoy_pass.to_numpy(dtype=bool), (df.decoy_confidence.to_numpy(dtype=float) >= 0.75)):
        raise ValueError("Arm E decoy_pass does not match the recorded first-window confidence")
    if not np.array_equal(df.grasp_pass.to_numpy(dtype=bool), (df.grasp_confidence.to_numpy(dtype=float) >= 0.75)):
        raise ValueError("Arm E grasp_pass does not match the recorded first-window confidence")
    for hash_col in ["csv_sha256", "simulator_result_sha256"]:
        if not df[hash_col].astype(str).map(lambda value: len(value) == 64 and all(ch in "0123456789abcdef" for ch in value.lower())).all():
            raise ValueError(f"Arm E {hash_col} values must be 64-character SHA-256 hex digests")
    if set(df.cell_index) != set(range(54)):
        raise ValueError("Arm E cell_index must cover exactly 0..53")
    for cell, (q, regime, rho) in enumerate(cells):
        group = df[df.cell_index == cell]
        expected_ids_cell = {f"E_c{cell:02d}_{i:04d}" for i in range(500)}
        actual_ids_cell = set(group.episode_id.astype(str))
        expected_seed_by_id = {f"E_c{cell:02d}_{i:04d}": 20261008 + 1000 * cell + i for i in range(500)}
        if (len(group) != 500 or group.episode_id.astype(str).duplicated().any()
                or actual_ids_cell != expected_ids_cell
                or not np.allclose(group.q.to_numpy(), q, atol=1e-12, rtol=0)
                or set(group.regime.astype(str)) != {regime}
                or not np.allclose(group.rho.to_numpy(), rho, atol=1e-12, rtol=0)
                or any(int(row.seed) != expected_seed_by_id[str(row.episode_id)] for row in group.itertuples(index=False))):
            raise ValueError(f"Arm E cell {cell} differs from its registered parameters/seeds/size")
    onset = pd.to_numeric(df.grasp_onset, errors="coerce")
    expected_miss = onset.isna()
    expected_success = df.task_completion & onset.between(4.0, 5.5, inclusive="both") & ~df.false_grasp & ~df.invalid_state_detected
    if not np.array_equal(df.miss.to_numpy(dtype=bool), expected_miss.to_numpy(dtype=bool)):
        raise ValueError("Arm E miss flags do not match absence of a decoded grasp transition")
    if not np.array_equal(df.cue_correct_success.to_numpy(dtype=bool), expected_success.to_numpy(dtype=bool)):
        raise ValueError("Arm E cue_correct_success does not reproduce the registered endpoint")
    return df


def validate_sensitivity_grid(frame, status: dict):
    """Validate Arm S as either a resumable partial subset or the full 128 x 200 grid."""
    import itertools
    import numpy as np
    import pandas as pd

    required_status = {"expected_cells": 128, "expected_episodes": 25600}
    if any(status.get(k) != v for k, v in required_status.items()):
        raise ValueError("WP7_STATUS does not describe the registered 128 x 200 Arm S grid")
    if status.get("status") not in {"COMPLETED", "PARTIAL_RESUMABLE"}:
        raise ValueError(f"Unsupported WP7_STATUS: {status.get('status')!r}")
    if len(frame) == 0:
        if status.get("status") != "PARTIAL_RESUMABLE" or int(status.get("episodes", -1)) != 0 or int(status.get("complete_cells", -1)) != 0:
            raise ValueError("An empty Arm S table can only be recorded as a zero-episode PARTIAL_RESUMABLE run")
        return frame.copy(), {"status": status.get("status"), "episodes": 0, "expected_episodes": 25600,
                              "complete_cells": 0, "expected_cells": 128,
                              "full_grid_valid": False, "interpretation_allowed": False}
    required = {
        "episode_id", "arm", "q", "regime", "threshold", "confirmation_windows",
        "cell_index", "seed", "task_completion", "false_grasp", "miss",
        "cue_correct_success", "invalid_state_detected", "grasp_onset",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Arm S table missing columns: {sorted(missing)}")
    df = frame.copy()
    cells = list(itertools.product([.6, .7, .8, .9], ["cal", "flat"], [.60, .70, .75, .85], [1, 2, 3, 5]))
    expected_ids = {f"S_c{c:03d}_{i:04d}" for c in range(128) for i in range(200)}
    ids = df.episode_id.astype(str)
    if ids.duplicated().any() or not set(ids).issubset(expected_ids):
        raise ValueError("Arm S contains duplicate or unregistered episode IDs")
    if len(df) != int(status.get("episodes", -1)):
        raise ValueError("WP7_STATUS episode count does not match sensitivity_episodes.csv")
    if not (df.arm.astype(str) == "S").all():
        raise ValueError("Arm S contains incorrect arm labels")
    for col in ["q", "threshold", "cell_index", "seed"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["confirmation_windows"] = pd.to_numeric(df.confirmation_windows, errors="coerce")
    if df[["q", "threshold", "cell_index", "seed", "confirmation_windows"]].isna().any().any():
        raise ValueError("Arm S contains non-numeric registered fields")
    if not np.equal(df.cell_index.to_numpy(), np.floor(df.cell_index.to_numpy())).all():
        raise ValueError("Arm S cell_index must contain integers")
    if not np.equal(df.confirmation_windows.to_numpy(), np.floor(df.confirmation_windows.to_numpy())).all():
        raise ValueError("Arm S confirmation_windows must contain integers")
    if not np.equal(df.seed.to_numpy(), np.floor(df.seed.to_numpy())).all():
        raise ValueError("Arm S seeds must be integers")
    df["cell_index"] = df.cell_index.astype(int)
    df["confirmation_windows"] = df.confirmation_windows.astype(int)
    for col in ["task_completion", "false_grasp", "miss", "cue_correct_success", "invalid_state_detected"]:
        df[col] = parse_bool_series(df[col], col)
    full_cell_counts = 0
    for cell, (q, regime, threshold, nconf) in enumerate(cells):
        group = df[df.cell_index == cell]
        if len(group) > 200:
            raise ValueError(f"Arm S cell {cell} exceeds 200 registered episodes")
        if len(group):
            ids_expected = {f"S_c{cell:03d}_{i:04d}" for i in range(200)}
            actual_ids = set(group.episode_id.astype(str))
            expected_seed_by_id = {f"S_c{cell:03d}_{i:04d}": 20261008 + 200000 + 1000 * cell + i for i in range(200)}
            if (not all(str(eid).startswith(f"S_c{cell:03d}_") for eid in actual_ids)
                    or not np.allclose(group.q.to_numpy(), q, atol=1e-12, rtol=0)
                    or set(group.regime.astype(str)) != {regime}
                    or not np.allclose(group.threshold.to_numpy(), threshold, atol=1e-12, rtol=0)
                    or set(group.confirmation_windows) != {nconf}
                    or any(int(row.seed) != expected_seed_by_id[str(row.episode_id)] for row in group.itertuples(index=False))):
                raise ValueError(f"Arm S cell {cell} differs from its registered parameters/seeds")
            if len(group) == 200:
                if actual_ids != ids_expected:
                    raise ValueError(f"Arm S complete cell {cell} does not contain its exact 200 IDs")
                full_cell_counts += 1
    onset = pd.to_numeric(df.grasp_onset, errors="coerce")
    expected_miss = onset.isna()
    expected_success = df.task_completion & onset.between(4.0, 5.5, inclusive="both") & ~df.false_grasp & ~df.invalid_state_detected
    if not np.array_equal(df.miss.to_numpy(dtype=bool), expected_miss.to_numpy(dtype=bool)):
        raise ValueError("Arm S miss flags do not match absence of a decoded grasp transition")
    if not np.array_equal(df.cue_correct_success.to_numpy(dtype=bool), expected_success.to_numpy(dtype=bool)):
        raise ValueError("Arm S cue_correct_success does not reproduce the registered endpoint")
    is_full = (len(df) == 25600 and set(ids) == expected_ids and full_cell_counts == 128)
    if status.get("status") == "COMPLETED" and not is_full:
        raise ValueError("WP7_STATUS says COMPLETED but the exact 25,600-episode grid is incomplete")
    if status.get("status") == "PARTIAL_RESUMABLE" and is_full:
        raise ValueError("WP7_STATUS says PARTIAL_RESUMABLE although the full registered grid is present")
    if int(status.get("complete_cells", -1)) != full_cell_counts:
        raise ValueError("WP7_STATUS complete_cells does not match the number of 200/200 cells")
    return df, {"status": status.get("status"), "episodes": int(len(df)), "expected_episodes": 25600,
                "complete_cells": int(full_cell_counts), "expected_cells": 128,
                "full_grid_valid": bool(is_full), "interpretation_allowed": bool(is_full)}
