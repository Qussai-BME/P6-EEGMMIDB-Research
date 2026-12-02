#!/usr/bin/env python3
"""Strict structural, cohort, provenance and inference validation for P6 WP5."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
try:
    from p6_integrity import expected_r1_episodes, validate_r1_tables
except ModuleNotFoundError:  # supports package, CLI and importlib-based validation
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from p6_integrity import expected_r1_episodes, validate_r1_tables


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition: bool, message: str, issues: list[str]) -> None:
    if not condition:
        issues.append(message)



def _bool_value(value, name: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in {"true", "false", "1", "0"}:
        return value.strip().lower() in {"true", "1"}
    raise ValueError(f"Invalid boolean for {name}: {value!r}")


def validate_r1_replay_content(path: Path, row) -> list[str]:
    """Check that the 70-row sample-and-hold CSV encodes its episode summary."""
    issues: list[str] = []
    expected_header = ["timestamp_s", "label", "confidence", "source_subject", "modality", "model_version", "window_id"]
    try:
        with path.open("r", newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != expected_header:
                return [f"{row.episode_id}: replay CSV header mismatch"]
            actual = list(reader)
    except Exception as exc:
        return [f"{row.episode_id}: replay CSV unreadable: {type(exc).__name__}: {exc}"]
    if len(actual) != 70:
        return [f"{row.episode_id}: replay CSV has {len(actual)} rows, expected 70"]
    try:
        decoy_label = str(row.decoy_label)
        grasp_label = str(row.grasp_label)
        decoy_conf = float(row.decoy_confidence)
        grasp_conf = float(row.grasp_confidence)
        if decoy_label not in {"OPEN", "CLOSE"} or grasp_label not in {"OPEN", "CLOSE"}:
            raise ValueError("labels must be OPEN/CLOSE")
        if not (0.5 <= decoy_conf <= 1.0 and 0.5 <= grasp_conf <= 1.0):
            raise ValueError("confidence must be within [0.5, 1.0]")
    except Exception as exc:
        return [f"{row.episode_id}: invalid episode prediction metadata: {exc}"]
    for index, found in enumerate(actual):
        if index < 20 or 30 <= index < 40 or index >= 50:
            label, confidence = "REST", 0.99
        elif 20 <= index < 30:
            label, confidence = decoy_label, decoy_conf
        else:
            label, confidence = grasp_label, grasp_conf
        expected = {
            "timestamp_s": f"{index * 0.1:.3f}",
            "label": label,
            "confidence": f"{confidence:.3f}",
            "source_subject": "probe",
            "modality": "eeg-replay",
            "model_version": "probe",
            "window_id": f"{index:04d}",
        }
        for key, value in expected.items():
            if found.get(key) != value:
                issues.append(f"{row.episode_id}: replay row {index} {key} differs from its registered prediction/70-window schedule")
                return issues
    return issues


def validate_r1_simulator_evidence(root: Path, row, false_grasp_from_log: bool) -> list[str]:
    """Reproduce R1 endpoint fields from the complete final MyoSim result JSON."""
    issues: list[str] = []
    eid = str(row.episode_id)
    result_path = root / "results/simulator_results/R1" / f"{eid}.json"
    if not result_path.is_file():
        return [f"{eid}: missing complete final simulator result JSON"]
    if not hasattr(row, "simulator_result_sha256") or sha256(result_path) != str(row.simulator_result_sha256):
        issues.append(f"{eid}: simulator result SHA-256 differs from aggregate row")
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return issues + [f"{eid}: simulator result JSON unreadable: {type(exc).__name__}: {exc}"]
    metrics = result.get("task_metrics")
    transitions = result.get("task_transitions")
    if not isinstance(metrics, dict) or not isinstance(transitions, list):
        return issues + [f"{eid}: simulator result lacks task_metrics/task_transitions"]
    onset_values = []
    for transition in transitions:
        if isinstance(transition, dict) and transition.get("reason") == "decoded_grasp_command":
            try:
                value = float(transition.get("timestamp_s"))
                if not math.isfinite(value):
                    raise ValueError("non-finite timestamp")
                onset_values.append(value)
            except (TypeError, ValueError):
                issues.append(f"{eid}: invalid decoded grasp transition timestamp")
    if len(onset_values) > 1:
        issues.append(f"{eid}: multiple decoded grasp transitions")
    onset = onset_values[0] if onset_values else None
    complete = metrics.get("final_state") == "COMPLETE"
    invalid = bool(result.get("invalid_state_detected", False))
    reruns = int(row.invalid_state_reruns)
    expected_success = bool(complete and onset is not None and 4.0 <= onset <= 5.5
                            and not false_grasp_from_log and not invalid)
    comparisons = {
        "task_completion": complete,
        "false_grasp": bool(false_grasp_from_log),
        "miss": onset is None,
        "cue_correct_success": expected_success,
        "invalid_state_detected": invalid,
    }
    for key, expected in comparisons.items():
        try:
            if _bool_value(getattr(row, key), key) != expected:
                issues.append(f"{eid}: {key} does not reproduce from final simulator evidence")
        except Exception as exc:
            issues.append(f"{eid}: cannot validate {key}: {exc}")
    if reruns not in (0, 1):
        issues.append(f"{eid}: invalid_state_reruns must be 0 or 1")
    if invalid and reruns != 1:
        issues.append(f"{eid}: final invalid state must follow exactly one retry")
    if onset is None:
        if not pd.isna(row.grasp_onset):
            issues.append(f"{eid}: grasp_onset must be empty when no decoded grasp transition exists")
    elif pd.isna(row.grasp_onset) or not math.isclose(float(row.grasp_onset), onset, rel_tol=0.0, abs_tol=1e-8):
        issues.append(f"{eid}: grasp_onset does not match final simulator result")
    return issues


def validate_seeded_group_folds(epoch: pd.DataFrame, folds: pd.DataFrame, frozen_config: dict) -> list[str]:
    """Recompute the registered seeded GroupKFold assignment from epoch order.

    Metadata-only checks are insufficient: this function independently
    reconstructs each held-out fold using the recorded epoch order, labels,
    subject groups, and the seed in the copied frozen protocol.
    """
    from sklearn.model_selection import GroupKFold

    issues: list[str] = []
    required_epoch = {"subject", "label_id"}
    required_folds = {"subject", "outer_fold", "splitter", "master_seed"}
    if not required_epoch.issubset(epoch.columns):
        return [f"epoch_manifest missing columns needed to reproduce GroupKFold: {sorted(required_epoch-set(epoch.columns))}"]
    if not required_folds.issubset(folds.columns):
        return [f"fold_assignments.csv missing reproducibility fields: {sorted(required_folds-set(folds.columns))}"]
    try:
        randomness = frozen_config["randomness"]
        seed = int(randomness["master_seed"])
        expected_splitter = str(randomness["outer_group_splitter"])
        split_seed = int(randomness.get("outer_group_split_seed", seed))
        if split_seed != seed:
            raise ValueError("outer_group_split_seed differs from master_seed")
        canonical_splitter = f"GroupKFold(n_splits=5, shuffle=True, random_state={seed})"
        if expected_splitter != canonical_splitter:
            raise ValueError(f"frozen outer_group_splitter is {expected_splitter!r}, expected {canonical_splitter!r}")
        if "global_index" in epoch.columns:
            order = pd.to_numeric(epoch["global_index"], errors="coerce").to_numpy()
            if not np.isfinite(order).all() or not np.array_equal(order, np.arange(len(epoch))):
                raise ValueError("epoch_manifest global_index must be contiguous 0..N-1 in recorded row order")
        subjects = epoch.subject.astype(str).to_numpy()
        labels = pd.to_numeric(epoch.label_id, errors="coerce").to_numpy()
        if not np.isfinite(labels).all():
            raise ValueError("epoch_manifest label_id contains non-numeric values")
        unique_subjects = set(subjects)
        if len(unique_subjects) < 5:
            raise ValueError("fewer than five eligible subject groups are available")
        splitter = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
        expected: dict[str, int] = {}
        for fold_index, (_train_idx, test_idx) in enumerate(splitter.split(np.arange(len(epoch)), labels, subjects)):
            for subject in np.unique(subjects[test_idx]):
                if str(subject) in expected:
                    raise ValueError(f"subject {subject} is assigned to multiple held-out folds")
                expected[str(subject)] = int(fold_index)
        if set(expected) != unique_subjects:
            raise ValueError("recomputed folds do not cover every epoch_manifest subject exactly once")
        recorded = folds.copy()
        recorded["subject"] = recorded.subject.astype(str)
        recorded["outer_fold"] = pd.to_numeric(recorded.outer_fold, errors="coerce")
        recorded["master_seed"] = pd.to_numeric(recorded.master_seed, errors="coerce")
        if recorded.subject.duplicated().any():
            raise ValueError("fold_assignments.csv contains duplicate subjects")
        if set(recorded.subject) != set(expected):
            raise ValueError("fold_assignments subject IDs differ from epoch_manifest")
        outer_values = recorded.outer_fold.to_numpy(dtype=float)
        seed_values = recorded.master_seed.to_numpy(dtype=float)
        if not np.isfinite(outer_values).all() or not np.isfinite(seed_values).all():
            raise ValueError("fold_assignments contains missing/non-numeric fold or seed values")
        if not np.equal(outer_values, np.floor(outer_values)).all() or not np.equal(seed_values, np.floor(seed_values)).all():
            raise ValueError("fold_assignments fold and seed values must be integers")
        if not (recorded.master_seed.astype(int) == seed).all():
            raise ValueError("fold_assignments master_seed differs from frozen protocol")
        if not (recorded.splitter.astype(str) == canonical_splitter).all():
            raise ValueError("fold_assignments splitter metadata differs from frozen protocol")
        observed = dict(zip(recorded.subject, recorded.outer_fold.astype(int)))
        mismatches = [sid for sid in sorted(expected) if observed.get(sid) != expected[sid]]
        if mismatches:
            issues.append(f"fold assignments do not reproduce GroupKFold(seed={seed}); mismatched subjects: {mismatches[:8]}")
    except Exception as exc:
        issues.append(f"could not reproduce registered seeded GroupKFold assignment: {type(exc).__name__}: {exc}")
    return issues


def verify_dataset(root: Path, run: dict, issues: list[str]) -> dict:
    result = {"manifest_hash_verified": False, "manifest_structure_verified": False, "source_edf_hashes_verified": False, "subject_qc_reconciled": False, "subject_exclusions_reconciled": False}
    requested = list(map(str, run.get("subjects_requested", [])))
    valid = set(map(str, run.get("subjects_validated_ids", [])))
    exclusions = run.get("subjects_excluded", []) or []
    excluded_ids = [str(x.get("subject", "")) for x in exclusions]
    excluded = set(excluded_ids)
    require(len(requested) == len(set(requested)) and bool(requested), "Requested subject list is empty or contains duplicates", issues)
    require(valid.isdisjoint(excluded) and valid.union(excluded) == set(requested) and len(valid) == int(run.get("subjects_validated", -1)), "run_manifest valid/excluded cohort does not reconcile to subjects_requested", issues)

    manifest_path = root / "registry/EEGMMIDB_MANIFEST.csv"
    if not manifest_path.is_file():
        issues.append("Missing registry/EEGMMIDB_MANIFEST.csv")
        return result
    result["manifest_hash_verified"] = sha256(manifest_path) == run.get("dataset_manifest_sha256")
    require(result["manifest_hash_verified"], "EEGMMIDB_MANIFEST.csv SHA-256 differs from run_manifest", issues)
    manifest = pd.read_csv(manifest_path)
    required = {"subject", "run", "path", "sha256", "bytes"}
    if not required.issubset(manifest.columns):
        issues.append(f"EEGMMIDB_MANIFEST.csv missing columns: {sorted(required-set(manifest.columns))}")
        return result
    manifest["subject"] = manifest.subject.astype(str)
    manifest["run"] = manifest.run.astype(str)
    expected_pairs = {(sid, run_name) for sid in requested for run_name in ("R04", "R08", "R12")}
    actual_pairs = list(zip(manifest.subject, manifest.run))
    structure_ok = (
        len(manifest) == 3 * len(requested)
        and len(actual_pairs) == len(set(actual_pairs))
        and set(actual_pairs) == expected_pairs
        and manifest.path.astype(str).is_unique
        and manifest.sha256.astype(str).map(lambda x: bool(re.fullmatch(r"[0-9a-fA-F]{64}", x))).all()
        and (pd.to_numeric(manifest.bytes, errors="coerce") > 0).all()
        and int(run.get("dataset_files_indexed", -1)) == len(manifest)
    )
    result["manifest_structure_verified"] = bool(structure_ok)
    require(structure_ok, "EEGMMIDB manifest does not exactly index R04/R08/R12 once for every requested subject", issues)

    qc_path = root / "registry/SUBJECT_QC.csv"
    if not qc_path.is_file():
        issues.append("Missing registry/SUBJECT_QC.csv")
    else:
        qc = pd.read_csv(qc_path).fillna("")
        if not {"subject", "status"}.issubset(qc.columns):
            issues.append("SUBJECT_QC.csv requires subject and status columns")
        else:
            qc["subject"] = qc.subject.astype(str)
            qc_map = dict(zip(qc.subject, qc.status.astype(str)))
            expected_qc = {sid: ("VALID" if sid in valid else "EXCLUDED_BY_PRE_REGISTERED_QC") for sid in requested}
            result["subject_qc_reconciled"] = bool(len(qc) == len(requested) and qc.subject.is_unique and qc_map == expected_qc)
            require(result["subject_qc_reconciled"], "SUBJECT_QC.csv does not match run_manifest valid/excluded sets", issues)

    exclusion_path = root / "registry/SUBJECT_EXCLUSIONS.csv"
    if not exclusion_path.is_file():
        issues.append("Missing registry/SUBJECT_EXCLUSIONS.csv")
    else:
        ex = pd.read_csv(exclusion_path).fillna("")
        if not {"subject", "reason", "qc_rule"}.issubset(ex.columns):
            issues.append("SUBJECT_EXCLUSIONS.csv requires subject, reason and qc_rule columns")
        else:
            ids = ex.subject.astype(str).tolist()
            result["subject_exclusions_reconciled"] = bool(
                set(ids) == excluded and len(ids) == len(excluded_ids) and len(ids) == len(set(ids))
                and ex.reason.astype(str).str.strip().ne("").all()
                and ex.qc_rule.astype(str).str.strip().ne("").all()
            )
            require(result["subject_exclusions_reconciled"], "SUBJECT_EXCLUSIONS.csv does not match pre-registered exclusions or lacks reason/qc_rule", issues)

    data_root_raw = run.get("data_root")
    if not data_root_raw:
        issues.append("run_manifest.data_root missing; source EDF hashes cannot be verified")
        return result
    data_root = Path(data_root_raw).expanduser().resolve()
    source_ok = True
    for row in manifest.itertuples(index=False):
        try:
            source_path = (data_root / str(row.path)).resolve()
            source_path.relative_to(data_root)
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            if source_path.stat().st_size != int(row.bytes) or sha256(source_path) != str(row.sha256):
                raise ValueError("size/SHA-256 mismatch")
        except Exception as exc:
            source_ok = False
            issues.append(f"Source EDF verification failed for {row.path}: {type(exc).__name__}: {exc}")
            break
    result["source_edf_hashes_verified"] = source_ok
    require(source_ok, "Not all source EDF files matched their manifest size and SHA-256", issues)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--allow-partial", action="store_true", help="Validate a resumable/partial run without requiring the complete R1 worklist or analysis output.")
    args = ap.parse_args()
    root = Path(args.run_dir).expanduser().resolve()
    issues: list[str] = []
    required_files = [
        "registry/run_manifest.json", "registry/P6_FASTTRACK_FREEZE.json", "registry/EEGMMIDB_MANIFEST.csv",
        "registry/SUBJECT_QC.csv", "registry/SUBJECT_EXCLUSIONS.csv", "registry/epoch_manifest.csv",
        "registry/fold_assignments.csv", "results/epoch_predictions.csv", "results/decoder_quality_R1.json",
    ]
    for rel in required_files:
        require((root / rel).is_file(), f"Missing required file: {rel}", issues)
    if issues:
        print(json.dumps({"passed": False, "issues": issues}, indent=2)); return 2

    run = json.loads((root / "registry/run_manifest.json").read_text(encoding="utf-8"))
    project_root = Path(__file__).resolve().parents[1]
    source_mismatches = [rel for rel, expected in run.get("code_sha256", {}).items() if not (project_root / rel).is_file() or sha256(project_root / rel) != expected]
    require(not source_mismatches, f"P6 source files differ from run_manifest.json: {source_mismatches[:12]}", issues)
    expected_script_hash = run.get("code_sha256", {}).get("scripts/validate_wp5_outputs.py")
    if expected_script_hash and expected_script_hash != sha256(Path(__file__)):
        raise SystemExit("validate_wp5_outputs.py differs from run_manifest; use frozen code or create a new RUN_ID.")

    freeze = json.loads((root / "registry/P6_FASTTRACK_FREEZE.json").read_text(encoding="utf-8"))
    require(bool(freeze.get("overall_pass")), "Preflight freeze is not marked successful", issues)
    require(run.get("freeze_manifest_sha256") == sha256(root / "registry/P6_FASTTRACK_FREEZE.json"), "Freeze hash differs from run manifest", issues)
    dataset_audit = verify_dataset(root, run, issues)

    epoch = pd.read_csv(root / "registry/epoch_manifest.csv")
    pred = pd.read_csv(root / "results/epoch_predictions.csv")
    folds = pd.read_csv(root / "registry/fold_assignments.csv")
    require({"epoch_uid", "subject", "run", "label", "cue_onset_s"}.issubset(epoch.columns), "epoch_manifest missing required provenance columns", issues)
    if "epoch_uid" in epoch:
        require(not epoch.epoch_uid.duplicated().any(), "Duplicate epoch_uid in epoch_manifest", issues)
    require({"epoch_uid", "decoder", "variant", "subject", "run", "p_T1", "p_T2", "confidence"}.issubset(pred.columns), "epoch_predictions missing required columns", issues)
    if {"epoch_uid", "decoder", "variant"}.issubset(pred.columns):
        require(set(pred.epoch_uid).issubset(set(epoch.epoch_uid)), "Predictions reference epochs missing from epoch_manifest", issues)
        require(not pred.duplicated(["epoch_uid", "decoder", "variant"]).any(), "Duplicate epoch/decoder/variant prediction", issues)
        require(set(pred.decoder.unique()).issubset({"D1", "D2", "D3", "D4", "D5"}), "Unexpected decoder ID in prediction table", issues)
        require(set(pred.variant.unique()).issubset({"raw", "plt"}), "Unexpected calibration variant", issues)
        for col in ["p_T1", "p_T2", "confidence"]:
            if col in pred:
                vals = pd.to_numeric(pred[col], errors="coerce").to_numpy()
                require(np.isfinite(vals).all() and ((vals >= 0) & (vals <= 1)).all(), f"Invalid probability values in {col}", issues)
        if {"p_T1", "p_T2"}.issubset(pred.columns):
            require(np.allclose(pred.p_T1.to_numpy() + pred.p_T2.to_numpy(), 1.0, atol=1e-6), "p_T1 + p_T2 does not equal 1", issues)
    required_fold_columns = {"subject", "outer_fold", "splitter", "master_seed"}
    require(required_fold_columns.issubset(folds.columns), f"fold_assignments.csv missing required columns: {sorted(required_fold_columns-set(folds.columns))}", issues)
    if required_fold_columns.issubset(folds.columns):
        require(folds.subject.is_unique, "A subject appears in more than one outer fold", issues)
        fold_values = pd.to_numeric(folds.outer_fold, errors="coerce").to_numpy(dtype=float)
        require(np.isfinite(fold_values).all() and np.equal(fold_values, np.floor(fold_values)).all() and set(fold_values.astype(int)).issubset(set(range(5))), "Unexpected/non-integer outer fold number", issues)
        require(set(folds.subject.astype(str)) == set(pred[pred.decoder != "D5"].subject.astype(str).unique()), "Fold assignment subject set differs from D1-D4 predictions", issues)
        frozen_path = root / "registry/WP5_FROZEN_CONFIG.json"
        if not frozen_path.is_file():
            issues.append("Missing registry/WP5_FROZEN_CONFIG.json; seeded outer-fold assignment cannot be independently reproduced")
        else:
            try:
                frozen_config = json.loads(frozen_path.read_text(encoding="utf-8"))
                issues.extend(validate_seeded_group_folds(epoch, folds, frozen_config))
            except Exception as exc:
                issues.append(f"Could not read frozen WP5 config for fold audit: {type(exc).__name__}: {exc}")

    mapping_path = root / "results/episode_mapping.csv"
    episodes_path = root / "results/real_episodes.csv"
    status_path = root / "results/WP5_STATUS.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {"status": "UNKNOWN"}
    complete = status.get("status") == "COMPLETED"
    if not mapping_path.is_file() or not episodes_path.is_file():
        if not args.allow_partial:
            issues.append("Missing episode_mapping.csv or real_episodes.csv; use --allow-partial only before R1 completion")
        mapping = pd.DataFrame(); episodes = pd.DataFrame()
    else:
        mapping = pd.read_csv(mapping_path)
        episodes = pd.read_csv(episodes_path)
        mapping = mapping[mapping.get("arm", pd.Series(dtype=str)).astype(str) == "R1"].copy()
        episodes = episodes[episodes.get("arm", pd.Series(dtype=str)).astype(str) == "R1"].copy()
        valid_ids = set(map(str, run.get("subjects_validated_ids", [])))
        try:
            expected = expected_r1_episodes(epoch, valid_ids)
            issues.extend(validate_r1_tables(episodes, mapping, expected, require_complete=complete and not args.allow_partial))
        except Exception as exc:
            issues.append(f"Could not validate deterministic R1 worklist: {type(exc).__name__}: {exc}")
        epoch_lookup = epoch.set_index("epoch_uid") if "epoch_uid" in epoch else pd.DataFrame()
        if len(mapping) and not epoch_lookup.empty:
            for row in mapping.itertuples(index=False):
                if row.decoy_epoch_uid in epoch_lookup.index and row.grasp_epoch_uid in epoch_lookup.index:
                    decoy_meta = epoch_lookup.loc[row.decoy_epoch_uid]
                    grasp_meta = epoch_lookup.loc[row.grasp_epoch_uid]
                    require(str(decoy_meta.subject) == str(row.subject) and str(grasp_meta.subject) == str(row.subject), f"Episode {row.episode_id} maps to a different subject", issues)
                    require(str(decoy_meta.run) == str(row.decoy_run) and str(grasp_meta.run) == str(row.grasp_run), f"Episode {row.episode_id} run metadata mismatch", issues)
                    require(str(decoy_meta.get("source_edf_sha256")) == str(row.source_edf_sha256_decoy) and str(grasp_meta.get("source_edf_sha256")) == str(row.source_edf_sha256_grasp), f"Episode {row.episode_id} EDF source hash mismatch", issues)
        missing_json, bad_replay, bad_json, bad_simulator = [], [], [], []
        mapping_by_id = mapping.set_index(mapping.episode_id.astype(str), drop=False) if len(mapping) else pd.DataFrame()
        # Full event-log audit keeps the failed first attempt separate from the
        # final attempt whose outcomes populate real_episodes.csv.
        log_path = root / "logs/R1_events.csv.gz"
        attempt_rows: dict[str, dict[int, list[dict]]] = {}
        if episodes.empty:
            pass
        elif not log_path.is_file():
            issues.append("Missing logs/R1_events.csv.gz for committed R1 episodes")
        else:
            try:
                with gzip.open(log_path, "rt", newline="", encoding="utf-8") as stream:
                    reader = csv.DictReader(stream)
                    for log_row in reader:
                        if log_row.get("attempt_index") == "attempt_index":
                            continue
                        eid = str(log_row.get("episode_id", ""))
                        try:
                            attempt = int(log_row.get("attempt_index", ""))
                            timestamp = float(log_row.get("timestamp_s", ""))
                        except Exception:
                            issues.append(f"{eid}: malformed R1 event-log row")
                            continue
                        if eid not in set(episodes.episode_id.astype(str)) or attempt not in (1, 2) or not math.isfinite(timestamp):
                            issues.append(f"{eid}: unknown episode or invalid attempt/timestamp in R1 event log")
                            continue
                        attempt_rows.setdefault(eid, {}).setdefault(attempt, []).append(log_row)
            except Exception as exc:
                issues.append(f"Could not read logs/R1_events.csv.gz: {type(exc).__name__}: {exc}")
        for row in episodes.itertuples(index=False):
            eid = str(row.episode_id)
            run_json = root / "results/run_json" / f"{eid}.json"
            replay = root / "replay_csv/R1" / f"{eid}.csv"
            sim_result = root / "results/simulator_results/R1" / f"{eid}.json"
            audit_file = root / "logs/R1" / f"{eid}.json"
            if not run_json.is_file():
                missing_json.append(eid)
            else:
                try:
                    obj = json.loads(run_json.read_text(encoding="utf-8"))
                    for key in ["episode_id", "csv_sha256", "simulator_result_sha256", "attempt_log_sha256", "task_completion", "false_grasp", "miss", "cue_correct_success", "invalid_state_detected", "invalid_state_reruns", "grasp_onset"]:
                        if key not in obj or key not in episodes.columns:
                            bad_json.append(eid); break
                        left, right = obj[key], getattr(row, key)
                        if key == "grasp_onset":
                            if (left is None and not pd.isna(right)) or (left is not None and (pd.isna(right) or not math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-8))):
                                bad_json.append(eid); break
                        elif key in {"task_completion", "false_grasp", "miss", "cue_correct_success", "invalid_state_detected"}:
                            if _bool_value(left, key) != _bool_value(right, key):
                                bad_json.append(eid); break
                        elif str(left) != str(right):
                            bad_json.append(eid); break
                except Exception:
                    bad_json.append(eid)
            if not replay.is_file():
                bad_replay.append(f"missing:{eid}")
            elif not hasattr(row, "csv_sha256") or str(row.csv_sha256) != sha256(replay):
                bad_replay.append(f"hash:{eid}")
            else:
                bad_replay.extend(validate_r1_replay_content(replay, row))
            if not sim_result.is_file():
                bad_simulator.append(f"missing:{eid}")
            # Mapping and aggregate episode must carry identical predictions and sources.
            if not mapping_by_id.empty and eid in mapping_by_id.index:
                maprow = mapping_by_id.loc[eid]
                comparisons = {
                    "decoder": (str(row.decoder), str(maprow.decoder)),
                    "variant": (str(row.variant), str(maprow.variant)),
                    "subject": (str(row.subject), str(maprow.subject)),
                    "pair_id": (str(row.pair_id), str(maprow.pair_id)),
                    "decoy_epoch_uid": (str(row.decoy_epoch_uid), str(maprow.decoy_epoch_uid)),
                    "grasp_epoch_uid": (str(row.grasp_epoch_uid), str(maprow.grasp_epoch_uid)),
                    "decoy_label": (str(row.decoy_label), str(maprow.decoy_prediction)),
                    "grasp_label": (str(row.grasp_label), str(maprow.grasp_prediction)),
                }
                for key, (left, right) in comparisons.items():
                    if left != right:
                        bad_json.append(eid); break
                for key, mkey in [("decoy_confidence", "decoy_confidence"), ("grasp_confidence", "grasp_confidence")]:
                    if not math.isclose(float(getattr(row, key)), float(maprow[mkey]), rel_tol=0.0, abs_tol=1e-10):
                        bad_json.append(eid); break
            # Exactly one attempt normally, two only when a single retry was recorded.
            reruns = int(row.invalid_state_reruns)
            expected_attempts = {1} if reruns == 0 else {1, 2} if reruns == 1 else set()
            combined_attempts = attempt_rows.get(eid, {})
            actual_attempts = set(combined_attempts)
            if actual_attempts != expected_attempts:
                bad_json.append(eid)
            false_final = False
            if not audit_file.is_file():
                bad_json.append(eid)
            else:
                try:
                    audit_payload = json.loads(audit_file.read_text(encoding="utf-8"))
                    if audit_payload.get("episode_id") != eid:
                        raise ValueError("episode ID mismatch")
                    if not hasattr(row, "attempt_log_sha256") or sha256(audit_file) != str(row.attempt_log_sha256):
                        raise ValueError("attempt-log SHA-256 mismatch")
                    per_episode_events = audit_payload.get("events")
                    if not isinstance(per_episode_events, list) or not per_episode_events:
                        raise ValueError("events must be a non-empty list")
                    per_episode_attempts: dict[int, list[dict]] = {}
                    for event in per_episode_events:
                        attempt = int(event["attempt_index"])
                        timestamp = float(event["timestamp_s"])
                        if attempt not in (1, 2) or not math.isfinite(timestamp):
                            raise ValueError("invalid event attempt/timestamp")
                        per_episode_attempts.setdefault(attempt, []).append(event)
                    if set(per_episode_attempts) != expected_attempts:
                        raise ValueError(f"per-episode audit attempts {sorted(per_episode_attempts)} differ from expected {sorted(expected_attempts)}")
                    # The concatenated gzip log must match the immutable per-episode audit stream.
                    for attempt, events_for_attempt in per_episode_attempts.items():
                        combined = combined_attempts.get(attempt, [])
                        if len(combined) != len(events_for_attempt):
                            raise ValueError(f"combined event count differs for attempt {attempt}")
                        for canonical, streamed in zip(events_for_attempt, combined):
                            if (str(canonical.get("label")) != str(streamed.get("label"))
                                or str(canonical.get("controller_state")) != str(streamed.get("controller_state"))
                                or str(canonical.get("released_command")) != str(streamed.get("released_command"))
                                or str(canonical.get("task_state")) != str(streamed.get("task_state"))
                                or not math.isclose(float(canonical.get("timestamp_s")), float(streamed.get("timestamp_s")), rel_tol=0.0, abs_tol=1e-9)):
                                raise ValueError(f"combined event stream differs for attempt {attempt}")
                    final_attempt = reruns + 1
                    final_log = per_episode_attempts[final_attempt]
                    false_final = any(2.0 <= float(x["timestamp_s"]) < 4.0 and x.get("controller_state") == "EXECUTING" and x.get("released_command") == "CLOSE" for x in final_log)
                except Exception as exc:
                    bad_json.append(eid)
                    false_final = False
            if sim_result.is_file():
                issues.extend(validate_r1_simulator_evidence(root, row, false_final))
        require(not missing_json, f"Missing run JSON for {len(missing_json)} committed episodes", issues)
        require(not bad_json, f"Run JSON/mapping/event-log provenance mismatch for {len(bad_json)} committed episodes", issues)
        require(not bad_replay, f"Missing/invalid/hash/content-mismatched replay CSVs: {bad_replay[:8]}", issues)
        require(not bad_simulator, f"Missing full simulator results for {len(bad_simulator)} committed episodes", issues)

    analysis_path = root / "results/WP5_ANALYSIS.json"
    analysis = None
    if complete and not args.allow_partial:
        require(analysis_path.is_file(), "Completed WP5 run is missing WP5_ANALYSIS.json; analyze before validating/sealing", issues)
    if analysis_path.is_file():
        try:
            analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
            inf = analysis.get("H_R1_inference", {})
            require(inf.get("status") != "ANALYSIS_ERROR", "WP5_ANALYSIS.json records ANALYSIS_ERROR", issues)
            if analysis.get("confirmatory_H_R1_allowed"):
                require(inf.get("status") == "TESTED_CONDITIONAL_ON_V1", "Confirmatory H-R1 gate is true but inference was not tested", issues)
                require(bool(analysis.get("cohort_audit", {}).get("source_edf_sha256_verified")), "Confirmatory H-R1 lacks source EDF SHA-256 re-verification", issues)
                require(bool(analysis.get("R1_complete_against_deterministic_worklist")), "Confirmatory H-R1 lacks complete deterministic R1 worklist", issues)
            if analysis.get("WP5_run_complete") and analysis.get("WP5_status") != "COMPLETED":
                issues.append("WP5_ANALYSIS run status disagrees with completed run status")
        except Exception as exc:
            issues.append(f"Could not read/validate WP5_ANALYSIS.json: {type(exc).__name__}: {exc}")

    if complete and not args.allow_partial and analysis is not None:
        # A full, gated run cannot silently downgrade H-R1 after the audit has
        # already shown every prerequisite to be present.
        full_requested = len(run.get("subjects_requested", [])) == 109 and set(run.get("subjects_requested", [])) == {f"S{i:03d}" for i in range(1, 110)}
        v1_pass = bool(json.loads((root / "results/decoder_quality_R1.json").read_text()).get("V1", {}).get("passed", False))
        if full_requested and v1_pass and dataset_audit.get("source_edf_hashes_verified") and dataset_audit.get("manifest_structure_verified"):
            require(bool(analysis.get("confirmatory_H_R1_allowed")), "Full cohort + V1 pass + verified sources but WP5 analysis did not enable confirmatory H-R1", issues)

    summary = {
        "passed": not issues, "issues": issues, "run_id": root.name,
        "status": status.get("status"), "epochs": int(len(epoch)),
        "predictions": int(len(pred)), "episodes": int(len(episodes)) if 'episodes' in locals() else 0,
        "complete": complete, "dataset_audit": dataset_audit,
        "analysis_status": (analysis or {}).get("H_R1_inference", {}).get("status"),
        "confirmatory_H_R1_allowed": (analysis or {}).get("confirmatory_H_R1_allowed", False),
    }
    (root / "results/VALIDATION_REPORT.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if not issues else 2


if __name__ == "__main__":
    raise SystemExit(main())
