#!/usr/bin/env python3
"""Analyze WP5 outputs. Confirmatory inference is disabled for pilot/subset runs."""
from __future__ import annotations
import argparse, json, itertools, math, hashlib, platform, traceback, re, sys
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import mcnemar
try:
    from p6_integrity import parse_bool_series, expected_r1_episodes, validate_r1_tables
except ModuleNotFoundError:  # supports importlib-based audits/tests as well as CLI execution
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from p6_integrity import parse_bool_series, expected_r1_episodes, validate_r1_tables


def exact_ci(k: int, n: int, alpha: float = 0.05) -> list[float]:
    if n <= 0:
        return [float("nan"), float("nan")]
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def holm(items: list[dict], p_key: str = "p_value") -> list[dict]:
    if not items:
        return items
    adjusted = multipletests([float(x[p_key]) for x in items], method="holm")[1]
    for row, p_adj in zip(items, adjusted):
        row["p_holm"] = float(p_adj)
        row["significant_holm_0.05"] = bool(p_adj < 0.05)
    return items




def subject_cluster_rate_summary(group: pd.DataFrame, column: str, n_boot: int, seed: int) -> dict:
    """Summarize repeated episode outcomes with participants as the resampling unit."""
    per_subject = group.groupby("subject", observed=True)[column].mean().dropna().to_numpy(dtype=float)
    if len(per_subject) == 0:
        return {"subject_mean_rate": None, "subject_cluster_bootstrap_ci95": [None, None], "n_subjects": 0}
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.integers(0, len(per_subject), size=len(per_subject))
        draws[i] = float(per_subject[sample].mean())
    return {
        "subject_mean_rate": float(per_subject.mean()),
        "subject_cluster_bootstrap_ci95": np.quantile(draws, [0.025, 0.975]).astype(float).tolist(),
        "n_subjects": int(len(per_subject)),
        "bootstrap_resamples": int(n_boot),
        "bootstrap_seed": int(seed),
        "resampling_unit": "participant",
    }

def subject_bootstrap_pair_differences(raw: pd.DataFrame, pairs: list[tuple[str, str]], n_boot: int, seed: int) -> dict:
    means = raw.groupby(["subject", "decoder"], observed=True)["cue_correct_success"].mean().unstack()
    means = means.dropna(subset=sorted(set(x for p in pairs for x in p)))
    subjects = means.index.to_numpy()
    if len(subjects) < 2:
        return {f"{a}-{b}": {"ci95": [None, None], "n_subjects": int(len(subjects))} for a, b in pairs}
    rng = np.random.default_rng(seed)
    out = {}
    for a, b in pairs:
        point = float((means[a] - means[b]).mean())
        draws = np.empty(n_boot, dtype=float)
        av = means[a].to_numpy(dtype=float)
        bv = means[b].to_numpy(dtype=float)
        diff = av - bv
        for i in range(n_boot):
            idx = rng.integers(0, len(diff), len(diff))
            draws[i] = float(diff[idx].mean())
        out[f"{a}-{b}"] = {
            "risk_difference_a_minus_b": point,
            "ci95": np.quantile(draws, [0.025, 0.975]).astype(float).tolist(),
            "resamples": int(n_boot), "seed": int(seed), "n_subjects": int(len(subjects)),
            "estimand": "unweighted mean of subject-level matched episode success-rate differences",
        }
    return out



def subject_cluster_signflip(raw: pd.DataFrame, pairs: list[tuple[str, str]], n_perm: int, seed: int) -> list[dict]:
    """Paired sign-flip test on one matched decoder contrast per subject.

    Episodes are first averaged within subject, so repeated trials do not
    masquerade as independent participants.
    """
    means = raw.groupby(["subject", "decoder"], observed=True)["cue_correct_success"].mean().unstack()
    needed = sorted(set(x for pair in pairs for x in pair))
    means = means.dropna(subset=needed)
    rng = np.random.default_rng(seed)
    out = []
    for a, b in pairs:
        diff = (means[a] - means[b]).to_numpy(dtype=float)
        if len(diff) < 2:
            out.append({"a": a, "b": b, "n_subjects": int(len(diff)), "risk_difference_a_minus_b": None, "p_value": None})
            continue
        observed = float(np.mean(diff))
        # Monte Carlo two-sided sign-flip randomization test at subject level.
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(diff)), replace=True)
        null = np.mean(signs * diff[None, :], axis=1)
        p_value = float((1 + np.sum(np.abs(null) >= abs(observed))) / (n_perm + 1))
        out.append({"a": a, "b": b, "n_subjects": int(len(diff)), "risk_difference_a_minus_b": observed, "p_value": p_value, "resamples": int(n_perm), "seed": int(seed), "unit_of_permutation": "participant"})
    valid = [x for x in out if x.get("p_value") is not None]
    if valid:
        adjusted = multipletests([x["p_value"] for x in valid], method="holm")[1]
        for row, p_adj in zip(valid, adjusted):
            row["p_holm"] = float(p_adj)
            row["significant_holm_0.05"] = bool(p_adj < 0.05)
    return out

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _cohort_audit(run_dir: Path, run_manifest: dict, quality: dict, verify_source_files: bool) -> dict:
    requested = [str(x) for x in run_manifest.get("subjects_requested", [])]
    planned = {f"S{i:03d}" for i in range(1, 110)}
    full_request = len(requested) == 109 and set(requested) == planned and len(set(requested)) == 109
    valid_ids = set(map(str, run_manifest.get("subjects_validated_ids", [])))
    exclusions = run_manifest.get("subjects_excluded", quality.get("excluded_subjects", [])) or []
    excluded_ids = [str(row.get("subject", "")) for row in exclusions]
    excluded_set = set(excluded_ids)
    valid_count = int(run_manifest.get("subjects_validated", quality.get("valid_subjects", 0)))
    ids_accounted = bool(
        len(valid_ids) == valid_count
        and len(excluded_ids) == len(excluded_set)
        and valid_ids.isdisjoint(excluded_set)
        and valid_ids.union(excluded_set) == set(requested)
        and bool(run_manifest.get("cohort_accounted", False))
    )

    issues: list[str] = []
    manifest_path = run_dir / "registry/EEGMMIDB_MANIFEST.csv"
    manifest = None
    manifest_hash_ok = False
    manifest_structure_ok = False
    source_hashes_verified = False
    if not manifest_path.is_file():
        issues.append("Missing registry/EEGMMIDB_MANIFEST.csv")
    else:
        try:
            manifest_hash = _sha256_file(manifest_path)
            manifest_hash_ok = manifest_hash == run_manifest.get("dataset_manifest_sha256")
            if not manifest_hash_ok:
                issues.append("EEGMMIDB_MANIFEST.csv SHA-256 does not match run_manifest.dataset_manifest_sha256")
            manifest = pd.read_csv(manifest_path)
            needed = {"subject", "run", "path", "sha256", "bytes"}
            if not needed.issubset(manifest.columns):
                issues.append(f"EEGMMIDB_MANIFEST.csv missing columns: {sorted(needed-set(manifest.columns))}")
            else:
                manifest["subject"] = manifest["subject"].astype(str)
                manifest["run"] = manifest["run"].astype(str)
                expected_pairs = {(subject, run) for subject in requested for run in ("R04", "R08", "R12")}
                actual_pairs = list(zip(manifest.subject, manifest.run))
                manifest_structure_ok = (
                    len(manifest) == 3 * len(requested)
                    and len(set(actual_pairs)) == len(actual_pairs)
                    and set(actual_pairs) == expected_pairs
                    and manifest["path"].astype(str).is_unique
                    and manifest["sha256"].astype(str).map(lambda x: bool(re.fullmatch(r"[0-9a-fA-F]{64}", x))).all()
                    and (pd.to_numeric(manifest["bytes"], errors="coerce") > 0).all()
                    and int(run_manifest.get("dataset_files_indexed", -1)) == len(manifest)
                )
                if not manifest_structure_ok:
                    issues.append("EEGMMIDB manifest does not exactly cover each requested subject's R04/R08/R12 EDF files")
        except Exception as exc:
            issues.append(f"Could not parse EEGMMIDB_MANIFEST.csv: {type(exc).__name__}: {exc}")

    qc_path = run_dir / "registry/SUBJECT_QC.csv"
    exclusion_path = run_dir / "registry/SUBJECT_EXCLUSIONS.csv"
    qc_ok = False
    if not qc_path.is_file():
        issues.append("Missing registry/SUBJECT_QC.csv")
    else:
        try:
            qc = pd.read_csv(qc_path).fillna("")
            if not {"subject", "status"}.issubset(qc.columns):
                issues.append("SUBJECT_QC.csv must contain subject and status")
            else:
                qc["subject"] = qc.subject.astype(str)
                qc_status = dict(zip(qc.subject, qc.status.astype(str)))
                expected_status = {sid: ("VALID" if sid in valid_ids else "EXCLUDED_BY_PRE_REGISTERED_QC") for sid in requested}
                qc_ok = len(qc) == len(requested) and qc.subject.is_unique and qc_status == expected_status
                if not qc_ok:
                    issues.append("SUBJECT_QC.csv does not reconcile exactly with run_manifest valid/excluded subjects")
        except Exception as exc:
            issues.append(f"Could not parse SUBJECT_QC.csv: {type(exc).__name__}: {exc}")

    exclusion_ok = False
    if not exclusion_path.is_file():
        issues.append("Missing registry/SUBJECT_EXCLUSIONS.csv")
    else:
        try:
            ex = pd.read_csv(exclusion_path).fillna("")
            if not {"subject", "reason", "qc_rule"}.issubset(ex.columns):
                issues.append("SUBJECT_EXCLUSIONS.csv must contain subject, reason and qc_rule")
            else:
                ex_ids = ex.subject.astype(str).tolist()
                exclusion_ok = (
                    len(ex_ids) == len(excluded_ids)
                    and set(ex_ids) == excluded_set
                    and len(set(ex_ids)) == len(ex_ids)
                    and ex.reason.astype(str).str.strip().ne("").all()
                    and ex.qc_rule.astype(str).str.strip().ne("").all()
                )
                if not exclusion_ok:
                    issues.append("SUBJECT_EXCLUSIONS.csv does not reconcile with manifest exclusions or lacks pre-registered QC reasons")
        except Exception as exc:
            issues.append(f"Could not parse SUBJECT_EXCLUSIONS.csv: {type(exc).__name__}: {exc}")

    if verify_source_files and manifest is not None and {"path", "sha256", "bytes"}.issubset(manifest.columns):
        data_root_raw = run_manifest.get("data_root")
        if not data_root_raw:
            issues.append("run_manifest.data_root is missing; source EDF hashes cannot be verified")
        else:
            data_root = Path(data_root_raw).expanduser().resolve()
            verified = True
            for row in manifest.itertuples(index=False):
                try:
                    source_path = (data_root / str(row.path)).resolve()
                    source_path.relative_to(data_root)
                    if not source_path.is_file():
                        raise FileNotFoundError(source_path)
                    if source_path.stat().st_size != int(row.bytes) or _sha256_file(source_path) != str(row.sha256):
                        raise ValueError("size/SHA-256 mismatch")
                except Exception as exc:
                    verified = False
                    issues.append(f"Source EDF verification failed for {getattr(row, 'path', '?')}: {type(exc).__name__}: {exc}")
                    break
            source_hashes_verified = verified
    elif not verify_source_files:
        issues.append("Source EDF re-hashing explicitly skipped; confirmatory H-R1 is disabled")

    quality_ids_ok = (
        int(quality.get("valid_subjects", valid_count)) == valid_count
        and {str(x.get("subject")) for x in (quality.get("excluded_subjects", []) or [])} == excluded_set
    )
    if not quality_ids_ok:
        issues.append("decoder_quality_R1.json cohort counts/exclusions do not match run_manifest.json")

    accounted = bool(
        ids_accounted and manifest_hash_ok and manifest_structure_ok and qc_ok and exclusion_ok
        and quality_ids_ok and (source_hashes_verified if verify_source_files else False)
    )
    return {
        "full_109_subject_request": bool(full_request),
        "valid_subjects": valid_count,
        "valid_subject_ids": sorted(valid_ids),
        "excluded_subjects": exclusions,
        "subject_ids_accounted": bool(ids_accounted),
        "dataset_manifest_sha256_verified": bool(manifest_hash_ok),
        "dataset_manifest_structure_verified": bool(manifest_structure_ok),
        "subject_qc_reconciled": bool(qc_ok),
        "subject_exclusions_reconciled": bool(exclusion_ok),
        "quality_summary_reconciled": bool(quality_ids_ok),
        "source_edf_sha256_verified": bool(source_hashes_verified),
        "source_edf_hash_verification_requested": bool(verify_source_files),
        "full_requested_cohort_accounted": bool(full_request and accounted),
        "issues": issues,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True, help="P6 run output directory")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261008)
    ap.add_argument("--skip-source-file-hash", action="store_true", help="Skip EDF re-hashing; results remain descriptive and H-R1 confirmatory inference is disabled.")
    args = ap.parse_args()
    if args.bootstrap < 100:
        raise SystemExit("--bootstrap must be at least 100; use 10000 for the registered final analysis.")
    run_dir = Path(args.run_dir).expanduser().resolve()
    results = run_dir / "results"
    run_manifest = json.loads((run_dir / "registry/run_manifest.json").read_text(encoding="utf-8"))
    expected_script_hash = run_manifest.get("code_sha256", {}).get("scripts/analyze_wp5.py")
    if expected_script_hash:
        actual_script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if actual_script_hash != expected_script_hash:
            raise SystemExit("analyze_wp5.py differs from the code frozen in run_manifest.json; use the original frozen script or a new RUN_ID.")
    project_root = Path(__file__).resolve().parents[1]
    source_mismatches = []
    for rel, expected in run_manifest.get("code_sha256", {}).items():
        source_path = project_root / rel
        if not source_path.is_file() or hashlib.sha256(source_path.read_bytes()).hexdigest() != expected:
            source_mismatches.append(rel)
    if source_mismatches:
        raise SystemExit("P6 source files differ from run_manifest.json: " + ", ".join(source_mismatches[:12]) + ". Restore the frozen code or create a new RUN_ID.")

    # Compare the complete environment, including direct MyoSim image dependencies.
    frozen_env = run_manifest.get("environment", {})
    current_env = {"python": platform.python_version()}
    environment_distributions = {
        "numpy": "numpy", "scipy": "scipy", "pandas": "pandas", "mne": "mne",
        "scikit_learn": "scikit-learn", "pyriemann": "pyriemann", "mujoco": "mujoco",
        "statsmodels": "statsmodels", "patsy": "patsy", "pyyaml": "PyYAML",
        "matplotlib": "matplotlib", "imageio": "imageio", "pillow": "Pillow",
    }
    for key, dist in environment_distributions.items():
        try:
            current_env[key] = package_version(dist)
        except PackageNotFoundError:
            current_env[key] = None
    if frozen_env and current_env != frozen_env:
        missing_keys = sorted(set(frozen_env) ^ set(current_env))
        changed = sorted(k for k in set(frozen_env) & set(current_env) if frozen_env[k] != current_env[k])
        raise SystemExit(f"Analysis runtime differs from run_manifest.environment; missing_keys={missing_keys}, changed_versions={changed}. Restore the recorded environment.")

    quality_path = results / "decoder_quality_R1.json"
    if not quality_path.is_file():
        raise SystemExit("Missing results/decoder_quality_R1.json")
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    episodes_path = results / "real_episodes.csv"
    if not episodes_path.exists():
        raise SystemExit("Missing results/real_episodes.csv. Run WP5 R1 replay first (decode-only is not enough).")
    df = pd.read_csv(episodes_path)
    if "arm" not in df.columns:
        raise SystemExit("results/real_episodes.csv is missing arm")
    df = df[df["arm"].astype(str) == "R1"].copy()
    if df.empty:
        raise SystemExit("No R1 episode outcomes found.")
    for col in ["cue_correct_success", "task_completion", "false_grasp", "miss", "invalid_state_detected"]:
        if col not in df.columns:
            raise SystemExit(f"R1 episode table is missing required boolean outcome: {col}")
        try:
            df[col] = parse_bool_series(df[col], field=f"real_episodes.{col}")
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc

    descriptive = []
    for (decoder, variant), g in df.groupby(["decoder", "variant"], sort=True, observed=True):
        n = len(g)
        row = {"decoder": str(decoder), "variant": str(variant), "n_episodes": int(n), "n_subjects": int(g.subject.nunique())}
        for outcome_i, col in enumerate(["cue_correct_success", "task_completion", "false_grasp", "miss", "invalid_state_detected"]):
            k = int(g[col].sum())
            cluster = subject_cluster_rate_summary(g, col, args.bootstrap, args.seed + outcome_i)
            row[col] = {
                "successes_or_events": k, "n_episodes": int(n),
                "pooled_episode_rate": k / n if n else None,
                **cluster,
                "uncertainty_note": "95% CI bootstraps participants, not individual repeated episodes",
            }
        if "grasp_onset" in g:
            vals = pd.to_numeric(g["grasp_onset"], errors="coerce").dropna()
            row["grasp_onset_s"] = {"n": int(len(vals)), "median": float(vals.median()) if len(vals) else None, "mean": float(vals.mean()) if len(vals) else None}
        descriptive.append(row)

    cohort = _cohort_audit(run_dir, run_manifest, quality, verify_source_files=not args.skip_source_file_hash)
    requested = run_manifest.get("subjects_requested", [])
    full_dataset_request = cohort["full_109_subject_request"]
    valid_subjects = cohort["valid_subjects"]
    exclusions = cohort["excluded_subjects"]
    valid_ids = set(cohort["valid_subject_ids"])
    complete_valid_cohort = cohort["full_requested_cohort_accounted"]
    v1_pass = bool(quality.get("V1", {}).get("passed", False))

    status_path = results / "WP5_STATUS.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {"status": "UNKNOWN"}
    run_complete = status.get("status") == "COMPLETED" and run_manifest.get("status") == "COMPLETED"
    r1_mapping_path = results / "episode_mapping.csv"
    mapping = pd.read_csv(r1_mapping_path) if r1_mapping_path.is_file() else pd.DataFrame()
    mapping = mapping[mapping.get("arm", pd.Series(dtype=str)).astype(str) == "R1"].copy() if len(mapping) else mapping
    epoch_path = run_dir / "registry/epoch_manifest.csv"
    epoch = pd.read_csv(epoch_path) if epoch_path.is_file() else pd.DataFrame()
    expected: dict[str, dict] = {}
    r1_issues: list[str] = []
    try:
        expected = expected_r1_episodes(epoch, valid_ids)
        r1_issues = validate_r1_tables(df, mapping, expected, require_complete=run_complete)
    except Exception as exc:
        r1_issues = [f"Could not derive/validate expected R1 worklist: {type(exc).__name__}: {exc}"]
    actual_ids = set(df.episode_id.astype(str)) if "episode_id" in df.columns else set()
    r1_complete = bool(
        run_complete and bool(expected) and actual_ids == set(expected)
        and set(mapping.episode_id.astype(str)) == set(expected) if "episode_id" in mapping.columns else False
    )
    expected_count = len(expected)
    if run_complete and int(status.get("R1_episode_count", -1)) != expected_count:
        r1_complete = False
        r1_issues.append("WP5_STATUS.json R1_episode_count does not match deterministic expected worklist")
    if run_complete and int(status.get("expected_R1_episode_count", expected_count)) != expected_count:
        r1_complete = False
        r1_issues.append("WP5_STATUS.json expected_R1_episode_count does not match deterministic expected worklist")
    r1_complete = bool(r1_complete and not r1_issues)

    confirmatory_allowed = bool(complete_valid_cohort and v1_pass and r1_complete)
    inferential = {"status": "NOT_RUN_PILOT_OR_V1_FAILED", "reason": None}
    fatal_analysis_error = False
    if not full_dataset_request:
        inferential["reason"] = "Subset run: engineering/pipeline pilot only. Do not report inferential H-R1 claims from this run."
    elif not complete_valid_cohort:
        inferential["reason"] = "The full cohort is not fully reconciled: verify all 327 source EDFs, subject QC/exclusion registers, and all 109 requested IDs. " + "; ".join(cohort["issues"][:5])
    elif not v1_pass:
        inferential["reason"] = "Registered V1 manipulation check failed; R1 results remain descriptive under the original protocol."
    elif not run_complete:
        inferential["status"] = "NOT_RUN_R1_NOT_COMPLETED"
        inferential["reason"] = f"WP5 run status is {status.get('status')}; R1 has not been declared complete."
    elif not r1_complete:
        inferential["status"] = "NOT_RUN_INCOMPLETE_R1"
        inferential["reason"] = "Completed status conflicts with deterministic R1 worklist/provenance. " + "; ".join(r1_issues[:8])
        fatal_analysis_error = True
    elif args.skip_source_file_hash:
        inferential["status"] = "NOT_RUN_SOURCE_HASHES_SKIPPED"
        inferential["reason"] = "EDF source files were not re-hashed in this analysis; confirmatory H-R1 is disabled."
    else:
        models = ["D1", "D2", "D3", "D4"]
        raw = df[(df.variant.astype(str) == "raw") & (df.decoder.astype(str).isin(models))].copy()
        required = {"episode_id", "subject", "pair_index", "pair_id", "decoder", "variant", "cue_correct_success"}
        missing = required - set(raw.columns)
        if missing:
            inferential = {"status": "ANALYSIS_ERROR", "error_type": "MissingColumns", "error": f"Missing columns: {sorted(missing)}"}
            fatal_analysis_error = True
        elif raw.duplicated(["subject", "pair_index", "decoder"]).any():
            inferential = {"status": "ANALYSIS_ERROR", "error_type": "DuplicateInferentialRows", "error": "Duplicate D1-D4 raw row for subject/pair_index/decoder."}
            fatal_analysis_error = True
        else:
            counts = raw.groupby(["subject", "pair_index"], observed=True)["decoder"].agg(lambda x: set(x.astype(str)))
            if any(x != set(models) for x in counts):
                inferential = {"status": "ANALYSIS_ERROR", "error_type": "UnmatchedDecoderRows", "error": "Every subject/pair_index must contain exactly one raw row for D1, D2, D3 and D4."}
                fatal_analysis_error = True
            elif raw.groupby(["subject", "pair_index"], observed=True)["pair_id"].nunique().gt(1).any():
                inferential = {"status": "ANALYSIS_ERROR", "error_type": "PairIdentityMismatch", "error": "D1-D4 decoder rows do not share the same pair_id."}
                fatal_analysis_error = True
            else:
                gee_out = {}
                try:
                    import statsmodels.api as sm
                    from statsmodels.genmod.cov_struct import Exchangeable
                    decoder_values = raw["decoder"].astype(str)
                    exog = pd.DataFrame({
                        "Intercept": np.ones(len(raw), dtype=float),
                        "D2_vs_D1": (decoder_values == "D2").to_numpy(dtype=float),
                        "D3_vs_D1": (decoder_values == "D3").to_numpy(dtype=float),
                        "D4_vs_D1": (decoder_values == "D4").to_numpy(dtype=float),
                    }, index=raw.index)
                    raw["cue_correct_success_int"] = raw["cue_correct_success"].astype(int)
                    gee = sm.GEE(
                        endog=raw["cue_correct_success_int"].to_numpy(dtype=float),
                        exog=exog,
                        groups=raw["subject"].astype(str).to_numpy(),
                        family=sm.families.Binomial(),
                        cov_struct=Exchangeable(),
                    ).fit()
                    p = len(gee.params)
                    wald = gee.wald_test(np.eye(p)[1:, :], scalar=True)
                    xnew = np.asarray([
                        [1.0, 0.0, 0.0, 0.0],
                        [1.0, 1.0, 0.0, 0.0],
                        [1.0, 0.0, 1.0, 0.0],
                        [1.0, 0.0, 0.0, 1.0],
                    ], dtype=float)
                    contrasts = []
                    for a, b in itertools.combinations(models, 2):
                        vec = (xnew[models.index(a)] - xnew[models.index(b)]).reshape(1, -1)
                        test = gee.t_test(vec)
                        effect = float(np.asarray(test.effect).reshape(-1)[0])
                        se = float(np.asarray(test.sd).reshape(-1)[0])
                        contrasts.append({
                            "a": a, "b": b, "log_odds_difference_a_minus_b": effect,
                            "odds_ratio": float(math.exp(effect)),
                            "ci95_odds_ratio": [float(math.exp(effect - 1.96 * se)), float(math.exp(effect + 1.96 * se))],
                            "p_value": float(np.asarray(test.pvalue).reshape(-1)[0]),
                        })
                    inferential = {
                        "status": "TESTED_CONDITIONAL_ON_V1", "V1_passed": True,
                        "GEE_global_decoder_effect": {
                            "wald_chi2": float(np.asarray(wald.statistic).squeeze()),
                            "df": int(p - 1), "p_value": float(np.asarray(wald.pvalue).squeeze()),
                            "linear_predictor": "logit(P(success)) = beta_0 + beta_2*I(decoder=D2) + beta_3*I(decoder=D3) + beta_4*I(decoder=D4); D1 is the reference",
                            "family": "binomial", "covariance": "exchangeable", "cluster": "subject",
                            "design_matrix": ["Intercept", "D2_vs_D1", "D3_vs_D1", "D4_vs_D1"],
                        },
                        "pairwise_GEE_contrasts": holm(contrasts),
                        "n_episodes": int(len(raw)), "n_subjects": int(raw.subject.nunique()),
                    }
                    pairs = list(itertools.combinations(models, 2))
                    wide = raw.pivot(index=["subject", "pair_index"], columns="decoder", values="cue_correct_success")
                    discordance_rows = []
                    mcnemar_rows = []
                    for a, b in pairs:
                        a_only = int(((wide[a] == 1) & (wide[b] == 0)).sum())
                        b_only = int(((wide[a] == 0) & (wide[b] == 1)).sum())
                        both = int(((wide[a] == 1) & (wide[b] == 1)).sum())
                        neither = int(((wide[a] == 0) & (wide[b] == 0)).sum())
                        discordance_rows.append({"a": a, "b": b, "n_matched_pairs": int(len(wide)), "a_only_success": a_only, "b_only_success": b_only, "interpretation": "descriptive counts; repeated episode pairs are clustered within participant"})
                        mcnemar_p = float(mcnemar([[both, a_only], [b_only, neither]], exact=True).pvalue)
                        mcnemar_rows.append({"a": a, "b": b, "n_matched_pairs": int(len(wide)), "both_success": both, "a_only_success": a_only, "b_only_success": b_only, "neither_success": neither, "p_value_nominal": mcnemar_p, "interpretation": "protocol-specified exact McNemar sensitivity; nominal because repeated pairs are clustered within participants"})
                    inferential["paired_episode_discordance_descriptive"] = discordance_rows
                    inferential["protocol_McNemar_sensitivity_nominal"] = holm(mcnemar_rows, p_key="p_value_nominal")
                    inferential["subject_cluster_signflip_pairwise"] = subject_cluster_signflip(raw, pairs, args.bootstrap, args.seed + 1)
                    inferential["subject_cluster_bootstrap_risk_differences"] = subject_bootstrap_pair_differences(raw, pairs, args.bootstrap, args.seed)
                    inferential["sensitivity_interpretation"] = "The original protocol-specified McNemar results are retained as nominal sensitivity only; participant-level sign-flip and participant-cluster bootstrap are additionally reported to respect repeated episodes within participants."
                except Exception as exc:
                    inferential = {"status": "ANALYSIS_ERROR", "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc(limit=20), "note": "Raw data and original outputs are preserved; inspect the traceback and frozen runtime before interpreting H-R1."}
                    fatal_analysis_error = True

    payload = {
        "schema": "P6-WP5-ANALYSIS-v1.1", "run_id": run_manifest.get("run_id"),
        "created_utc": pd.Timestamp.utcnow().isoformat(), "valid_subjects": valid_subjects,
        "requested_subjects": len(requested), "full_dataset_request": full_dataset_request,
        "full_requested_cohort_accounted": complete_valid_cohort,
        "complete_valid_109_subject_cohort": complete_valid_cohort,
        "valid_subject_ids": sorted(valid_ids), "excluded_subjects": exclusions,
        "cohort_audit": cohort,
        "WP5_status": status.get("status"), "WP5_run_complete": run_complete,
        "expected_R1_episode_count": expected_count, "R1_episode_count_observed": int(len(df)),
        "R1_complete_against_deterministic_worklist": r1_complete, "R1_validation_issues": r1_issues,
        "source_environment": {"frozen": frozen_env, "analysis": current_env},
        "V1": quality.get("V1", {}), "confirmatory_H_R1_allowed": confirmatory_allowed,
        "decoder_quality": quality.get("variants", {}), "R1_episode_descriptive": descriptive,
        "H_R1_inference": inferential,
        "interpretation_guard": "H-R1 is tested only when all 109 requested subjects are accounted for, all 327 source EDFs are indexed and their bytes/SHA-256 are re-verified, QC registers reconcile, V1 passes, WP5 status is COMPLETED, and every deterministic D1-D5 raw/Platt R1 episode is present with matched source provenance. D5 is a within-subject reference, not part of the D1-D4 between-subject GEE. Episodes are repeated within participants; uncertainty summaries resample participants. The sample-and-hold replay is not continuous online EEG decoding.",
    }
    (results / "WP5_ANALYSIS.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(descriptive).to_csv(results / "WP5_EPISODE_DESCRIPTIVE.csv", index=False)
    report = [
        "# WP5 analysis report", "", f"- Run: `{payload['run_id']}`",
        f"- Valid subjects: {valid_subjects}/109 planned", f"- Full 109-subject request: {full_dataset_request}",
        f"- Full cohort and source EDFs reconciled: {complete_valid_cohort}", f"- Excluded subjects: {len(exclusions)}",
        f"- V1: `{quality.get('V1', {}).get('status', 'UNKNOWN')}`", f"- WP5 status: `{status.get('status')}`",
        f"- Deterministic R1 worklist complete: `{r1_complete}`", f"- Confirmatory H-R1 allowed: `{confirmatory_allowed}`", "",
        "## Cohort / source verification", *[f"- {x}" for x in cohort["issues"]], "",
        "## R1 structural checks", *[f"- {x}" for x in r1_issues], "",
        "## Interpretation", payload["interpretation_guard"], "",
        "## Decoder / variant descriptive outcomes", "",
        "| Decoder | Variant | Episodes | Subjects | Cue-correct (subject mean, 95% cluster CI) | Task complete | False grasp | Miss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in descriptive:
        def rate(key):
            value = row.get(key, {}).get("subject_mean_rate")
            ci = row.get(key, {}).get("subject_cluster_bootstrap_ci95")
            if value is None:
                return "—"
            return f"{value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci and ci[0] is not None else f"{value:.3f}"
        report.append(f"| {row['decoder']} | {row['variant']} | {row['n_episodes']} | {row['n_subjects']} | {rate('cue_correct_success')} | {rate('task_completion')} | {rate('false_grasp')} | {rate('miss')} |")
    (results / "WP5_ANALYSIS_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"analysis": str(results / "WP5_ANALYSIS.json"), "status": inferential.get("status"), "confirmatory_H_R1_allowed": confirmatory_allowed, "r1_complete": r1_complete}, indent=2))
    return 2 if fatal_analysis_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
