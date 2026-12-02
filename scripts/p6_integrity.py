"""Shared structural checks for P6 WP5 episode tables.

This module contains no model fitting and does not alter the registered design.
It provides deterministic expected episode keys and strict data-type parsing.
"""
from __future__ import annotations

from typing import Iterable
import math
import pandas as pd


RUN_ORDER = {"R04": 0, "R08": 1, "R12": 2}
DECODERS = ("D1", "D2", "D3", "D4", "D5")
VARIANTS = ("raw", "plt")


def parse_bool_value(value, *, field: str = "value") -> bool:
    """Parse common CSV boolean encodings; reject unknown/missing values."""
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError(f"{field} contains a missing boolean value")
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "t"}:
        return True
    if text in {"false", "0", "no", "n", "f"}:
        return False
    raise ValueError(f"{field} contains an unrecognized boolean value: {value!r}")


def parse_bool_series(series: pd.Series, *, field: str) -> pd.Series:
    return series.map(lambda value: parse_bool_value(value, field=field)).astype(bool)


def expected_r1_episodes(epoch_manifest: pd.DataFrame, valid_subject_ids: Iterable[str]) -> dict[str, dict]:
    """Build the exact R1 episode-key/source mapping implied by the protocol.

    D1-D4 pair kth T1 with kth T2 after ordering R04, R08, R12 then cue onset.
    D5 pairs within R12 only. Each pair has raw and Platt variants.
    """
    required = {"epoch_uid", "subject", "run", "label", "cue_onset_s", "source_edf_sha256"}
    missing = required - set(epoch_manifest.columns)
    if missing:
        raise ValueError(f"epoch_manifest missing columns: {sorted(missing)}")
    epoch = epoch_manifest.copy()
    epoch["subject"] = epoch["subject"].astype(str)
    epoch["run"] = epoch["run"].astype(str)
    epoch["label"] = epoch["label"].astype(str)
    epoch["cue_onset_s"] = pd.to_numeric(epoch["cue_onset_s"], errors="coerce")
    if epoch["cue_onset_s"].isna().any():
        raise ValueError("epoch_manifest contains non-numeric cue_onset_s")
    unknown_runs = sorted(set(epoch["run"]) - set(RUN_ORDER))
    if unknown_runs:
        raise ValueError(f"epoch_manifest contains unexpected run IDs: {unknown_runs}")
    if epoch["epoch_uid"].duplicated().any():
        raise ValueError("epoch_manifest contains duplicate epoch_uid values")

    out: dict[str, dict] = {}
    for subject in sorted(set(map(str, valid_subject_ids))):
        sub = epoch[epoch["subject"] == subject].copy()
        for scope, selected in (
            ("D1_D4_ALL_RUNS", sub[sub["run"].isin(("R04", "R08", "R12"))]),
            ("D5_R12_ONLY", sub[sub["run"] == "R12"]),
        ):
            selected = selected.assign(_run_order=selected["run"].map(RUN_ORDER))
            selected = selected.sort_values(["_run_order", "cue_onset_s", "epoch_uid"], kind="mergesort")
            t1 = selected[selected["label"].isin(("T1", "OPEN"))]
            t2 = selected[selected["label"].isin(("T2", "CLOSE"))]
            n_pairs = min(len(t1), len(t2))
            for pair_index in range(1, n_pairs + 1):
                decoy = t1.iloc[pair_index - 1]
                grasp = t2.iloc[pair_index - 1]
                pair_id = f"R1_PAIR_{scope}_{subject}_{pair_index:02d}"
                decoy_uid = str(decoy["epoch_uid"])
                grasp_uid = str(grasp["epoch_uid"])
                decoder_set = ("D5",) if scope == "D5_R12_ONLY" else ("D1", "D2", "D3", "D4")
                for decoder in decoder_set:
                    for variant in VARIANTS:
                        episode_id = f"R1_{decoder}_{variant}_{subject}_{pair_index:02d}"
                        out[episode_id] = {
                            "episode_id": episode_id,
                            "pair_id": pair_id,
                            "arm": "R1",
                            "decoder": decoder,
                            "variant": variant,
                            "subject": subject,
                            "pair_index": pair_index,
                            "decoy_epoch_uid": decoy_uid,
                            "grasp_epoch_uid": grasp_uid,
                            "decoy_run": str(decoy["run"]),
                            "grasp_run": str(grasp["run"]),
                            "source_edf_sha256_decoy": str(decoy["source_edf_sha256"]),
                            "source_edf_sha256_grasp": str(grasp["source_edf_sha256"]),
                        }
    return out


def validate_r1_tables(
    episodes: pd.DataFrame,
    mapping: pd.DataFrame,
    expected: dict[str, dict],
    *,
    require_complete: bool,
) -> list[str]:
    """Validate episode IDs, decoder matching, pair identity and source epochs."""
    issues: list[str] = []
    required_episode_columns = {
        "episode_id", "arm", "pair_id", "decoder", "variant", "subject", "pair_index",
        "decoy_epoch_uid", "grasp_epoch_uid", "decoy_run", "grasp_run",
    }
    required_mapping_columns = required_episode_columns | {
        "source_edf_sha256_decoy", "source_edf_sha256_grasp",
    }
    for name, table, required in (
        ("real_episodes", episodes, required_episode_columns),
        ("episode_mapping", mapping, required_mapping_columns),
    ):
        missing = required - set(table.columns)
        if missing:
            issues.append(f"{name} missing required provenance columns: {sorted(missing)}")
        if "episode_id" not in table:
            continue
        if table["episode_id"].astype(str).duplicated().any():
            issues.append(f"{name} contains duplicate episode_id")
        unexpected = set(table["episode_id"].astype(str)) - set(expected)
        if unexpected:
            issues.append(f"{name} contains {len(unexpected)} unexpected R1 episode IDs")

    if "episode_id" not in episodes or "episode_id" not in mapping:
        return issues

    ep_ids = set(episodes["episode_id"].astype(str))
    map_ids = set(mapping["episode_id"].astype(str))
    if not ep_ids.issubset(map_ids):
        issues.append("real_episodes contains R1 IDs without a mapping row")
    if require_complete:
        missing_ep = set(expected) - ep_ids
        missing_map = set(expected) - map_ids
        if missing_ep:
            issues.append(f"real_episodes missing {len(missing_ep)} expected R1 episodes")
        if missing_map:
            issues.append(f"episode_mapping missing {len(missing_map)} expected R1 episodes")
        if ep_ids != set(expected):
            issues.append("real_episodes ID set differs from deterministic expected R1 worklist")
        if map_ids != set(expected):
            issues.append("episode_mapping ID set differs from deterministic expected R1 worklist")

    mapping_lookup = mapping.copy()
    mapping_lookup["episode_id"] = mapping_lookup["episode_id"].astype(str)
    if mapping_lookup["episode_id"].duplicated().any():
        return issues
    mapping_lookup = mapping_lookup.set_index("episode_id", drop=False)

    compare_fields = (
        "arm", "pair_id", "decoder", "variant", "subject", "pair_index",
        "decoy_epoch_uid", "grasp_epoch_uid", "decoy_run", "grasp_run",
        "source_edf_sha256_decoy", "source_edf_sha256_grasp",
    )
    for table_name, table in (("mapping", mapping), ("episodes", episodes)):
        if "episode_id" not in table:
            continue
        for row in table.to_dict("records"):
            eid = str(row.get("episode_id"))
            exp = expected.get(eid)
            if exp is None:
                continue
            for field in compare_fields:
                if field in row and field in exp:
                    actual = row.get(field)
                    target = exp[field]
                    if field == "pair_index":
                        try:
                            equal = int(actual) == int(target)
                        except (TypeError, ValueError):
                            equal = False
                    else:
                        equal = str(actual) == str(target)
                    if field.startswith("source_edf_sha256"):
                        equal = equal and bool(str(actual).strip()) and str(actual).lower() not in {"nan", "none"}
                    if not equal:
                        issues.append(f"{table_name} {eid} has mismatched {field}")
                        break

    # Check that each D1-D4 raw inferential group is exactly one matched row per decoder.
    raw = episodes[(episodes.get("decoder", pd.Series(dtype=str)).astype(str).isin(("D1", "D2", "D3", "D4"))) & (episodes.get("variant", pd.Series(dtype=str)).astype(str) == "raw")].copy()
    needed = {"subject", "pair_index", "pair_id", "decoder"}
    if needed.issubset(raw.columns):
        if raw.duplicated(["subject", "pair_index", "decoder"]).any():
            issues.append("D1-D4 raw episodes contain duplicate subject/pair_index/decoder rows")
        for key, group in raw.groupby(["subject", "pair_index"], observed=True):
            present = set(group["decoder"].astype(str))
            if require_complete and present != {"D1", "D2", "D3", "D4"}:
                issues.append(f"D1-D4 raw pairing is incomplete for {key}")
                continue
            if not present.issubset({"D1", "D2", "D3", "D4"}):
                issues.append(f"D1-D4 raw pairing has unexpected decoder IDs for {key}")
            if group["pair_id"].astype(str).nunique() != 1:
                issues.append(f"D1-D4 decoders have inconsistent pair_id for {key}")

    return list(dict.fromkeys(issues))
