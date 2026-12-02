#!/usr/bin/env python3
"""Create and verify an SHA-256 manifest for a P6 result directory."""
from __future__ import annotations
import argparse, hashlib, json, time, subprocess, sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--verify", action="store_true", help="Verify an existing artifact_manifest.json rather than creating it.")
    p.add_argument("--scope", choices=["wp5", "full-c2"], default="wp5",
                   help="Seal WP5 evidence only (default) or the completed primary-confirmatory C2 Arm E package.")
    a = p.parse_args()
    root = Path(a.run_dir).expanduser().resolve()
    manifest_path = root / "registry/artifact_manifest.json"
    if not a.verify:
        status_path = root / "results/WP5_STATUS.json"
        validation_path = root / "results/VALIDATION_REPORT.json"
        if not status_path.is_file() or json.loads(status_path.read_text(encoding="utf-8")).get("status") != "COMPLETED":
            raise SystemExit("Refusing to seal: results/WP5_STATUS.json must be COMPLETED. Pilot/partial runs are not final releases.")
        if not validation_path.is_file() or not json.loads(validation_path.read_text(encoding="utf-8")).get("passed", False):
            raise SystemExit("Refusing to seal: a passing results/VALIDATION_REPORT.json is required.")
        if a.scope == "full-c2":
            preflight_path = root / "results/PREFLIGHT.json"
            wp5_analysis_path = root / "results/WP5_ANALYSIS.json"
            wp2_status_path = root / "results/WP2_STATUS.json"
            crosscheck_path = root / "results/ANALYTIC_CROSSCHECK.json"
            c2_analysis_path = root / "results/ANALYSIS.json"
            c2_validator = Path(__file__).resolve().parents[1] / "p6/c2_episode/scripts/validate_c2_outputs.py"
            if not preflight_path.is_file():
                raise SystemExit("Refusing full-C2 seal: results/PREFLIGHT.json is missing.")
            preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
            if preflight.get("profile") != "full" or preflight.get("overall_pass") is not True:
                raise SystemExit("Refusing full-C2 seal: a passing full-profile preflight is required.")
            for path in (wp5_analysis_path, wp2_status_path, crosscheck_path, c2_analysis_path, c2_validator):
                if not path.is_file():
                    raise SystemExit(f"Refusing full-C2 seal: required evidence is missing: {path}")
            wp2 = json.loads(wp2_status_path.read_text(encoding="utf-8"))
            if (wp2.get("status") != "COMPLETED" or wp2.get("cells") != 54
                    or wp2.get("episodes") != 27000 or wp2.get("episodes_per_cell") != 500
                    or wp2.get("unique_episode_ids") is not True):
                raise SystemExit("Refusing full-C2 seal: WP2 does not certify the exact registered 54 x 500 Arm E grid.")
            crosscheck = json.loads(crosscheck_path.read_text(encoding="utf-8"))
            if crosscheck.get("pass") is not True or len(crosscheck.get("cells", [])) != 18:
                raise SystemExit("Refusing full-C2 seal: WP3 analytic cross-check is incomplete or failed.")
            audit = subprocess.run([sys.executable, str(c2_validator), "--run-dir", str(root)], capture_output=True, text=True)
            if audit.returncode != 0:
                raise SystemExit("Refusing full-C2 seal: C2 output provenance audit failed.\n" + audit.stdout + audit.stderr)
    if a.verify:
        if not manifest_path.is_file(): raise SystemExit("artifact_manifest.json not found")
        obj = json.loads(manifest_path.read_text())
        errors = []
        expected_files = set(obj["files"])
        actual_files = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file() and path != manifest_path}
        for rel in sorted(expected_files - actual_files): errors.append(f"missing:{rel}")
        for rel in sorted(actual_files - expected_files): errors.append(f"unsealed_extra_file:{rel}")
        for rel, expected in obj["files"].items():
            path = root / rel
            if path.is_file() and sha256(path) != expected: errors.append(f"hash_mismatch:{rel}")
        print(json.dumps({"verified": not errors, "files_checked": len(obj["files"]), "actual_files": len(actual_files), "errors": errors[:50]}, indent=2))
        return 0 if not errors else 2
    files = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path == manifest_path: continue
        # Do not silently include the raw EDF data, even if a user accidentally puts it under the run directory.
        if path.suffix.lower() in {".edf", ".bdf", ".gdf", ".fif"}:
            raise SystemExit(f"Raw EEG file found inside result directory; move it outside before sealing: {path}")
        files[str(path.relative_to(root))] = sha256(path)
    obj = {"schema": "P6-ARTIFACT-MANIFEST-v1", "scope": a.scope, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "root_name": root.name, "files": files}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"sealed": True, "files": len(files), "manifest": str(manifest_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
