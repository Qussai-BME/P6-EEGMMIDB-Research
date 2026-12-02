#!/usr/bin/env python3
"""P6 WP5 fast-track runner.

Keeps the registered D1-D5 feature/model/CV definitions while adding explicit
paths, local-data-first acquisition, run isolation, pilot selection, and full
source-epoch provenance. The episode interface remains sample-and-hold (10
repeated windows); this is NOT a continuous-stream BCI evaluation.
"""
from __future__ import annotations
import argparse, concurrent.futures, csv, gzip, hashlib, json, math, os, platform, subprocess, sys, time, urllib.request
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
import numpy as np, pandas as pd, mne, scipy, sklearn
from scipy.signal import welch, butter, sosfiltfilt
from scipy.integrate import trapezoid
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
from mne.decoding import CSP
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace


def _parse_args():
    p = argparse.ArgumentParser(description="Run P6 WP5 from local PhysioNet EEGMMIDB EDF files.")
    p.add_argument("--data-dir", required=True, help="PhysioNet EEGMMIDB root; raw EDF files stay outside the run directory.")
    p.add_argument("--output-dir", required=True, help="A new, dedicated run directory; reuse the same directory only to resume this exact run.")
    p.add_argument("--subjects", default="all", help="all, a range such as S001-S010, or comma-separated IDs such as S001,S004,S010.")
    p.add_argument("--download-missing", action="store_true", help="Download only missing requested R04/R08/R12 EDF files. Default: offline/local only.")
    p.add_argument("--max-new-episodes", type=int, default=0, help="Run only this many additional R1 episodes, then stop resumably; 0 means all.")
    p.add_argument("--decode-only", action="store_true", help="Train/evaluate decoders and write predictions, but do not launch MyoSim episodes.")
    p.add_argument("--allow-smoke-preflight", action="store_true", help="Permit a smoke-profile preflight for a pilot of at most 10 subjects.")
    return p.parse_args()

ARGS = _parse_args()
_C2 = Path(__file__).resolve().parents[1]
_REPO = _C2.parents[1]
OUT = Path(ARGS.output_dir).expanduser().resolve()
DATA = Path(ARGS.data_dir).expanduser().resolve()
REF = _C2 / "scripts"
sys.path.insert(0, str(REF))
sys.path.insert(0, str(_REPO / "scripts"))
from c2_runner import run, write
from c2_emulator_pilot import build
from p6_execution_utils import run_with_invalid_retry

RUNS = ["R04", "R08", "R12"]
runs = RUNS  # Compatibility alias for WP5 run iteration
for _d in ["registry", "results", "replay_csv/R1", "results/run_json", "results/simulator_results/R1", "logs/R1", "logs", "figures", "cache"]:
    (OUT / _d).mkdir(parents=True, exist_ok=True)
if not DATA.is_dir():
    raise SystemExit(f"EEGMMIDB data directory does not exist: {DATA}")
if ARGS.max_new_episodes < 0:
    raise SystemExit("--max-new-episodes must be >= 0")

def parse_subjects(spec: str) -> list[int]:
    spec = spec.strip()
    if spec.lower() == "all":
        return list(range(1, 110))
    out: set[int] = set()
    for token in spec.split(","):
        token = token.strip().upper()
        if not token:
            continue
        m = __import__("re").fullmatch(r"S?(\d{1,3})\s*-\s*S?(\d{1,3})", token)
        if m:
            a, b = map(int, m.groups())
            if a > b:
                raise ValueError(f"Invalid descending subject range: {token}")
            out.update(range(a, b + 1))
        else:
            m = __import__("re").fullmatch(r"S?(\d{1,3})", token)
            if not m:
                raise ValueError(f"Invalid subject selector: {token}")
            out.add(int(m.group(1)))
    if not out or min(out) < 1 or max(out) > 109:
        raise ValueError("Subject IDs must be between S001 and S109")
    return sorted(out)

SUBJECT_IDS = parse_subjects(ARGS.subjects)
if len(SUBJECT_IDS) < 5:
    raise SystemExit("At least 5 eligible subjects are required for the registered 5-fold GroupKFold; use >=10 for the pilot.")
FREEZE = OUT / "registry" / "P6_FASTTRACK_FREEZE.json"
if not FREEZE.exists():
    raise SystemExit(f"Missing successful preflight freeze: {FREEZE}. Run scripts/run_preflight.py first.")
freeze_obj = json.loads(FREEZE.read_text(encoding="utf-8"))
if not freeze_obj.get("overall_pass", False):
    raise SystemExit("Preflight was not fully passed; refusing to run WP5.")
if freeze_obj.get("profile") == "smoke" and (len(SUBJECT_IDS) > 10 or not ARGS.allow_smoke_preflight):
    raise SystemExit("Smoke preflight only permits an explicitly authorized pilot of <=10 subjects. Use --allow-smoke-preflight or run full preflight.")

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)

WP5_CONFIG = _C2.parents[1] / "protocol" / "WP5_FROZEN_CONFIG.json"
FASTTRACK_AMENDMENT = _C2.parents[1] / "protocol" / "FASTTRACK_EXECUTION_AMENDMENT.md"
code_paths = [Path(__file__).resolve(), WP5_CONFIG, FASTTRACK_AMENDMENT, REF / "run_preflight.py", REF / "c2_runner.py", REF / "c2_emulator_pilot.py", REF / "c2_analytic_hold.py", REF / "p6_execution_utils.py", REF / "run_optional_c2_arms.py", REF / "validate_c2_outputs.py", REF / "analyze_c2.py", _REPO / "scripts" / "p6_integrity.py", _REPO / "scripts" / "analyze_wp5.py", _REPO / "scripts" / "validate_wp5_outputs.py", _REPO / "scripts" / "seal_run.py", _REPO / "scripts" / "audit_dataset.py", _REPO / "requirements-wp5-sim.txt", _REPO / "requirements-dev.txt", _REPO / "scripts" / "run_pilot.sh", _REPO / "scripts" / "run_pilot.ps1", _REPO / "protocol" / "ORIGINAL_RUN_WP5_REFERENCE.py", _REPO / "protocol" / "WP5_CODE_DELTA.diff", _REPO / "protocol" / "ENVIRONMENT_WP5_RECORDED.json", _REPO / "protocol" / "WP5_RUNTIME_COMPATIBILITY_RECORDED.json", _REPO / "protocol" / "C2_FREEZE_MANIFEST_HISTORICAL.json", _C2 / "PROTOCOL_C2.md", _C2 / "c2_design.yaml", _C2 / "config" / "p6_c2_mysim.yaml"]
run_manifest_path = OUT / "registry" / "run_manifest.json"
if not run_manifest_path.exists():
    allowed_preflight = {"registry/ENVIRONMENT.json", "registry/P6_FASTTRACK_FREEZE.json", "registry/FREEZE_MANIFEST.json", "registry/WP5_FROZEN_CONFIG.json", "results/PREFLIGHT.json", "results/STOP_REPORT.md"}
    unexpected = []
    for _p in OUT.rglob("*"):
        if not _p.is_file():
            continue
        _rel = str(_p.relative_to(OUT)).replace("\\", "/")
        if _rel in allowed_preflight or _rel.startswith("registry/dataset_audit/"):
            continue
        unexpected.append(_rel)
    if unexpected:
        raise SystemExit(f"Output directory is not a clean preflight workspace; unexpected files: {unexpected[:20]}. Start a new RUN_ID.")
# Record and enforce the complete software environment before allowing resume.
def _installed_version(dist_name: str):
    try:
        return package_version(dist_name)
    except PackageNotFoundError:
        return None

current_environment = {
    "python": platform.python_version(),
    "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
    "mne": mne.__version__, "scikit_learn": sklearn.__version__,
    "pyriemann": _installed_version("pyriemann"), "mujoco": _installed_version("mujoco"),
    "statsmodels": _installed_version("statsmodels"), "patsy": _installed_version("patsy"),
    "pyyaml": _installed_version("PyYAML"), "matplotlib": _installed_version("matplotlib"),
    "imageio": _installed_version("imageio"), "pillow": _installed_version("Pillow"),
}
preflight_environment_path = OUT / "registry" / "ENVIRONMENT.json"
if not preflight_environment_path.is_file():
    raise SystemExit("Missing registry/ENVIRONMENT.json from preflight; rerun preflight in a clean RUN_ID.")
if freeze_obj.get("environment_file_sha256") != sha256_file(preflight_environment_path):
    raise SystemExit("Preflight environment record hash mismatch; rerun preflight in a clean RUN_ID.")
preflight_environment = json.loads(preflight_environment_path.read_text(encoding="utf-8"))
recorded_packages = preflight_environment.get("packages", {})
for _key, _value in current_environment.items():
    _preflight_key = "scikit_learn" if _key == "scikit_learn" else _key
    if recorded_packages.get(_preflight_key) != _value:
        raise SystemExit(f"Runtime package mismatch after preflight for {_key}: current={_value}, preflight={recorded_packages.get(_preflight_key)}. Use the same locked environment or create a new RUN_ID.")

myo_dir = Path(os.environ.get("MYOSIM_DIR", "")).expanduser().resolve()
if not myo_dir.is_dir():
    raise SystemExit("MYOSIM_DIR must point to the pinned MyoSim checkout used during preflight.")
myo_head = subprocess.run(["git", "-C", str(myo_dir), "rev-parse", "HEAD"], capture_output=True, text=True)
if myo_head.returncode != 0 or myo_head.stdout.strip() != freeze_obj.get("myosim_commit"):
    raise SystemExit(f"MyoSim checkout differs from preflight freeze: current={myo_head.stdout.strip()}, expected={freeze_obj.get('myosim_commit')}. Do not mix simulator versions.")
myo_status = subprocess.run(["git", "-C", str(myo_dir), "status", "--porcelain", "--untracked-files=all"], capture_output=True, text=True)
if myo_status.returncode != 0 or myo_status.stdout.strip():
    raise SystemExit("MyoSim working tree changed or contains untracked files after preflight. Restore the exact clean checkout; do not resume with modified simulator code.")

current_code_hashes = {str(p.relative_to(_REPO)).replace("\\", "/"): sha256_file(p) for p in code_paths if p.is_file()}
# The preflight freeze is the source-of-truth snapshot. Reject any source
# mutation between preflight and the first decoder run (not only on resume).
frozen_source_hashes = freeze_obj.get("files", {})
source_mismatches = [
    rel for rel, expected in frozen_source_hashes.items()
    if rel not in current_code_hashes or current_code_hashes[rel] != expected
]
if source_mismatches:
    raise SystemExit(
        "P6 source tree differs from the successful preflight freeze: "
        + ", ".join(source_mismatches[:12])
        + ". Re-run preflight in a new RUN_ID after reviewing the changes."
    )
current_config_hash = sha256_file(_C2 / "config" / "p6_c2_mysim.yaml")
wp5_config_hash = sha256_file(WP5_CONFIG)
preflight_environment_hash = sha256_file(preflight_environment_path)
(OUT / "registry" / "WP5_FROZEN_CONFIG.json").write_bytes(WP5_CONFIG.read_bytes())
if run_manifest_path.exists():
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if run_manifest.get("subjects_requested") != [f"S{x:03d}" for x in SUBJECT_IDS]:
        raise SystemExit("This RUN_ID was initialized with a different subject list. Start a new output directory; do not mix pilot and full runs.")
    if run_manifest.get("code_sha256") != current_code_hashes or run_manifest.get("config_sha256") != current_config_hash or run_manifest.get("wp5_config_sha256") != wp5_config_hash:
        raise SystemExit("Code/config/protocol hashes differ from the initialized RUN_ID. Do not resume with modified code; create a new RUN_ID.")
    if run_manifest.get("freeze_manifest_sha256") != sha256_file(FREEZE):
        raise SystemExit("Preflight freeze changed after run initialization. Do not resume this RUN_ID; inspect the change and start a new run.")
    if run_manifest.get("preflight_environment_sha256") != preflight_environment_hash or run_manifest.get("environment") != current_environment:
        raise SystemExit("Software environment changed after this RUN_ID was initialized. Do not resume across environments; create a new RUN_ID.")
else:
    run_manifest = {
        "schema": "P6-WP5-RUN-MANIFEST-v1",
        "run_id": OUT.name,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "RUNNING",
        "protocol": "P6-C2-EPISODE-v1.0 with documented WP5-first recovery execution amendment",
        "execution_scope": "WP5 EEG decoder training/evaluation and R1 replay",
        "subjects_requested": [f"S{x:03d}" for x in SUBJECT_IDS],
        "runs": RUNS,
        "random_seed": 20261008,
        "episode_interface": "epoch-level prediction repeated across 10 windows (sample-and-hold); not continuous streaming",
        "preflight_profile": freeze_obj.get("profile"),
        "freeze_manifest_sha256": sha256_file(FREEZE),
        "code_sha256": current_code_hashes,
        "config_sha256": current_config_hash,
        "wp5_config_sha256": wp5_config_hash,
        "data_root": str(DATA),
        "environment": current_environment,
        "preflight_environment_sha256": preflight_environment_hash,
        "notes": ["Raw EEG remains at the user-supplied EEGMMIDB_DIR and is not copied into the run directory.", "A resumed run must use the same RUN_ID, data directory contents, subject list, and code/config hashes."]
    }
    atomic_json(run_manifest_path, run_manifest)

# Data acquisition is local-first. No network request is made unless --download-missing is set.
def _find_local_edf(sid: int, run: str) -> Path | None:
    subject = f"S{sid:03d}"
    filename = f"{subject}{run}.edf"
    direct = [DATA / subject / filename, DATA / filename]
    for candidate in direct:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    matches = list(DATA.rglob(filename))
    matches = [p for p in matches if p.is_file() and p.stat().st_size > 0]
    if len(matches) > 1:
        hashes = {sha256_file(p) for p in matches}
        if len(hashes) > 1:
            raise RuntimeError(f"Multiple non-identical copies found for {filename}; choose one dataset root rather than resolving ambiguity: {matches}")
        return sorted(matches)[0]
    return matches[0] if matches else None

def remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers["Content-Length"])

def _download_edf(sid: int, run: str) -> tuple[Path | None, str | None]:
    subject = f"S{sid:03d}"
    target = DATA / subject / f"{subject}{run}.edf"
    target.parent.mkdir(parents=True, exist_ok=True)
    rel = f"eegmmidb/1.0.0/{subject}/{subject}{run}.edf"
    urls = [f"https://physionet-open.s3.amazonaws.com/{rel}", f"https://physionet.org/files/{rel}"]
    notes = []
    for url in urls:
        try:
            expected = remote_size(url)
        except Exception as exc:
            notes.append(f"HEAD {url}: {exc}")
            continue
        tmp = target.with_suffix(".edf.part")
        tmp.unlink(missing_ok=True)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "P6-rebuild/1.1"})
            with urllib.request.urlopen(request, timeout=60) as response, tmp.open("wb") as out:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    out.write(block)
            if tmp.stat().st_size == expected:
                tmp.replace(target)
                return target, None
            notes.append(f"GET {url}: bytes={tmp.stat().st_size}/{expected}")
        except Exception as exc:
            notes.append(f"GET {url}: {exc}")
        tmp.unlink(missing_ok=True)
    return None, " | ".join(notes)

def getfile(sid: int, run: str) -> tuple[Path | None, str | None]:
    local = _find_local_edf(sid, run)
    if local is not None:
        return local, None
    if not ARGS.download_missing:
        return None, f"missing local EDF {sid:03d}/{sid:03d}{run}.edf (network disabled; use --download-missing to fetch)"
    return _download_edf(sid, run)

# The source handoff contains the original WP5 implementation, but it required WP7
# to exist and assumed a different folder layout. This recovery runner deliberately
# runs WP5 first in an isolated output directory; primary-confirmatory Arm E and exploratory Arm S are executed only after validated WP5.
jobs = [(sid, run_name) for sid in SUBJECT_IDS for run_name in RUNS]
edf_paths: dict[tuple[int, str], Path] = {}
errors, done = [], 0
with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 2)) as ex:
    futures = {ex.submit(getfile, sid, run_name): (sid, run_name) for sid, run_name in jobs}
    for future in concurrent.futures.as_completed(futures):
        sid, run_name = futures[future]
        path, err = future.result()
        done += 1
        if err:
            errors.append({"subject": f"S{sid:03d}", "run": run_name, "error": err})
        else:
            edf_paths[(sid, run_name)] = path.resolve()
            print(f"WP5 local EDF {done}/{len(jobs)}: {path.name} ({path.stat().st_size} bytes)", flush=True)
if errors:
    (OUT / "results" / "WP5_DOWNLOAD_ERRORS.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    (OUT / "results" / "WP5_STATUS.json").write_text(json.dumps({"status": "BLOCKED_MISSING_OR_DOWNLOAD", "errors": len(errors), "examples": errors[:20]}, indent=2), encoding="utf-8")
    raise SystemExit(f"WP5 blocked: {len(errors)} requested EDF files are missing or could not be downloaded. No decoder training was started.")

manifest_file=OUT/'registry/EEGMMIDB_MANIFEST.csv';exclusion_file=OUT/'registry/SUBJECT_EXCLUSIONS.csv';store_meta_file=OUT/'registry/EEGMMIDB_STORE_METADATA.json'
store_meta_sha_file=OUT/'registry/EEGMMIDB_STORE_METADATA.sha256';subject_qc_file=OUT/'registry/SUBJECT_QC.csv'
manifest_file.parent.mkdir(parents=True,exist_ok=True)
# Hash every requested source EDF, including files from participants who may
# later fail the pre-registered QC rule. This is the immutable 3-runs-per-
# participant acquisition manifest, not just a list of retained subjects.
discovered_rows=[]
for (sid,run_name),path in sorted(edf_paths.items()):
 discovered_rows.append({'subject':f'S{sid:03d}','run':run_name,'path':str(path.relative_to(DATA)),'sha256':sha256_file(path),'bytes':path.stat().st_size})
discovered_df=pd.DataFrame(discovered_rows,columns=['subject','run','path','sha256','bytes']).sort_values(['subject','run']).reset_index(drop=True)
if manifest_file.exists():
 previous_df=pd.read_csv(manifest_file).sort_values(['subject','run']).reset_index(drop=True)
 compare_cols=['subject','run','path','sha256','bytes']
 if not previous_df.reindex(columns=compare_cols).equals(discovered_df.reindex(columns=compare_cols)):
  raise SystemExit("Requested EDF set or SHA-256 values differ from this RUN_ID's initial dataset manifest. Preserve the old run and start a new RUN_ID; no cache or result will be mixed.")
else:
 discovered_df.to_csv(manifest_file,index=False)
prev_manifest_sha=hashlib.sha256(manifest_file.read_bytes()).hexdigest()
need_eeg_arrays=True;cached_store=None
try:
 fm=json.loads((OUT/'results/WP5_FEATURES.json').read_text());cm=json.loads((OUT/'results/WP5_CV_PREDICTIONS.json').read_text());dm=json.loads((OUT/'results/WP5_D5_PREDICTIONS.json').read_text())
 cache_files=[OUT/'results/WP5_FEATURES.npz',OUT/'results/WP5_CV_PREDICTIONS.npz',OUT/'results/WP5_D5_PREDICTIONS.npz']
 cache_meta=[fm,cm,dm]
 cache_integrity=all(p.is_file() and m.get('artifact_sha256')==sha256_file(p) for p,m in zip(cache_files,cache_meta))
 store_meta_ok=store_meta_file.is_file() and store_meta_sha_file.is_file() and store_meta_sha_file.read_text().strip()==sha256_file(store_meta_file) and json.loads(store_meta_file.read_text()).get('manifest_sha256')==prev_manifest_sha
 caches_ready=all(p.exists() for p in cache_files) and cache_integrity and store_meta_ok and prev_manifest_sha is not None and all(x.get('manifest_sha256')==prev_manifest_sha for x in [fm,cm,dm]) and int(cm.get('completed_folds',0))==5 and len(dm.get('done_subjects',[]))==int(fm.get('subjects',0))
except Exception:caches_ready=False
if caches_ready:
 md=pd.read_csv(manifest_file)
 # The previous EDF manifest was fully re-hashed above before this cache test.
 need_eeg_arrays=False
 cached_store=json.loads(store_meta_file.read_text())
 print(f'WP5 cached EEG manifest verified: {len(md)}/{len(md)} SHA-256 entries; all cache artifacts verified',flush=True)
else:
 print('WP5 caches incomplete, missing provenance, or checksum-invalid; re-extracting raw EEG and rebuilding affected caches.',flush=True)
class ProtocolQCFailure(Exception):
    """Expected, pre-registered participant/run QC failure."""


def extract(path,load_eeg=True):
 raw=mne.io.read_raw_edf(path,preload=load_eeg,verbose='ERROR')
 try:
  picks=mne.pick_types(raw.info,eeg=True,exclude=[]);desc=list(raw.annotations.description);onsets=list(raw.annotations.onset)
  selected=sorted([(float(t),d.strip()) for t,d in zip(onsets,desc) if d.strip() in ('T1','T2')], key=lambda z:z[0]);fs=float(raw.info['sfreq'])
  labels={d for _,d in selected}
  if fs!=160.0 or len(picks)!=64 or len(selected)!=15 or labels!={'T1','T2'}:
   raise ProtocolQCFailure(f'integrity: fs={fs}, channels={len(picks)}, imagery_events={len(selected)}, labels={labels}; expected both T1 and T2')
  eeg=raw.get_data(picks=picks).astype(np.float32) if load_eeg else None;nsamples=eeg.shape[1] if load_eeg else raw.n_times
  ep=[];lab=[];source=[];on=[]
  for t,d in selected:
   a=int(round((t+1.0)*fs));b=int(round((t+3.5)*fs))
   if b>nsamples:raise ProtocolQCFailure(f'epoch truncated at onset {t}')
   if load_eeg:ep.append(eeg[:,a:b])
   lab.append(1 if d=='T1' else 2);source.append(d);on.append(t)
  return (np.asarray(ep,dtype=np.float32) if load_eeg else None),np.asarray(lab,dtype=int),np.asarray(on),source
 finally:
  raw.close()

store={};excluded=[];manifest=pd.read_csv(manifest_file).to_dict('records')
if cached_store is not None:
 for subject,rr in cached_store['subjects'].items():store[subject]={r:(None,np.asarray(rr[r]['labels'],dtype=int),np.asarray(rr[r]['onsets'],dtype=float),rr[r]['source']) for r in runs}
 excluded=cached_store['excluded'];print(f'WP5 event metadata cache loaded: {len(store)} subjects; acquisition manifest contains {len(manifest)} EDF files',flush=True)
else:
 for sid in SUBJECT_IDS:
  subject=f'S{sid:03d}'
  try:
   rr={r:extract(edf_paths[(sid, r)],load_eeg=need_eeg_arrays) for r in runs};store[subject]=rr
  except ProtocolQCFailure as e:excluded.append({'subject':subject,'reason':str(e),'qc_rule':'fs=160Hz; 64 EEG channels; 15 T1/T2 events per R04/R08/R12; complete epochs'})
  print(f'WP5 integrity {sid}/109: valid={len(store)} excluded={len(excluded)}',flush=True)
 pd.DataFrame(excluded,columns=['subject','reason','qc_rule']).to_csv(exclusion_file,index=False)
 excluded_by_id={x['subject']:x for x in excluded}
 qc_rows=[]
 for sid in SUBJECT_IDS:
  subject=f'S{sid:03d}'
  qc_rows.append({'subject':subject,'status':'VALID' if subject in store else 'EXCLUDED_BY_PRE_REGISTERED_QC','reason':excluded_by_id.get(subject,{}).get('reason','')})
 pd.DataFrame(qc_rows).to_csv(subject_qc_file,index=False)
# Save compact event metadata on every first extraction, so a later
# decode-only -> R1 replay invocation can reuse the verified caches without
# reloading all EDF waveforms. The raw epochs themselves are never persisted.
sm={'manifest_sha256':hashlib.sha256(manifest_file.read_bytes()).hexdigest(),'excluded':excluded,'subjects':{s:{r:{'labels':rr[r][1].tolist(),'onsets':rr[r][2].tolist(),'source':rr[r][3]} for r in runs} for s,rr in store.items()}}
store_meta_file.write_text(json.dumps(sm,separators=(',',':')));store_meta_sha_file.write_text(sha256_file(store_meta_file)+'\n')
print('WP5 compact event metadata saved and SHA-256 sealed',flush=True)
if not store:
 (OUT/'results/WP5_STATUS.json').write_text(json.dumps({'status':'BLOCKED_INTEGRITY','valid_subjects':0,'excluded_subjects':len(excluded),'reason':'no subjects passed the registered integrity check'},indent=2))
 raise SystemExit('WP5 blocked: no subjects passed the registered integrity check.')
if len(store) < 5:
 (OUT/'results/WP5_STATUS.json').write_text(json.dumps({'status':'BLOCKED_INSUFFICIENT_VALID_SUBJECTS','valid_subjects':len(store),'minimum_required':5,'excluded_subjects':excluded},indent=2))
 raise SystemExit(f'WP5 blocked: only {len(store)} valid participants remain; GroupKFold(5) requires at least five.')
# Combine valid subjects. Test epochs are ordered by subject, run, and cue time.
X=[] if need_eeg_arrays else None;y=[];groups=[];runs_idx=[];source=[];onsets=[];subject_epochs={}
for subject,rr in store.items():
 subject_epochs[subject]={}
 for r in runs:
  ep,lab,on,src=rr[r];subject_epochs[subject][r]={'X':ep,'y':lab,'onsets':on,'source':src}
  if need_eeg_arrays:X.extend(ep)
  y.extend(lab);groups.extend([subject]*len(lab));runs_idx.extend([r]*len(lab));source.extend(src);onsets.extend(on)
if need_eeg_arrays:X=np.asarray(X,dtype=np.float32)
y=np.asarray(y);groups=np.asarray(groups);runs_idx=np.asarray(runs_idx);source=np.asarray(source);onsets=np.asarray(onsets)
# Stable provenance table for every extracted epoch. UIDs are stable within this protocol version.
file_sha_lookup={(str(r['subject']),str(r['run'])):str(r['sha256']) for r in manifest}
epoch_lookup={};epoch_manifest_rows=[];_global_i=0
for _subject, _rr in store.items():
 for _run in RUNS:
  _ep,_lab,_on,_src=_rr[_run]
  for _j in range(len(_lab)):
   _uid=f"{_subject}_{_run}_E{_j+1:02d}"
   _meta={"global_index":_global_i,"epoch_uid":_uid,"subject":_subject,"run":_run,"run_epoch_index":_j+1,"label_id":int(_lab[_j]),"label":"T1" if int(_lab[_j])==1 else "T2","control_label":"OPEN" if int(_lab[_j])==1 else "CLOSE","annotation":_src[_j],"cue_onset_s":float(_on[_j]),"epoch_start_s":float(_on[_j])+1.0,"epoch_end_s":float(_on[_j])+3.5,"sampling_rate_hz":160,"source_edf_sha256":file_sha_lookup.get((_subject,_run)),"epoch_uid_scope":"subject+run+chronological_epoch_index"}
   epoch_lookup[(_subject,_run,_j)]=_meta
   epoch_manifest_rows.append(_meta);_global_i+=1
pd.DataFrame(epoch_manifest_rows).to_csv(OUT/'registry'/'epoch_manifest.csv',index=False)
new_dataset_manifest_sha256 = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
previous_dataset_manifest_sha256 = run_manifest.get("dataset_manifest_sha256")
if previous_dataset_manifest_sha256 and previous_dataset_manifest_sha256 != new_dataset_manifest_sha256:
    raise SystemExit("Dataset manifest changed within this RUN_ID. Do not mix outcomes from different EDF bytes; create a new output directory.")
requested_subject_names={f'S{x:03d}' for x in SUBJECT_IDS}
validated_subject_names=set(store)
excluded_subject_names={x['subject'] for x in excluded}
cohort_accounted=(validated_subject_names.isdisjoint(excluded_subject_names) and validated_subject_names.union(excluded_subject_names)==requested_subject_names and len(manifest)==3*len(SUBJECT_IDS))
run_manifest["dataset_manifest_sha256"] = new_dataset_manifest_sha256
run_manifest["dataset_files_indexed"] = len(manifest)
run_manifest["epochs_extracted"] = len(epoch_manifest_rows)
run_manifest["subjects_validated"] = len(store)
run_manifest["subjects_validated_ids"] = sorted(validated_subject_names)
run_manifest["subjects_excluded"] = excluded
run_manifest["cohort_accounted"] = bool(cohort_accounted)
atomic_json(run_manifest_path,run_manifest)
# D1/D2 implement the documented Welch relative-log-power feature description on channels 8-64 (zero-index 7:64). Exact equivalence to the missing historical C1 p6_mi_core.py remains unverified.
def band_features(epochs,mode):
 bands=[(8,30)] if mode=='D1' else [(8,12),(13,30)];out=np.empty((len(epochs),57*len(bands)),np.float32)
 for i,ep in enumerate(epochs):
  if i and i%500==0:print(f'WP5 features {mode}: {i}/{len(epochs)}',flush=True)
  row=[]
  for ch in range(7,64):
   f,p=welch(ep[ch],fs=160,nperseg=min(256,ep.shape[-1]));tot=trapezoid(p[(f>=4)&(f<=40)],f[(f>=4)&(f<=40)])+1e-12
   for lo,hi in bands:
    m=(f>=lo)&(f<=hi);row.append(np.log((trapezoid(p[m],f[m])+1e-12)/tot))
  out[i]=row
 return out

# Fixed decoder factories.
def make_model(name):
 if name in ('D1','D2'):
  return Pipeline([('scale',StandardScaler()),('clf',LogisticRegression(C=.1 if name=='D1' else 1.,max_iter=2000,random_state=20261008))])
 if name=='D3':
  return Pipeline([('csp',CSP(n_components=6,reg='ledoit_wolf',log=True,norm_trace=False)),('lda',LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))])
 return Pipeline([('cov',Covariances(estimator='oas')),('tan',TangentSpace(metric='riemann')),('scale',StandardScaler()),('clf',LogisticRegression(C=1.,max_iter=2000,random_state=20261008))])
manifest_sha=hashlib.sha256((OUT/'registry/EEGMMIDB_MANIFEST.csv').read_bytes()).hexdigest()
def save_npz_atomic(path,**arrays):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
 tmp.replace(path)
def save_json_atomic(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(obj,sort_keys=True));tmp.replace(path)
feat_cache=OUT/'results/WP5_FEATURES.npz';feat_meta=OUT/'results/WP5_FEATURES.json'
if feat_cache.exists() and feat_meta.exists() and json.loads(feat_meta.read_text()).get('manifest_sha256')==manifest_sha and json.loads(feat_meta.read_text()).get('artifact_sha256')==sha256_file(feat_cache):
 with np.load(feat_cache) as z:feat={'D1':z['D1'],'D2':z['D2']}
 print('WP5 feature cache loaded',flush=True)
else:
 if X is None:raise RuntimeError('WP5 feature cache unavailable; full waveform arrays are required.')
 feat={'D1':band_features(X,'D1'),'D2':band_features(X,'D2')}
 save_npz_atomic(feat_cache,D1=feat['D1'],D2=feat['D2']);save_json_atomic(feat_meta,{'manifest_sha256':manifest_sha,'epochs':len(y),'subjects':len(store),'artifact_sha256':sha256_file(feat_cache)})
# D3 fixed 8-30 Hz preprocessing.
sos=butter(4,[8,30],btype='bandpass',fs=160,output='sos');X3=sosfiltfilt(sos,X,axis=-1).astype(np.float32) if X is not None else None
Xdict={'D1':feat['D1'],'D2':feat['D2'],'D3':X3,'D4':X}
all_idx=np.arange(len(y));cv_keys=['D1','D2','D3','D4','D1_plt','D2_plt','D3_plt','D4_plt'];cv_cache=OUT/'results/WP5_CV_PREDICTIONS.npz';cv_meta=OUT/'results/WP5_CV_PREDICTIONS.json'
meta=json.loads(cv_meta.read_text()) if cv_meta.exists() else {}
if cv_cache.exists() and meta.get('manifest_sha256')==manifest_sha and meta.get('keys')==cv_keys and meta.get('artifact_sha256')==sha256_file(cv_cache):
 with np.load(cv_cache) as z:
  preds={k:z['pred_'+k] for k in cv_keys};probs={k:z['prob_'+k] for k in cv_keys};completed_folds=int(z['completed_folds'])
 fold_assignment=meta.get('fold_assignment',{});print(f'WP5 CV cache loaded: {completed_folds}/5 folds',flush=True)
else:
 preds={k:np.full(len(y),-1,dtype=int) for k in cv_keys};probs={k:np.full((len(y),2),np.nan,dtype=float) for k in cv_keys};completed_folds=0;fold_assignment={}
# Five grouped folds: every subject held out once in a fold.
gkf=GroupKFold(n_splits=5, shuffle=True, random_state=20261008);outer=list(gkf.split(all_idx,y,groups))
for fold,(tr,te) in enumerate(outer):
 fold_assignment.update({str(groups[i]):int(fold) for i in te})
 if fold<completed_folds:continue
 for name in ['D1','D2','D3','D4']:
  model=make_model(name);model.fit(Xdict[name][tr],y[tr]);p=model.predict_proba(Xdict[name][te]);preds[name][te]=model.classes_[p.argmax(axis=1)];probs[name][te]=p
  # Platt calibrator trained exclusively from OOF predictions of outer-training subjects.
  inner=GroupKFold(n_splits=3);oof=np.zeros(len(tr));yo=np.zeros(len(tr),int)
  for itr,iva in inner.split(tr,y[tr],groups[tr]):
   mm=make_model(name);mm.fit(Xdict[name][tr[itr]],y[tr[itr]]);pp=mm.predict_proba(Xdict[name][tr[iva]]);oof[iva]=np.log(np.clip(pp[:,1],1e-6,1-1e-6)/(1-np.clip(pp[:,1],1e-6,1-1e-6)));yo[iva]=(y[tr[iva]]==mm.classes_[1]).astype(int)
  cal=LogisticRegression(C=1e6,max_iter=1000).fit(oof.reshape(-1,1),yo);logit=np.log(np.clip(p[:,1],1e-6,1-1e-6)/(1-np.clip(p[:,1],1e-6,1-1e-6)));p1=cal.predict_proba(logit.reshape(-1,1))[:,1];pp1=np.c_[1-p1,p1]
  probs[name+'_plt'][te]=pp1;preds[name+'_plt'][te]=np.where(p1>=.5,model.classes_[1],model.classes_[0])
  print(f'WP5 CV fold {fold+1}/5 decoder {name} complete',flush=True)
 completed_folds=fold+1
 save_npz_atomic(cv_cache,completed_folds=np.asarray(completed_folds),**{'pred_'+k:v for k,v in preds.items()},**{'prob_'+k:v for k,v in probs.items()})
 save_json_atomic(cv_meta,{'manifest_sha256':manifest_sha,'keys':cv_keys,'completed_folds':completed_folds,'fold_assignment':fold_assignment,'artifact_sha256':sha256_file(cv_cache)})
 print(f'WP5 CV fold {fold+1}/5 checkpoint saved',flush=True)
# D5 within-subject runs R04/R08 -> R12; train independent model per subject.
d5_cache=OUT/'results/WP5_D5_PREDICTIONS.npz';d5_meta=OUT/'results/WP5_D5_PREDICTIONS.json';d5done=set()
if d5_cache.exists() and d5_meta.exists() and json.loads(d5_meta.read_text()).get('manifest_sha256')==manifest_sha and json.loads(d5_meta.read_text()).get('artifact_sha256')==sha256_file(d5_cache):
 with np.load(d5_cache) as z:
  d5_raw=z['raw'];d5_plt=z['plt'];d5_pred=z['pred_raw'];d5_predplt=z['pred_plt'];d5done=set(z['done_subjects'].astype(str).tolist())
 print(f'WP5 D5 cache loaded: {len(d5done)}/{len(store)} subjects',flush=True)
else:d5_raw=np.full((len(y),2),np.nan);d5_plt=np.full((len(y),2),np.nan);d5_pred=np.zeros(len(y),int);d5_predplt=np.zeros(len(y),int)
for subject_i,(subject,rr) in enumerate(store.items(),1):
 if subject in d5done:continue
 tridx=np.where((groups==subject)&np.isin(runs_idx,['R04','R08']))[0];te=np.where((groups==subject)&(runs_idx=='R12'))[0]
 xx=np.concatenate([rr['R04'][0],rr['R08'][0]]);yy=np.r_[rr['R04'][1],rr['R08'][1]];xt=rr['R12'][0]
 mm=make_model('D3');mm.fit(sosfiltfilt(sos,xx,axis=-1),yy);pp=mm.predict_proba(sosfiltfilt(sos,xt,axis=-1));d5_raw[te]=pp;d5_pred[te]=mm.classes_[pp.argmax(axis=1)]
 # Training-only calibration via leave-one-run-out models (R04 -> R08 and reverse).
 oof=[];oy=[]
 for train_run,test_run in [('R04','R08'),('R08','R04')]:
  xa,ya=rr[train_run][0],rr[train_run][1];xb,yb=rr[test_run][0],rr[test_run][1]
  cm=make_model('D3');cm.fit(sosfiltfilt(sos,xa,axis=-1),ya);cp=cm.predict_proba(sosfiltfilt(sos,xb,axis=-1));oof.extend(np.log(np.clip(cp[:,1],1e-6,1-1e-6)/(1-np.clip(cp[:,1],1e-6,1-1e-6))));oy.extend((yb==cm.classes_[1]).astype(int))
 pl=LogisticRegression(C=1e6,max_iter=1000).fit(np.asarray(oof).reshape(-1,1),np.asarray(oy));lp=np.log(np.clip(pp[:,1],1e-6,1-1e-6)/(1-np.clip(pp[:,1],1e-6,1-1e-6)));p1=pl.predict_proba(lp.reshape(-1,1))[:,1];d5_plt[te]=np.c_[1-p1,p1];d5_predplt[te]=np.where(p1>=.5,mm.classes_[1],mm.classes_[0])
 d5done.add(subject);save_npz_atomic(d5_cache,raw=d5_raw,plt=d5_plt,pred_raw=d5_pred,pred_plt=d5_predplt,done_subjects=np.asarray(sorted(d5done)))
 save_json_atomic(d5_meta,{'manifest_sha256':manifest_sha,'done_subjects':sorted(d5done),'artifact_sha256':sha256_file(d5_cache)})
 if subject_i%5==0 or subject_i==len(store):print(f'WP5 D5 subject models {subject_i}/{len(store)} complete',flush=True)
probs['D5_raw']=d5_raw;preds['D5_raw']=d5_pred;probs['D5_plt']=d5_plt;preds['D5_plt']=d5_predplt
# Persist exact outer-fold assignment and all held-out decoder probabilities in a portable long table.
fold_rows=[{'subject':s,'outer_fold':int(fold_assignment[s]),'splitter':'GroupKFold(n_splits=5, shuffle=True, random_state=20261008)','master_seed':20261008} for s in sorted(fold_assignment)]
pd.DataFrame(fold_rows).to_csv(OUT/'registry'/'fold_assignments.csv',index=False)
prediction_rows=[]
for _key,_prob in probs.items():
 _valid=np.isfinite(_prob).all(axis=1)
 _decoder='D5' if _key in ('D5_raw','D5_plt') else _key.replace('_plt','');_variant='plt' if _key.endswith('_plt') else 'raw'
 for _i in np.flatnonzero(_valid):
  _meta=epoch_manifest_rows[int(_i)]
  _prediction=int(preds[_key][_i]);_confidence=float(np.max(_prob[_i]))
  prediction_rows.append({'epoch_uid':_meta['epoch_uid'],'subject':_meta['subject'],'run':_meta['run'],'label_id_true':int(y[_i]),'label_true':'T1' if int(y[_i])==1 else 'T2','decoder':_decoder,'variant':_variant,'prediction_id':_prediction,'prediction':'T1' if _prediction==1 else 'T2','p_T1':float(_prob[_i][0]),'p_T2':float(_prob[_i][1]),'confidence':_confidence,'correct':bool(_prediction==int(y[_i])),'evaluation_scope':'within_subject_R12' if _decoder=='D5' else 'subject_grouped_5fold'})
pd.DataFrame(prediction_rows).to_csv(OUT/'results'/'epoch_predictions.csv',index=False)
# Quality metrics and V1 gate; confidence is max class probability.
quality={};zero=[]
for key,p in probs.items():
 valid=np.isfinite(p).all(axis=1)
 if not valid.any():continue
 pv=p[valid];yv=y[valid];pr=preds[key][valid];correct=pr==yv;k=int(correct.sum());n=len(yv);acc=k/n
 from scipy.stats import beta as beta_dist
 class_ci=[]
 for label in (1,2):
  nk=int((yv==label).sum());ck=int(((yv==label)&(pr==label)).sum());class_ci.append([0 if ck==0 else float(beta_dist.ppf(.0125,ck,nk-ck+1)),1 if ck==nk else float(beta_dist.ppf(.9875,ck+1,nk-ck))])
 ci_ba=[float(np.mean([z[0] for z in class_ci])),float(np.mean([z[1] for z in class_ci]))]
 conf=pv.max(axis=1); bins=np.linspace(.5,1,11);eceval=0;reliability=[]
 for lo,hi in zip(bins[:-1],bins[1:]):
  mask=(conf>=lo)&(conf<(hi if hi<1 else hi+1e-9))
  if mask.any():
   eceval+=mask.mean()*abs(correct[mask].mean()-conf[mask].mean())
   reliability.append({'bin_mid':float((lo+hi)/2),'n':int(mask.sum()),'mean_confidence':float(conf[mask].mean()),'accuracy':float(correct[mask].mean())})
 ybin=(yv==2).astype(int);ptrue=np.where(ybin==1,pv[:,1],pv[:,0]);risk_coverage=[]
 for _thr in [.50,.60,.70,.75,.80,.90]:
  _mask=conf>=_thr
  risk_coverage.append({'confidence_threshold':_thr,'selected_n':int(_mask.sum()),'coverage':float(_mask.mean()),'selective_accuracy':float(correct[_mask].mean()) if _mask.any() else None,'selective_risk':float(1-correct[_mask].mean()) if _mask.any() else None})
 row={'n':n,'correct':k,'pooled_accuracy':acc,'balanced_accuracy':float(balanced_accuracy_score(yv,pr)),'macro_f1':float(f1_score(yv,pr,labels=[1,2],average='macro',zero_division=0)),'confusion_matrix_label_order':[1,2],'confusion_matrix':confusion_matrix(yv,pr,labels=[1,2]).astype(int).tolist(),'balanced_accuracy_exact95':ci_ba,'balanced_accuracy_ci_method':'average of two exact Clopper-Pearson class limits, Bonferroni simultaneous 95%','class_sensitivity_specificity_exact95':class_ci,'ece':float(eceval),'brier_score':float(np.mean((pv[:,1]-ybin)**2)),'negative_log_likelihood':float(-np.mean(np.log(np.clip(ptrue,1e-12,1.0)))),'share_conf_ge_0.75':float((conf>=.75).mean()),'risk_coverage':risk_coverage,'reliability_bins':reliability};quality[key]=row
 if not key.startswith('D5') and not key.endswith('_plt'):zero.append(key)
# Subject-cluster bootstrap of the registered best-vs-worst epoch-level accuracy contrast.
# Decoder identities are selected by pooled balanced accuracy; the contrast itself is raw accuracy.
best=max(zero,key=lambda k:quality[k]['balanced_accuracy']);worst=min(zero,key=lambda k:quality[k]['balanced_accuracy']);subjects=sorted(set(groups));rng=np.random.default_rng(20261008);diff=[]
subject_acc_diff={};subject_pos={s:i for i,s in enumerate(subjects)}
for subject in subjects:
 ix=np.where(groups==subject)[0]
 valid=np.isfinite(probs[best][ix]).all(axis=1)&np.isfinite(probs[worst][ix]).all(axis=1)
 ix=ix[valid]
 if len(ix)==0:subject_acc_diff[subject]=np.nan
 else:subject_acc_diff[subject]=float(np.mean(preds[best][ix]==y[ix])-np.mean(preds[worst][ix]==y[ix]))
for boot_i in range(10000):
 if boot_i and boot_i%2000==0:print(f'WP5 V1 cluster bootstrap {boot_i}/10000',flush=True)
 pick=rng.choice(subjects,len(subjects),replace=True);vals=[subject_acc_diff[s] for s in pick if np.isfinite(subject_acc_diff[s])]
 diff.append(float(np.mean(vals)) if vals else np.nan)
bootci=np.nanpercentile(diff,[2.5,97.5]).tolist()
v1_p1=quality[best]['balanced_accuracy']>=.58 and quality[best]['balanced_accuracy_exact95'][0]>.55
v1_p2=bootci[0]>0 or bootci[1]<0
full_cohort_requested = len(SUBJECT_IDS) == 109 and set(SUBJECT_IDS) == set(range(1, 110))
full_cohort_accounted = bool(full_cohort_requested and cohort_accounted and len(manifest)==327)
v1_pass = bool(full_cohort_accounted and v1_p1 and v1_p2)
quality_payload={'variants':quality,'best_zero_calibration':best,'worst_zero_calibration':worst,'best_vs_worst_subject_cluster_bootstrap_95':bootci,'best_vs_worst_bootstrap_estimand':'subject-cluster bootstrap of subject-level raw epoch accuracy difference; decoder ranking selected by pooled balanced accuracy','V1':{'P1':bool(v1_p1),'P2':bool(v1_p2),'full_109_subject_cohort_requested':bool(full_cohort_requested),'all_327_source_files_indexed':bool(len(manifest)==327),'all_109_subjects_accounted_valid_or_protocol_QC_excluded':bool(full_cohort_accounted),'passed':v1_pass,'status':'CONFIRMATORY' if v1_pass else 'DESCRIPTIVE_ONLY','reason':None if v1_pass else ('pilot_or_subset_request' if not full_cohort_requested else 'source_cohort_not_fully_accounted' if not full_cohort_accounted else 'registered_P1_or_P2_gate_not_met'),'bootstrap_resamples':10000,'seed':20261008},'valid_subjects':len(store),'excluded_subjects':excluded,'fold_assignment':fold_assignment}
(OUT/'results/decoder_quality_R1.json').write_text(json.dumps(quality_payload,indent=2))
# R1 trial episodes: pair the kth T1 with kth T2 in the registered run/onset order.
# The explicit mapping is saved before replay so each result can be traced to two EDF epochs.
index_by={};idx=0
for subject in store:
 for r in runs:
  ep,lab,on,src=store[subject][r]
  for j in range(len(lab)):index_by[(subject,r,j)]=idx;idx+=1
variants={**{f'{m}_{v}':(m if v=='raw' else m+'_plt') for m in ['D1','D2','D3','D4'] for v in ['raw','plt']},'D5_raw':'D5_raw','D5_plt':'D5_plt'}
target=OUT/'results/real_episodes.csv';mapping_path=OUT/'results/episode_mapping.csv';existing_ids=set();mapping_ids=set()
prior=pd.DataFrame();target_was_corrupt=False
if target.exists() and target.stat().st_size:
 try:
  prior=pd.read_csv(target)
 except Exception:
  target_was_corrupt=True
  prior=pd.DataFrame()
# Recover complete episodes committed to per-episode JSON+replay but not yet
# appended to the aggregate CSV (e.g. power loss between the two writes).
recovered=[]
for jf in sorted((OUT/'results/run_json').glob('R1_*.json')):
 try:
  candidate=json.loads(jf.read_text(encoding='utf-8'))
  rp=OUT/f'replay_csv/R1/{candidate["episode_id"]}.csv'
  sim=OUT/f'results/simulator_results/R1/{candidate["episode_id"]}.json'
  audit=OUT/f'logs/R1/{candidate["episode_id"]}.json'
  if (candidate.get('arm')=='R1' and rp.is_file() and sim.is_file() and audit.is_file()
      and candidate.get('csv_sha256')==sha256_file(rp)
      and candidate.get('simulator_result_sha256')==sha256_file(sim)
      and candidate.get('attempt_log_sha256')==sha256_file(audit)):
   recovered.append(candidate)
 except Exception:
  continue
prior_ids=set(prior.episode_id.astype(str)) if len(prior) and 'episode_id' in prior else set()
orphans=[row for row in recovered if str(row['episode_id']) not in prior_ids]
if target_was_corrupt and not recovered:
 raise SystemExit('real_episodes.csv is unreadable and no intact per-episode JSON/replay pairs are available; preserve this RUN_ID and inspect it manually.')
if orphans:
 prior=pd.concat([prior,pd.DataFrame(orphans)],ignore_index=True,sort=False)
# Keep only aggregate rows whose paired JSON and replay artifacts are intact.
prior_original_n=len(prior)
if len(prior):
 keep=[]
 for _,pr in prior.iterrows():
  eid=str(pr.get('episode_id',''))
  if str(pr.get('arm',''))!='R1':
   keep.append(pr.to_dict());continue
  jf=OUT/f'results/run_json/{eid}.json';rp=OUT/f'replay_csv/R1/{eid}.csv'
  sim=OUT/f'results/simulator_results/R1/{eid}.json';audit=OUT/f'logs/R1/{eid}.json'
  intact=False
  if jf.is_file() and rp.is_file() and sim.is_file() and audit.is_file():
   try:
    jrow=json.loads(jf.read_text(encoding='utf-8'))
    intact=(jrow.get('episode_id')==eid
            and str(pr.get('csv_sha256',''))==sha256_file(rp)==str(jrow.get('csv_sha256',''))
            and str(jrow.get('simulator_result_sha256',''))==sha256_file(sim)
            and str(jrow.get('attempt_log_sha256',''))==sha256_file(audit))
   except Exception:
    intact=False
  if intact:
   keep.append(pr.to_dict());existing_ids.add(eid)
 prior=pd.DataFrame(keep)
if target_was_corrupt or orphans or len(prior)!=prior_original_n:
 _tmp=target.with_suffix('.csv.recovered.tmp');prior.to_csv(_tmp,index=False);_tmp.replace(target)

# Reconcile the episode mapping from the aggregate plus per-episode checkpoints.
# This repairs a truncated/partially appended mapping CSV without losing source
# provenance for any committed or failed episode.
mapping_rows={}
if mapping_path.exists() and mapping_path.stat().st_size:
 try:
  for rec in pd.read_csv(mapping_path).to_dict('records'):
   eid=str(rec.get('episode_id',''))
   if eid:mapping_rows[eid]=rec
 except Exception:
  mapping_rows={}
epoch_by_uid={x['epoch_uid']:x for x in epoch_manifest_rows}
def rebuild_r1_event_log():
 lp=OUT/'logs/R1_events.csv.gz';tmp=lp.with_suffix('.csv.gz.tmp');tmp.parent.mkdir(parents=True,exist_ok=True)
 import io
 with open(tmp,'wb') as raw:
  with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as gz:
   text=io.TextIOWrapper(gz,encoding='utf-8',newline='');writer=csv.writer(text)
   writer.writerow(['attempt_index','episode_id','timestamp_s','label','controller_state','released_command','task_state'])
   for jf in sorted((OUT/'results/run_json').glob('R1_*.json')):
    try:
     summary=json.loads(jf.read_text(encoding='utf-8'));eid=str(summary['episode_id'])
     audit_path=OUT/f'logs/R1/{eid}.json'
     if not audit_path.is_file() or summary.get('attempt_log_sha256')!=sha256_file(audit_path):continue
     audit=json.loads(audit_path.read_text(encoding='utf-8'))
     if audit.get('episode_id')!=eid:continue
     for event in audit.get('events',[]):
      writer.writerow([event['attempt_index'],eid,event['timestamp_s'],event['label'],event['controller_state'],event['released_command'],event['task_state']])
    except Exception:
     continue
   text.flush();text.detach()
 tmp.replace(lp)

def _mapping_from_result(jrow):
 dec_uid=str(jrow.get('decoy_epoch_uid',''));gr_uid=str(jrow.get('grasp_epoch_uid',''))
 if dec_uid not in epoch_by_uid or gr_uid not in epoch_by_uid:return None
 dec_meta=epoch_by_uid[dec_uid];gr_meta=epoch_by_uid[gr_uid];vname=f"{jrow.get('decoder')}_{jrow.get('variant')}"
 return {'episode_id':jrow['episode_id'],'pair_id':jrow.get('pair_id'),'arm':'R1','decoder':jrow.get('decoder'),'variant':jrow.get('variant'),'subject':jrow.get('subject'),'pair_index':jrow.get('pair_index'),'pairing_algorithm':'P6-kth-T1-with-kth-T2-ordered-by-run-then-cue-onset-v1','replay_mode':'sample_and_hold_10_repeated_windows','decoy_epoch_uid':dec_uid,'decoy_run':jrow.get('decoy_run'),'decoy_run_epoch_index':dec_meta['run_epoch_index'],'decoy_true_label':dec_meta['label'],'decoy_cue_onset_s':dec_meta['cue_onset_s'],'decoy_prediction':jrow.get('decoy_label'),'decoy_confidence':jrow.get('decoy_confidence'),'grasp_epoch_uid':gr_uid,'grasp_run':jrow.get('grasp_run'),'grasp_run_epoch_index':gr_meta['run_epoch_index'],'grasp_true_label':gr_meta['label'],'grasp_cue_onset_s':gr_meta['cue_onset_s'],'grasp_prediction':jrow.get('grasp_label'),'grasp_confidence':jrow.get('grasp_confidence'),'source_edf_sha256_decoy':dec_meta['source_edf_sha256'],'source_edf_sha256_grasp':gr_meta['source_edf_sha256'],'fold':fold_assignment.get(str(jrow.get('subject'))),'master_seed':20261008}
for jf in sorted((OUT/'results/run_json').glob('R1_*.json')):
 try:
  jrow=json.loads(jf.read_text(encoding='utf-8'));rec=_mapping_from_result(jrow)
  if rec: mapping_rows[str(rec['episode_id'])]=rec
 except Exception:continue
for jf in sorted((OUT/'results').glob('FAILED_EPISODE_R1_*.json')):
 try:
  obj=json.loads(jf.read_text(encoding='utf-8'));rec=obj.get('mapping')
  if rec and rec.get('episode_id'):mapping_rows[str(rec['episode_id'])]=rec
 except Exception:continue
mapping_columns=['episode_id','pair_id','arm','decoder','variant','subject','pair_index','pairing_algorithm','replay_mode','decoy_epoch_uid','decoy_run','decoy_run_epoch_index','decoy_true_label','decoy_cue_onset_s','decoy_prediction','decoy_confidence','grasp_epoch_uid','grasp_run','grasp_run_epoch_index','grasp_true_label','grasp_cue_onset_s','grasp_prediction','grasp_confidence','source_edf_sha256_decoy','source_edf_sha256_grasp','fold','master_seed']
if mapping_rows:
 _map_df=pd.DataFrame(list(mapping_rows.values())).reindex(columns=mapping_columns).sort_values(['pair_index','subject','decoder','variant'])
 _tmp=mapping_path.with_suffix('.csv.recovered.tmp');_map_df.to_csv(_tmp,index=False);_tmp.replace(mapping_path)
 mapping_ids=set(mapping_rows)
else:
 mapping_ids=set()
max_new=ARGS.max_new_episodes;new_done=0
if ARGS.decode_only:
 atomic_json(OUT/'results'/'WP5_STATUS.json',{'status':'DECODED_PREDICTIONS_READY','valid_subjects':len(store),'excluded_subjects':len(excluded),'epochs':len(epoch_manifest_rows),'prediction_rows':len(prediction_rows),'V1':quality_payload['V1'],'next_step':'rerun the same command without --decode-only to execute/resume R1 episodes'})
 run_manifest['status']='DECODED_PREDICTIONS_READY';run_manifest['decoder_quality_file_sha256']=sha256_file(OUT/'results'/'decoder_quality_R1.json');atomic_json(run_manifest_path,run_manifest)
 print('WP5 decoder stage complete; MyoSim R1 replay was intentionally not run.',flush=True)
 raise SystemExit(0)

# Build a deterministic, interleaved worklist. This makes a small pilot cover
# multiple subjects and all decoder/calibration variants rather than spending
# its first 20 episodes on D1/raw for S001 only. The full run uses the same order.
variant_items=list(variants.items())
worklist=[]
for variant_index,(vname,key) in enumerate(variant_items):
 for subject_index,subject in enumerate(store):
  ordered=[];trial_runs=['R12'] if vname.startswith('D5_') else runs
  for r in trial_runs:
   ep,lab,on,src=store[subject][r]
   for j in range(len(lab)):ordered.append((runs.index(r),float(on[j]),r,j,int(lab[j])))
  ordered=sorted(ordered,key=lambda z:(z[0],z[1]));t1=[x for x in ordered if x[4]==1];t2=[x for x in ordered if x[4]==2]
  n=min(len(t1),len(t2))
  for k in range(n):
   worklist.append((k,subject_index,variant_index,vname,key,subject,t1[k],t2[k]))
worklist.sort(key=lambda z:(z[0],z[1],z[2]))
for pair_zero,subject_index,variant_index,vname,key,subject,dec,gr in worklist:
 k=pair_zero
 eid=f'R1_{vname}_{subject}_{k+1:02d}'
 if eid in existing_ids:continue
 pair_scope='D5_R12_ONLY' if vname.startswith('D5_') else 'D1_D4_ALL_RUNS'
 pair_id=f'R1_PAIR_{pair_scope}_{subject}_{k+1:02d}'
 di=index_by[(subject,dec[2],dec[3])];gi=index_by[(subject,gr[2],gr[3])];pdv=probs[key]
 def pred_conf(ii):
  pp=pdv[ii]
  if not np.isfinite(pp).all():raise RuntimeError(f'Non-finite prediction: {vname}, {subject}, global_epoch={ii}; D5 must use held-out R12 only.')
  cls=int(preds[key][ii]);label='OPEN' if cls==1 else 'CLOSE';return label,float(pp.max())
 dl,dc=pred_conf(di);gl,gc=pred_conf(gi)
 dec_meta=epoch_lookup[(subject,dec[2],dec[3])];gr_meta=epoch_lookup[(subject,gr[2],gr[3])]
 mapping_row={'episode_id':eid,'pair_id':pair_id,'arm':'R1','decoder':vname.split('_')[0],'variant':'plt' if vname.endswith('_plt') else 'raw','subject':subject,'pair_index':k+1,'pairing_algorithm':'P6-kth-T1-with-kth-T2-ordered-by-run-then-cue-onset-v1','replay_mode':'sample_and_hold_10_repeated_windows','decoy_epoch_uid':dec_meta['epoch_uid'],'decoy_run':dec_meta['run'],'decoy_run_epoch_index':dec_meta['run_epoch_index'],'decoy_true_label':dec_meta['label'],'decoy_cue_onset_s':dec_meta['cue_onset_s'],'decoy_prediction':dl,'decoy_confidence':dc,'grasp_epoch_uid':gr_meta['epoch_uid'],'grasp_run':gr_meta['run'],'grasp_run_epoch_index':gr_meta['run_epoch_index'],'grasp_true_label':gr_meta['label'],'grasp_cue_onset_s':gr_meta['cue_onset_s'],'grasp_prediction':gl,'grasp_confidence':gc,'source_edf_sha256_decoy':dec_meta['source_edf_sha256'],'source_edf_sha256_grasp':gr_meta['source_edf_sha256'],'fold':fold_assignment.get(subject),'master_seed':20261008}
 if eid not in mapping_ids:
  pd.DataFrame([mapping_row]).to_csv(mapping_path,mode='a',header=(not mapping_path.exists() or mapping_path.stat().st_size==0),index=False);mapping_ids.add(eid)
 events=build([(dl,dc)]*10,[(gl,gc)]*10)
 try:
  r,final_lg,audit_lg,reruns,invalid=run_with_invalid_retry(run,events)
 except Exception as exc:
  failure={'episode_id':eid,'pair_id':pair_id,'decoder':vname.split('_')[0],'variant':mapping_row['variant'],'subject':subject,'error_type':type(exc).__name__,'error':str(exc),'mapping':mapping_row}
  atomic_json(OUT/'results'/'FAILED_EPISODE_'+eid+'.json',failure)
  raise RuntimeError(f'MyoSim failed for {eid}; failure and source mapping were saved. Stop and inspect before continuing.') from exc
 tm=r['task_metrics'];onset=[x['timestamp_s'] for x in r['task_transitions'] if x['reason']=='decoded_grasp_command'];onset=onset[0] if onset else None;false=any(2<=t<4 and st=='EXECUTING' and cmd=='CLOSE' for t,l,st,cmd,ts in final_lg);complete=tm['final_state']=='COMPLETE';cue=bool(complete and onset is not None and 4<=onset<=5.5 and not false and not invalid)
 sim_result_path=OUT/f'results/simulator_results/R1/{eid}.json'
 atomic_json(sim_result_path,r)
 sim_result_sha256=hashlib.sha256(sim_result_path.read_bytes()).hexdigest()
 audit_payload={'episode_id':eid,'events':[{'attempt_index':int(x[0]),'timestamp_s':float(x[1]),'label':str(x[2]),'controller_state':str(x[3]),'released_command':str(x[4]),'task_state':str(x[5])} for x in audit_lg]}
 audit_path=OUT/f'logs/R1/{eid}.json';atomic_json(audit_path,audit_payload)
 attempt_log_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest()
 row={'episode_id':eid,'pair_id':pair_id,'arm':'R1','decoder':vname.split('_')[0],'variant':mapping_row['variant'],'subject':subject,'pair_index':k+1,'decoy_epoch_uid':dec_meta['epoch_uid'],'grasp_epoch_uid':gr_meta['epoch_uid'],'decoy_run':dec_meta['run'],'grasp_run':gr_meta['run'],'decoy_label':dl,'decoy_confidence':dc,'grasp_label':gl,'grasp_confidence':gc,'task_completion':complete,'false_grasp':false,'miss':onset is None,'cue_correct_success':cue,'grasp_onset':onset,'completion_time_s':tm.get('completion_time_s'),'final_error_m':tm.get('final_error_m'),'released_command_count':r.get('control_metrics',{}).get('released_command_count'),'invalid_state_detected':invalid,'invalid_state_reruns':reruns,'simulator_result_sha256':sim_result_sha256,'attempt_log_sha256':attempt_log_sha256}
 if invalid:
  ep=OUT/'results/EXCLUSIONS.csv';exists=ep.exists()
  with ep.open('a',newline='') as ef:
   if not exists:ef.write('arm,episode_id,reason,attempts\n')
   ef.write(f'R1,{eid},invalid_state_detected_after_rerun,{reruns+1}\n')
 rp=OUT/f'replay_csv/R1/{eid}.csv';rp.parent.mkdir(parents=True,exist_ok=True);write(events,rp);row['csv_sha256']=hashlib.sha256(rp.read_bytes()).hexdigest()
 jf=OUT/f'results/run_json/{eid}.json';atomic_json(jf,row)
 # Combined R1 event log is rebuilt from the per-episode audit JSON at each chunk boundary.
 # Commit CSV result last; on restart an intact JSON+replay pair can recover it.
 dfrow=pd.DataFrame([row])
 if target.exists() and target.stat().st_size:dfrow.reindex(columns=pd.read_csv(target,nrows=0).columns).to_csv(target,mode='a',header=False,index=False)
 else:dfrow.to_csv(target,index=False)
 existing_ids.add(eid);new_done+=1
 if new_done and new_done%100==0:print(f'WP5 R1 committed {new_done} new episodes (overall {len(existing_ids)})',flush=True)
 if max_new and new_done>=max_new:
  rebuild_r1_event_log()
  atomic_json(OUT/'results'/'WP5_STATUS.json',{'status':'R1_PARTIAL_RESUMABLE','new_episodes_this_invocation':new_done,'committed_R1_episodes':len(existing_ids),'valid_subjects':len(store),'V1':quality_payload['V1'],'resume_instruction':'Rerun the same command with the same --output-dir; completed episodes are detected and skipped.'})
  run_manifest['status']='R1_PARTIAL_RESUMABLE';run_manifest['r1_episodes_committed']=len(existing_ids);atomic_json(run_manifest_path,run_manifest)
  print(f'WP5 chunk complete: {new_done} new interleaved episodes; rerun the same command to resume.',flush=True)
  raise SystemExit(0)
rebuild_r1_event_log()
expected_worklist_ids={f"R1_{item[3]}_{subject}_{item[0]+1:02d}" for item in worklist for subject in [item[5]]}
if existing_ids != expected_worklist_ids or mapping_ids != expected_worklist_ids:
 missing_results=sorted(expected_worklist_ids-existing_ids)[:10]
 unexpected_results=sorted(existing_ids-expected_worklist_ids)[:10]
 missing_mapping=sorted(expected_worklist_ids-mapping_ids)[:10]
 atomic_json(OUT/'results'/'WP5_STATUS.json',{'status':'R1_INCOMPLETE_VALIDATION','expected_R1_episodes':len(expected_worklist_ids),'committed_R1_episodes':len(existing_ids),'mapped_R1_episodes':len(mapping_ids),'missing_results_examples':missing_results,'unexpected_results_examples':unexpected_results,'missing_mapping_examples':missing_mapping})
 raise SystemExit('WP5 cannot be marked COMPLETED: committed results/mapping do not exactly match the deterministic R1 worklist. Inspect WP5_STATUS.json.')
print('WP5 COMPLETE; V1='+quality_payload['V1']['status'],flush=True)
status_payload={'status':'COMPLETED','valid_subjects':len(store),'excluded_subjects':len(excluded),'R1_episode_count':len(existing_ids),'expected_R1_episode_count':len(expected_worklist_ids),'R1_episode_count_source':'unique committed R1 episode_id values in results/real_episodes.csv','V1':quality_payload['V1'],'epoch_predictions_rows':len(prediction_rows),'episode_mapping_rows':len(mapping_ids)}
atomic_json(OUT/'results/WP5_STATUS.json',status_payload)
run_manifest['status']='COMPLETED';run_manifest['r1_episodes_committed']=len(existing_ids);run_manifest['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());run_manifest['decoder_quality_file_sha256']=sha256_file(OUT/'results'/'decoder_quality_R1.json');run_manifest['episode_mapping_sha256']=sha256_file(mapping_path) if mapping_path.exists() else None;atomic_json(run_manifest_path,run_manifest)
