#!/usr/bin/env python3
"""Lightweight metadata/hash audit of local EEGMMIDB R04/R08/R12 EDF files."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import pandas as pd
import mne

RUNS = ("R04", "R08", "R12")

class ProtocolQCFailure(Exception):
    """Explicit failure of a pre-registered EEGMMIDB integrity criterion."""

def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def find_edf(root: Path, sid: int, run: str) -> Path:
    name=f"S{sid:03d}{run}.edf"
    hits=[p for p in root.rglob(name) if p.is_file() and p.stat().st_size>0]
    if len(hits)!=1:
        raise FileNotFoundError(f"Expected exactly one {name}; found {len(hits)}")
    return hits[0]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',required=True)
    ap.add_argument('--output-dir',required=True)
    ap.add_argument('--subjects',default='all')
    args=ap.parse_args()
    root=Path(args.data_dir).expanduser().resolve();out=Path(args.output_dir).expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    if args.subjects=='all': ids=range(1,110)
    else:
        ids=[]
        for token in args.subjects.split(','):
            t=token.strip().upper().replace('S','')
            if '-' in t:
                a,b=map(int,t.split('-'));ids.extend(range(a,b+1))
            elif t:ids.append(int(t))
        ids=sorted(set(ids))
    rows=[];excluded=[];audit_errors=[];valid_subjects=[]
    for sid in ids:
        subject=f'S{sid:03d}';subrows=[]
        try:
            for run in RUNS:
                p=find_edf(root,sid,run)
                raw=mne.io.read_raw_edf(p,preload=False,verbose='ERROR')
                picks=mne.pick_types(raw.info,eeg=True,exclude=[])
                events=[(float(t),str(d).strip()) for t,d in zip(raw.annotations.onset,raw.annotations.description) if str(d).strip() in {'T1','T2'}]
                labels={x[1] for x in events}
                rec={'subject':subject,'run':run,'path':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':sha256(p),'sampling_rate_hz':float(raw.info['sfreq']),'eeg_channels':int(len(picks)),'imagery_events':len(events),'event_labels':';'.join(sorted(labels)),'valid':bool(raw.info['sfreq']==160.0 and len(picks)==64 and len(events)==15 and labels=={'T1','T2'})}
                raw.close();subrows.append(rec)
                if not rec['valid']:raise ProtocolQCFailure(f"{run}: fs={rec['sampling_rate_hz']}, channels={rec['eeg_channels']}, events={rec['imagery_events']}, labels={rec['event_labels']}")
            rows.extend(subrows);valid_subjects.append(subject)
        except ProtocolQCFailure as exc:
            excluded.append({'subject':subject,'reason':str(exc)})
            rows.extend(subrows)
        except Exception as exc:
            audit_errors.append({'subject':subject,'error_type':type(exc).__name__,'error':str(exc)})
            rows.extend(subrows)
        print(f"{subject}: {'VALID' if len(subrows)==3 and all(x['valid'] for x in subrows) else 'EXCLUDED'}",flush=True)
    pd.DataFrame(rows).to_csv(out/'EEGMMIDB_DATASET_AUDIT.csv',index=False)
    pd.DataFrame(excluded).to_csv(out/'SUBJECT_EXCLUSIONS.csv',index=False)
    pd.DataFrame(audit_errors).to_csv(out/'AUDIT_ERRORS.csv',index=False)
    payload={'schema':'P6-EEGMMIDB-AUDIT-v1','source':'PhysioNet EEGMMIDB v1.0.0','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'subjects_requested':len(list(ids)),'subjects_valid':len(valid_subjects),'subjects_excluded_by_protocol_qc':excluded,'audit_errors_stop_and_review':audit_errors,'edf_files_audited':len(rows),'note':'Metadata and SHA-256 audit only; no waveform processing or model fitting. Read/parse errors are not silently reclassified as protocol QC exclusions.'}
    (out/'DATASET_AUDIT.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(json.dumps(payload,indent=2))
    return 2 if audit_errors else 0
if __name__=='__main__': raise SystemExit(main())
