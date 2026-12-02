#!/usr/bin/env python3
"""Execute the primary-confirmatory C2 Arm E and exploratory Arm S.
Run only after WP5 R1 and validation. Set C2_OUT to the SAME run output directory.
Arm E is required for full confirmatory C2 claims; Arm S is optional/exploratory.
The script retains the original registered grids and resumable checkpoints.
"""
#!/usr/bin/env python3
import csv,gzip,hashlib,itertools,json,math,os,sys,time,platform,subprocess
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
import numpy as np,pandas as pd,yaml
_C2=Path(__file__).resolve().parents[1]; _REPO=_C2.parents[1]
OUT=Path(os.environ.get('C2_OUT',_C2)); PROJ=_REPO; PROTO=_C2; REF=_C2/'scripts'
sys.path.insert(0,str(REF))
from c2_runner import run,write
from c2_emulator_pilot import build,window_seq,draw_output
from c2_analytic_hold import expect
from p6_execution_utils import run_with_invalid_retry
from myosim.core.config import load_config
if not (OUT/'registry/FREEZE_MANIFEST.json').exists(): raise SystemExit('No successful preflight freeze; refusing to run WP2.')
freeze=json.loads((OUT/'registry/FREEZE_MANIFEST.json').read_text())
if not freeze.get('overall_pass') or freeze.get('profile') != 'full': raise SystemExit('Confirmatory E/S arms require a successful full preflight, not a smoke pilot.')
if not (OUT/'results/real_episodes.csv').exists(): raise SystemExit('Run WP5 R1 first; this fast-track arm runner expects the R1 table to exist and will not create R0 from absent C1 fixtures.')
wp5_status_path=OUT/'results/WP5_STATUS.json'
validation_path=OUT/'results/VALIDATION_REPORT.json'
if not wp5_status_path.is_file() or json.loads(wp5_status_path.read_text()).get('status')!='COMPLETED':
 raise SystemExit('E/S arms require WP5_STATUS.json=COMPLETED; do not start them from a decode-only or partial R1 run.')
if not validation_path.is_file() or not json.loads(validation_path.read_text()).get('passed',False):
 raise SystemExit('E/S arms require a passing validate_wp5_outputs.py report.')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

# Revalidate the exact source tree and runtime before launching a long E/S grid.
env_path=OUT/'registry/ENVIRONMENT.json'
if not env_path.is_file() or sha(env_path)!=freeze.get('environment_file_sha256'):
 raise SystemExit('Preflight environment record is missing or changed; E/S execution is blocked.')
for rel,expected in freeze.get('files',{}).items():
 pth=PROJ/rel
 if not pth.is_file() or sha(pth)!=expected:
  raise SystemExit(f'Frozen P6 source file changed or is missing: {rel}. Start a new full preflight/RUN_ID.')
myo_dir=Path(os.environ.get('MYOSIM_DIR','')).expanduser().resolve()
head=subprocess.run(['git','-C',str(myo_dir),'rev-parse','HEAD'],capture_output=True,text=True) if myo_dir.is_dir() else None
if head is None or head.returncode!=0 or head.stdout.strip()!=freeze.get('myosim_commit'):
 raise SystemExit('MyoSim commit differs from the full preflight freeze; refusing E/S execution.')
myo_status=subprocess.run(['git','-C',str(myo_dir),'status','--porcelain','--untracked-files=all'],capture_output=True,text=True)
if myo_status.returncode!=0 or myo_status.stdout.strip():
 raise SystemExit('MyoSim working tree is not clean; restore the pinned checkout before E/S execution.')
env=json.loads(env_path.read_text())
if platform.python_version()!=env.get('python'):
 raise SystemExit('Python version differs from full preflight; refusing E/S execution.')
for key,dist in {'numpy':'numpy','scipy':'scipy','pandas':'pandas','matplotlib':'matplotlib','pyyaml':'PyYAML','statsmodels':'statsmodels','scikit_learn':'scikit-learn','mujoco':'mujoco','mne':'mne','pyriemann':'pyriemann'}.items():
 try: current=package_version(dist)
 except PackageNotFoundError: current=None
 if env.get('packages',{}).get(key)!=current:
  raise SystemExit(f'Runtime package {key} differs from full preflight: current={current}; expected={env.get("packages",{}).get(key)}.')
def result_from(events,cfg=None):
 r,final_log,audit_log,attempts,invalid=run_with_invalid_retry(run,events,cfg)
 tm=r['task_metrics']; onset=[x['timestamp_s'] for x in r['task_transitions'] if x['reason']=='decoded_grasp_command'];onset=onset[0] if onset else None
 # Primary outcomes are calculated from the final attempt only. The first
 # attempt remains in the audit log with attempt_index=1.
 false=any(2.0<=t<4.0 and st=='EXECUTING' and cmd=='CLOSE' for t,l,st,cmd,ts in final_log)
 complete=tm['final_state']=='COMPLETE'; cue=bool(complete and onset is not None and 4.0<=onset<=5.5 and not false and not invalid)
 return r,audit_log,dict(task_completion=bool(complete),false_grasp=bool(false),miss=bool(onset is None),cue_correct_success=cue,grasp_onset=onset,completion_time_s=tm.get('completion_time_s'),final_error_m=tm.get('final_error_m'),released_command_count=r.get('control_metrics',{}).get('released_command_count'),invalid_state_detected=invalid,invalid_state_reruns=attempts)

def save_run(arm,eid,events,log,row):
 rp=OUT/f'replay_csv/{arm}/{eid}.csv';rp.parent.mkdir(parents=True,exist_ok=True);write(events,rp);row['csv_sha256']=sha(rp)
 # Compact event records; write one gzip member per run into arm-level log stream.
 lp=OUT/f'logs/{arm}_events.csv.gz';lp.parent.mkdir(parents=True,exist_ok=True)
 with open(lp,'ab') as raw:
  with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as gz:
   import io
   txt=io.TextIOWrapper(gz,encoding='utf-8',newline='')
   w=csv.writer(txt);w.writerow(['attempt_index','episode_id','timestamp_s','label','controller_state','released_command','task_state'])
   for attempt,t,l,st,cmd,ts in log:w.writerow([attempt,eid,t,l,st,cmd,ts])
   txt.flush();txt.detach()
 return row

def append_result(path,row):
 path=OUT/f'results/{path}';path.parent.mkdir(parents=True,exist_ok=True)
 exists=path.exists()
 with path.open('a',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(row));
  if not exists:w.writeheader()
  w.writerow(row)

def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix(path.suffix+'.tmp')
 tmp.write_text(json.dumps(obj,sort_keys=True,separators=(',',':')),encoding='utf-8')
 tmp.replace(path)

def save_simulator_result(arm,eid,result):
 """Persist the complete final MyoSim result separately from summary tables."""
 path=OUT/f'results/simulator_results/{arm}/{eid}.json'
 atomic_json(path,result)
 return sha(path)

def recover_arm_table(arm,filename):
 """Rebuild an E/S aggregate from complete per-episode JSON+replay pairs."""
 result_path=OUT/f'results/{filename}'
 json_dir=OUT/'results/run_json'; rows=[]
 for jf in sorted(json_dir.glob(f'{arm}_*.json')):
  try:
   row=json.loads(jf.read_text(encoding='utf-8'));eid=str(row['episode_id'])
   replay=OUT/f'replay_csv/{arm}/{eid}.csv'
   simulator=OUT/f'results/simulator_results/{arm}/{eid}.json'
   if (row.get('arm')==arm and replay.is_file() and simulator.is_file()
       and row.get('csv_sha256')==sha(replay)
       and row.get('simulator_result_sha256')==sha(simulator)):
    rows.append(row)
  except Exception:continue
 if rows:
  df=pd.DataFrame(rows).drop_duplicates('episode_id',keep='last').sort_values('episode_id')
  tmp=result_path.with_suffix('.csv.recovered.tmp');df.to_csv(tmp,index=False);tmp.replace(result_path)
  return df
 if result_path.exists() and result_path.stat().st_size:
  try:return pd.read_csv(result_path)
  except Exception as exc:raise SystemExit(f'{filename} is unreadable and no intact {arm} per-episode artifacts are available: {exc}')
 return pd.DataFrame()

excl=OUT/'results/EXCLUSIONS.csv'
if not excl.exists():excl.write_text('arm,episode_id,reason,attempts\n')

# WP2: pre-registered 54 x 500 dose-response cells.
resfile=OUT/'results/emulator_episodes.csv'
qs=[.50,.55,.60,.65,.70,.75,.80,.90,1.00]; regimes=['cal','flat']; rhos=[1.,.8,.5]; cell=0; t0=time.time()
existing=recover_arm_table('E','emulator_episodes.csv')
for q,reg,rho in itertools.product(qs,regimes,rhos):
 cellseed=20261008+1000*cell; succ=0; saved=existing[existing.cell_index==cell] if len(existing) else pd.DataFrame(); n_saved=len(saved)
 expected_ids={f'E_c{cell:02d}_{i:04d}' for i in range(500)}
 saved_ids=set(saved.episode_id.astype(str)) if n_saved else set()
 if n_saved>500 or (n_saved and saved.episode_id.duplicated().any()) or not saved_ids.issubset(expected_ids):raise SystemExit(f'Corrupt WP2 checkpoint for cell {cell}')
 if n_saved:succ=int(saved.cue_correct_success.sum())
 for i in range(500):
   eid=f'E_c{cell:02d}_{i:04d}'
   if eid in saved_ids:continue
   seed=cellseed+i;rng=np.random.default_rng(seed)
   ds=window_seq(rng,'OPEN',q,reg,rho,10);gs=window_seq(rng,'CLOSE',q,reg,rho,10);events=build(ds,gs)
   r,log,out=result_from(events);succ+=out['cue_correct_success']
   # MyoSim replays the rounded CSV values; store those same confidences for
   # calibration summaries rather than unrounded pre-serialization draws.
   dc=float(f"{ds[0][1]:.3f}");gc=float(f"{gs[0][1]:.3f}")
   row=dict(episode_id=eid,arm='E',q=q,regime=reg,rho=rho,cell_index=cell,seed=seed,
            decoy_label=ds[0][0],decoy_confidence=dc,decoy_pass=dc>=.75,
            grasp_label=gs[0][0],grasp_confidence=gc,grasp_pass=gc>=.75,**out)
   row=save_run('E',row['episode_id'],events,log,row)
   row['simulator_result_sha256']=save_simulator_result('E',eid,r)
   atomic_json(OUT/f'results/run_json/{row["episode_id"]}.json',row);append_result('emulator_episodes.csv',row)
   if out['invalid_state_detected']:append_result('EXCLUSIONS.csv',{'arm':'E','episode_id':row['episode_id'],'reason':'invalid_state_detected_after_rerun' if out['invalid_state_reruns'] else 'invalid_state_detected','attempts':out['invalid_state_reruns']+1})
 if n_saved<500:print(f'WP2 cell {cell+1}/54 q={q} {reg} rho={rho} n=500 successes={succ} elapsed={time.time()-t0:.1f}s',flush=True)
 cell+=1

# Seal the registered E grid before interpreting any E hypothesis.
df=pd.read_csv(resfile)
expected_E={f'E_c{cell:02d}_{i:04d}' for cell in range(54) for i in range(500)}
if df.episode_id.astype(str).duplicated().any() or set(df.episode_id.astype(str)) != expected_E or len(df) != 27000:
 raise SystemExit('WP2 E grid is incomplete or contains duplicate/unexpected episode IDs; do not run confirmatory C2 analysis.')
cell_n=df.groupby('cell_index').size()
if set(cell_n.index.astype(int)) != set(range(54)) or not (cell_n == 500).all():
 raise SystemExit('WP2 E grid must contain exactly 500 episodes in each of the 54 registered cells.')
atomic_json(OUT/'results/WP2_STATUS.json',{'status':'COMPLETED','cells':54,'episodes':len(df),'episodes_per_cell':500,'unique_episode_ids':True})
# WP3 analytic agreement for rho=1 cells, including exact binomial standard errors.
analytic=[]
for (q,reg),grp in df[df.rho==1.0].groupby(['q','regime']):
 pgrasp,pfalse=expect(float(q),str(reg)); p=pgrasp*(1-pfalse); obs=float(grp.cue_correct_success.mean()); se=float(math.sqrt(p*(1-p)/len(grp))); z=float((obs-p)/se if se else 0)
 analytic.append(dict(q=float(q),regime=str(reg),n=int(len(grp)),observed=obs,analytic=float(p),se=se,z=z,pass_gate=bool(abs(z)<=3 if se else obs==p)))
(OUT/'results/ANALYTIC_CROSSCHECK.json').write_text(json.dumps({'cells':analytic,'pass':bool(all(x['pass_gate'] for x in analytic))},indent=2))
if not all(x['pass_gate'] for x in analytic):
 (OUT/'results/STOP_REPORT.md').write_text('WP3 Monte Carlo vs analytic cross-check failed; no tuning performed.\n'+json.dumps(analytic,indent=2));raise SystemExit('STOP: WP3 failed')

# WP4 R0: existing M1-M3 C1 traces; pair ordered kth T1/T2 epochs, 7 pairs per subject.
r0path=OUT/'results/real_episodes.csv'
r0path.parent.mkdir(parents=True,exist_ok=True)
r0_existing=pd.read_csv(r0path) if r0path.exists() and r0path.stat().st_size else pd.DataFrame()
if len(r0_existing) and 'episode_id' in r0_existing:
 r0_existing_ids=set(r0_existing.loc[r0_existing.arm.astype(str)=='R0','episode_id'].astype(str))
else:
 r0_existing_ids=set()
base=PROJ/'p6/c_mi_r04_primary/traces'
models=['M1','M2','M3']
required_trace_files=[base/model/f'{model}_S{subject:03d}.csv' for model in models for subject in range(1,21)]
missing_trace_files=[str(path) for path in required_trace_files if not path.is_file()]
if missing_trace_files:
 atomic_json(OUT/'results/R0_STATUS.json',{'status':'BLOCKED_MISSING_C1_TRACES','expected_model_files':len(required_trace_files),'available_model_files':len(required_trace_files)-len(missing_trace_files),'missing_examples':missing_trace_files[:20],'retained_R0_rows':len(r0_existing_ids),'note':'R0 is descriptive and optional in this reduced handoff; no C1 trace files are fabricated.'})
else:
 pairs_by_subject={}
 model_tables={}
 for model in models:
  model_tables[model]={}
  for subject in range(1,21):
   sid=f'S{subject:03d}'; path=base/model/f'{model}_{sid}.csv'; dd=pd.read_csv(path)
   needed={'ground_truth','prediction','confidence'}
   if not needed.issubset(dd.columns):raise SystemExit(f'R0 trace schema invalid: {path}; missing {sorted(needed-set(dd.columns))}')
   t1=dd[dd.ground_truth.astype(str)=='OPEN'].reset_index(drop=True);t2=dd[dd.ground_truth.astype(str)=='CLOSE'].reset_index(drop=True)
   if len(t1)<7 or len(t2)<7:raise SystemExit(f'R0 trace has fewer than seven OPEN/CLOSE pairs: {path}')
   model_tables[model][sid]=(t1,t2)
 for subject in range(1,21):
  sid=f'S{subject:03d}';m1_t1,m1_t2=model_tables['M1'][sid]
  pairs_by_subject[sid]=[(m1_t1.iloc[k],m1_t2.iloc[k]) for k in range(7)]
 for model in models+['ORACLE']:
  for sid,pairs in pairs_by_subject.items():
   for k in range(7):
    eid=f'R0_{model}_{sid}_{k+1:02d}'
    if eid in r0_existing_ids:continue
    if model=='ORACLE':
     dl,dc='OPEN',1.0;gl,gc='CLOSE',1.0
    else:
     a,b=model_tables[model][sid][0].iloc[k],model_tables[model][sid][1].iloc[k]
     dl,dc=str(a.prediction),float(a.confidence);gl,gc=str(b.prediction),float(b.confidence)
    ev=build([(dl,dc)]*10,[(gl,gc)]*10);rr,lg,out=result_from(ev)
    row=dict(episode_id=eid,arm='R0',decoder=model,variant='existing_trace' if model!='ORACLE' else 'oracle',subject=sid,pair_index=k+1,decoy_label=dl,decoy_confidence=dc,grasp_label=gl,grasp_confidence=gc,**out)
    row=save_run('R0',eid,ev,lg,row);row['simulator_result_sha256']=save_simulator_result('R0',eid,rr);append_result('real_episodes.csv',row);atomic_json(OUT/f'results/run_json/{eid}.json',row)
    r0_existing_ids.add(eid)
    if out['invalid_state_detected']:append_result('EXCLUSIONS.csv',{'arm':'R0','episode_id':eid,'reason':'invalid_state_detected_after_rerun' if out['invalid_state_reruns'] else 'invalid_state_detected','attempts':out['invalid_state_reruns']+1})
 atomic_json(OUT/'results/R0_STATUS.json',{'status':'COMPLETED','expected_R0_episodes':560,'committed_R0_episodes':len(r0_existing_ids),'models':models+['ORACLE'],'pairs_per_subject':7,'note':'Protocol table count 420 refers to M1-M3; the protocol text additionally requests 140 matched ORACLE episodes.'})

# WP7 pre-registered sensitivity (128 cells x 200); temporary config copies, primary untouched.
sfile=OUT/'results/sensitivity_episodes.csv'
cfg0=yaml.safe_load((PROTO/'config/p6_c2_mysim.yaml').read_text());cell=0;t0=time.time();s_existing=recover_arm_table('S','sensitivity_episodes.csv');cell_limit=int(os.environ.get('WP7_CELL_LIMIT','128'));cells_done=0
for q,reg,threshold,nconf in itertools.product([.6,.7,.8,.9],['cal','flat'],[.60,.70,.75,.85],[1,2,3,5]):
 if cells_done>=cell_limit:break
 saved=s_existing[s_existing.cell_index==cell] if len(s_existing) else pd.DataFrame();n_saved=len(saved)
 expected_ids={f'S_c{cell:03d}_{i:04d}' for i in range(200)}
 saved_ids=set(saved.episode_id.astype(str)) if n_saved else set()
 if n_saved>200 or (n_saved and saved.episode_id.duplicated().any()) or not saved_ids.issubset(expected_ids):raise SystemExit(f'Corrupt WP7 checkpoint for cell {cell}')
 if n_saved<200:
  cfg=yaml.safe_load(yaml.safe_dump(cfg0));cfg['control']['confidence_threshold']=threshold;cfg['control']['confirmation_windows']=nconf
  cf=OUT/f'config/S_c{cell:03d}.yaml';cf.parent.mkdir(parents=True,exist_ok=True);cf.write_text(yaml.safe_dump(cfg,sort_keys=False));cfhash=sha(cf);loaded=load_config(cf)
  seedbase=20261008+200000+1000*cell;ok=int(saved.cue_correct_success.sum()) if n_saved else 0
  for i in range(200):
   eid=f'S_c{cell:03d}_{i:04d}'
   if eid in saved_ids:continue
   seed=seedbase+i;rng=np.random.default_rng(seed);ds=window_seq(rng,'OPEN',q,reg,1.,10);gs=window_seq(rng,'CLOSE',q,reg,1.,10);ev=build(ds,gs)
   # Use the frozen runner with only the predeclared temporary sensitivity config.
   rr,lg,out=result_from(ev,loaded);tm=rr['task_metrics'];on=out['grasp_onset'];false=out['false_grasp'];complete=out['task_completion'];cue=out['cue_correct_success'];ok+=cue
   row=dict(episode_id=eid,arm='S',q=q,regime=reg,threshold=threshold,confirmation_windows=nconf,cell_index=cell,seed=seed,task_completion=complete,false_grasp=false,miss=out['miss'],cue_correct_success=cue,grasp_onset=on,completion_time_s=tm.get('completion_time_s'),final_error_m=tm.get('final_error_m'),released_command_count=rr.get('control_metrics',{}).get('released_command_count'),invalid_state_detected=out['invalid_state_detected'],invalid_state_reruns=out['invalid_state_reruns'],config_sha256=cfhash)
   save_run('S',row['episode_id'],ev,lg,row);row['simulator_result_sha256']=save_simulator_result('S',eid,rr);atomic_json(OUT/f'results/run_json/{row["episode_id"]}.json',row);append_result('sensitivity_episodes.csv',row)
   if out['invalid_state_detected']:append_result('EXCLUSIONS.csv',{'arm':'S','episode_id':row['episode_id'],'reason':'invalid_state_detected_after_rerun' if out['invalid_state_reruns'] else 'invalid_state_detected','attempts':out['invalid_state_reruns']+1})
  print(f'WP7 cell {cell+1}/128 q={q} {reg} thr={threshold} conf={nconf} success={ok}/200',flush=True)
  cells_done+=1
 cell+=1
sdf=pd.read_csv(sfile) if sfile.exists() and sfile.stat().st_size else pd.DataFrame()
expected_s={f'S_c{c:03d}_{i:04d}' for c in range(128) for i in range(200)}
if len(sdf):
 if sdf.episode_id.astype(str).duplicated().any():raise SystemExit('WP7 sensitivity table contains duplicate episode IDs.')
 if not set(sdf.episode_id.astype(str)).issubset(expected_s):raise SystemExit('WP7 sensitivity table contains unexpected episode IDs.')
 cell_sizes=sdf.groupby('cell_index').size()
 complete_cells=int((cell_sizes==200).sum())
 full_s=(len(sdf)==25600 and set(sdf.episode_id.astype(str))==expected_s and complete_cells==128)
else:
 complete_cells=0;full_s=False
atomic_json(OUT/'results/WP7_STATUS.json',{'status':'COMPLETED' if full_s else 'PARTIAL_RESUMABLE','complete_cells':complete_cells,'expected_cells':128,'episodes':int(len(sdf)),'expected_episodes':25600,'cell_limit_this_invocation':cell_limit})
print(f'WP2/WP3/WP4 processed; WP7 cumulative complete cells={complete_cells}/128; this invocation={cells_done}; cell_limit={cell_limit}',flush=True)
