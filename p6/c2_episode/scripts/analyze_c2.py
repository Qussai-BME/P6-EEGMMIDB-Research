#!/usr/bin/env python3
"""Registered C2 analysis and figures. Set C2_OUT to the run output directory."""
import json,math,os,sys,platform,hashlib,itertools,subprocess
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
import numpy as np,pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
from statsmodels.stats.proportion import confint_proportions_2indep
from p6_execution_utils import validate_emulator_grid, validate_sensitivity_grid, parse_bool_series, expected_calibration_error
OUT=Path(os.environ.get('C2_OUT',str(Path(__file__).resolve().parents[1]))); RES=OUT/'results'; FIG=OUT/'figures';FIG.mkdir(parents=True,exist_ok=True)
_pref=json.loads((RES/'PREFLIGHT.json').read_text())
if _pref.get('profile') != 'full' or not _pref.get('overall_pass'):
 raise SystemExit('Full C2 analysis requires a successful full preflight; smoke-pilot outputs are not confirmatory.')
_freeze_path=OUT/'registry/FREEZE_MANIFEST.json'; _freeze=json.loads(_freeze_path.read_text())
_env_path=OUT/'registry/ENVIRONMENT.json'
def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
if not _env_path.is_file() or _sha(_env_path)!=_freeze.get('environment_file_sha256'):
 raise SystemExit('Preflight environment record is missing or changed; C2 analysis is blocked.')
for _rel,_expected in _freeze.get('files',{}).items():
 _src=Path(__file__).resolve().parents[3]/_rel
 if not _src.is_file() or _sha(_src)!=_expected:
  raise SystemExit(f'Frozen analysis/source file changed or missing: {_rel}.')
_env=json.loads(_env_path.read_text())
if platform.python_version()!=_env.get('python'):
 raise SystemExit('Python version differs from full preflight; C2 analysis is blocked.')
for _key,_dist in {'numpy':'numpy','scipy':'scipy','pandas':'pandas','matplotlib':'matplotlib','pyyaml':'PyYAML','statsmodels':'statsmodels','mujoco':'mujoco','mne':'mne','pyriemann':'pyriemann'}.items():
 try:_current=package_version(_dist)
 except PackageNotFoundError:_current=None
 if _env.get('packages',{}).get(_key)!=_current:
  raise SystemExit(f'Runtime package {_key} differs from full preflight: current={_current}, expected={_env.get("packages",{}).get(_key)}.')
# Arm E is the primary confirmatory arm. Before any statistical analysis,
# independently audit all 27,000 replay files, simulator-result JSONs and event
# logs against the registered seeds and episode outcomes.
_audit_script = Path(__file__).resolve().with_name('validate_c2_outputs.py')
_audit = subprocess.run([sys.executable, str(_audit_script), '--run-dir', str(OUT)], capture_output=True, text=True)
if _audit.returncode != 0:
    raise SystemExit('C2 output provenance audit failed; no confirmatory analysis is permitted.\n' + _audit.stdout + _audit.stderr)
_audit_report = json.loads((RES/'C2_OUTPUT_VALIDATION.json').read_text())
if _audit_report.get('passed') is not True:
    raise SystemExit('C2 output provenance report is not passing; no confirmatory analysis is permitted.')
efile = RES/'emulator_episodes.csv'
wp2_status_path = RES/'WP2_STATUS.json'
if not efile.is_file() or not wp2_status_path.is_file():
    raise SystemExit('Primary confirmatory Arm E is incomplete: require emulator_episodes.csv and WP2_STATUS.json.')
try:
    wp2_status = json.loads(wp2_status_path.read_text())
    D = validate_emulator_grid(pd.read_csv(efile), wp2_status)
except Exception as exc:
    raise SystemExit(f'Primary confirmatory Arm E integrity validation failed: {type(exc).__name__}: {exc}') from exc
D['success']=D.cue_correct_success.astype(int)
plt.rcParams.update({'font.size':9,'figure.dpi':110,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
COL={'cal':'#0072B2','flat':'#D55E00'}

def exact(k,n):
    """Clopper-Pearson two-sided 95% confidence interval."""
    if n <= 0:
        return [float('nan'), float('nan')]
    return [0.0 if k==0 else float(stats.beta.ppf(.025,k,n-k+1)),
            1.0 if k==n else float(stats.beta.ppf(.975,k+1,n-k))]

def holm(ps):
    """Holm step-down adjusted p-values, returned in the original order."""
    ps=np.asarray(ps,dtype=float)
    if ps.ndim!=1 or np.any(~np.isfinite(ps)) or np.any((ps<0)|(ps>1)):
        raise ValueError('Holm inputs must be a finite one-dimensional p-value array in [0,1].')
    order=np.argsort(ps); adjusted=np.empty(len(ps),dtype=float); running=0.0
    for rank,index in enumerate(order):
        running=max(running,min(1.0,(len(ps)-rank)*ps[index]))
        adjusted[index]=running
    return adjusted.tolist()

def ca_test(success,total,scores):
    """Cochran-Armitage trend test for ordered binomial proportions."""
    success=np.asarray(success,dtype=float);total=np.asarray(total,dtype=float);scores=np.asarray(scores,dtype=float)
    if not (success.shape==total.shape==scores.shape) or np.any(total<=0) or np.any(success<0) or np.any(success>total):
        raise ValueError('Invalid grouped-binomial data for Cochran-Armitage trend test.')
    N=total.sum();P=success.sum();mean=(total*scores).sum()/N
    variance=(P/N)*(1-P/N)*((total*(scores-mean)**2).sum())
    z=(success@scores-P*mean)/math.sqrt(variance) if variance>0 else 0.0
    return {'z':float(z),'p_one_sided_increasing':float(stats.norm.sf(z)),
            'p_two_sided':float(2*stats.norm.sf(abs(z)))}
cell_rows=[]
for (q,reg,rho),g in D.groupby(['q','regime','rho'],sort=True):
 k=int(g.success.sum());n=len(g);tk=int(g.task_completion.sum());fk=int(g.false_grasp.sum())
 emulator_ece=None;emulator_high_conf_share=None;calibration_n=0
 if float(rho)==1.0:
  # One unique prediction per decoy/grasp cue. Do not count the ten repeated
  # sample-and-hold windows as ten independent calibration observations.
  emulator_conf=np.concatenate([g.decoy_confidence.to_numpy(float),g.grasp_confidence.to_numpy(float)])
  emulator_correct=np.concatenate([(g.decoy_label.astype(str).to_numpy()=='OPEN'),(g.grasp_label.astype(str).to_numpy()=='CLOSE')])
  emulator_ece=expected_calibration_error(emulator_conf,emulator_correct,n_bins=10)
  emulator_high_conf_share=float(np.mean(emulator_conf>=.75));calibration_n=int(len(emulator_conf))
 cell_rows.append({'q':float(q),'regime':reg,'rho':float(rho),'n':n,'successes':k,'rate':k/n,'exact95':exact(k,n),'task_completion_successes':tk,'task_completion_rate':tk/n,'task_completion_exact95':exact(tk,n),'false_grasp_successes':fk,'false_grasp_rate':fk/n,'false_grasp_exact95':exact(fk,n),'miss_rate':float(g.miss.mean()),'emulator_ece':emulator_ece,'emulator_share_conf_ge_0.75':emulator_high_conf_share,'emulator_calibration_n':calibration_n})
H={}
# H-E1: calibrated rho=1 dose response.
g=D[(D.regime=='cal')&(D.rho==1.0)]; gg=g.groupby('q').success.agg(['sum','count']); H['H-E1']={'cochran_armitage':ca_test(gg['sum'],gg['count'],gg.index),'logistic_slope':{}}
fit=smf.glm('success ~ q',data=g,family=sm.families.Binomial()).fit();H['H-E1']['logistic_slope']={'estimate':float(fit.params['q']),'ci95':[float(x) for x in fit.conf_int().loc['q']],'p_one_sided_positive':float(stats.norm.sf(fit.tvalues['q'])),'model':'binomial GLM success ~ q'}
H['H-E1']['supported']=H['H-E1']['cochran_armitage']['p_one_sided_increasing']<.05 and fit.params['q']>0
# H-E2
h2=[]
for q,reg,req,op in [(1.,'cal',.99,'>='),(.5,'cal',.01,'<='),(.5,'flat',.10,'lower_CI_gt')]:
 x=D[(D.q==q)&(D.regime==reg)&(D.rho==1.)];k=int(x.success.sum());n=len(x);ci=exact(k,n)
 ok=(k/n>=req) if op=='>=' else ((k/n<=req) if op=='<=' else ci[0]>req)
 h2.append({'q':q,'regime':reg,'n':n,'successes':k,'rate':k/n,'exact95':ci,'criterion':f'{op} {req}','pass':bool(ok)})
H['H-E2']={'checks':h2,'supported':all(x['pass'] for x in h2)}
from scipy.stats import binomtest
pe2=[float(binomtest(int(D[(D.q==q)&(D.regime==reg)&(D.rho==1.)].success.sum()),500,p=base,alternative=alt).pvalue) for q,reg,base,alt in [(1.,'cal',.99,'greater'),(.5,'cal',.01,'less'),(.5,'flat',.10,'greater')]]
H['H-E2']['component_p_one_sided']=pe2;H['H-E2']['family_p_intersection_union']=max(pe2)
# E3 calibration effect; Fisher exact; Holm, risk difference CI.
e3=[]
for q in [.6,.7,.8]:
 a=D[(D.q==q)&(D.regime=='cal')&(D.rho==1.)].success.astype(int);b=D[(D.q==q)&(D.regime=='flat')&(D.rho==1.)].success.astype(int)
 table=[[int(a.sum()),len(a)-int(a.sum())],[int(b.sum()),len(b)-int(b.sum())]]
 expected=np.outer(np.asarray([len(a),len(b)])/ (len(a)+len(b)),np.asarray([int(a.sum()+b.sum()),len(a)+len(b)-int(a.sum()+b.sum())]))
 if expected.min()<5: odds,p=stats.fisher_exact(table,alternative='two-sided');test='Fisher exact fallback'
 else: _,p=sm.stats.proportions_ztest([int(b.sum()),int(a.sum())],[len(b),len(a)],alternative='two-sided');test='two-proportion z, continuity-free'
 lo,hi=confint_proportions_2indep(int(b.sum()),len(b),int(a.sum()),len(a),method='newcomb')
 e3.append({'q':q,'cal_successes':int(a.sum()),'flat_successes':int(b.sum()),'risk_difference_flat_minus_cal':float(b.mean()-a.mean()),'newcombe95':[float(lo),float(hi)],'test':test,'p_two_sided':float(p)})
adj=holm([x['p_two_sided'] for x in e3]);
for x,p in zip(e3,adj):x['p_holm']=p;x['significant_holm_0.05']=p<.05
H['H-E3']={'comparisons':e3,'supported':any(x['significant_holm_0.05'] for x in e3)}
H['H-E3']['family_p_bonferroni_global']=min(1.,3*min(x['p_two_sided'] for x in e3))
# H-E4 persistence, by q.
e4=[]
for q in [.7,.8,.9]:
 x=D[(D.q==q)&(D.regime=='cal')];g=x.groupby('rho').success.agg(['sum','count']).sort_index(ascending=False)
 # increasing persistence scores 1,.8,.5
 tr=ca_test(g['sum'],g['count'],g.index)
 e4.append({'q':q,'trend':tr,'cells':[{'rho':float(r),'n':int(rw['count']),'successes':int(rw['sum']),'false_grasp_rate':float(x[x.rho==r].false_grasp.mean())} for r,rw in g.iterrows()]})
adj=holm([x['trend']['p_two_sided'] for x in e4]);
for x,p in zip(e4,adj):x['p_holm']=p;x['significant_holm_0.05']=p<.05
H['H-E4']={'comparisons':e4,'supported':any(x['significant_holm_0.05'] for x in e4)}
H['H-E4']['family_p_bonferroni_global']=min(1.,3*min(x['trend']['p_two_sided'] for x in e4))
# Descriptive global model and likelihood-ratio interaction tests.
D['q2']=D.q**2;D['rho_cat']=D.rho.astype(str)
full=smf.glm('success ~ (q + q2) * regime * rho_cat',data=D,family=sm.families.Binomial()).fit()
red=smf.glm('success ~ q + q2 + regime + rho_cat',data=D,family=sm.families.Binomial()).fit()
lr=max(0,2*(full.llf-red.llf));df=max(1,int(full.df_model-red.df_model));H['global_descriptive_model']={'formula':'success ~ (q + q²) × regime × rho','llr_interactions':lr,'df':df,'p':float(stats.chi2.sf(lr,df)),'AIC':float(full.aic),'claim_status':'descriptive only'}
# R0 descriptive counts and exact CIs. This is optional historical evidence;
# do not manufacture it when the C1 replay traces are unavailable.
r0path=RES/'real_episodes.csv';r0out=[]
if r0path.exists():
    R=pd.read_csv(r0path)
    required_real={'arm','decoder','variant','cue_correct_success','task_completion','false_grasp','miss','invalid_state_detected','grasp_onset'}
    if not required_real.issubset(R.columns):
        raise SystemExit(f'real_episodes.csv missing columns: {sorted(required_real-set(R.columns))}')
    for col in ['cue_correct_success','task_completion','false_grasp','miss','invalid_state_detected']:
        R[col]=parse_bool_series(R[col],col)
    R0=R[R.arm.astype(str)=='R0']
    for model,g in R0.groupby('decoder'):
        k=int(g.cue_correct_success.sum());n=len(g)
        r0out.append({'decoder':str(model),'n':n,'successes':k,'rate':k/n,'exact95':exact(k,n),'false_grasp_rate':float(g.false_grasp.mean()),'miss_rate':float(g.miss.mean())})

# Arm S is exploratory. Full-grid summaries/heatmaps are emitted only after
# validating the entire preregistered 128 x 200 design. Partial runs are recorded
# as resumable evidence, never interpreted as full sensitivity results.
sp=RES/'sensitivity_episodes.csv';wp7_status_path=RES/'WP7_STATUS.json';sout=[]
sensitivity_integrity={'status':'NOT_RUN','episodes':0,'expected_episodes':25600,'complete_cells':0,'expected_cells':128,'full_grid_valid':False,'interpretation_allowed':False}
if wp7_status_path.exists():
    try:
        wp7_status=json.loads(wp7_status_path.read_text())
        if sp.exists() and sp.stat().st_size:
            Sraw=pd.read_csv(sp)
        else:
            Sraw=pd.DataFrame(columns=['episode_id','arm','q','regime','threshold','confirmation_windows','cell_index','seed','task_completion','false_grasp','miss','cue_correct_success','invalid_state_detected','grasp_onset'])
        S,sensitivity_integrity=validate_sensitivity_grid(Sraw,wp7_status)
        if sensitivity_integrity['interpretation_allowed']:
            for keys,g in S.groupby(['q','regime','threshold','confirmation_windows']):
                q,reg,thr,nconf=keys
                sout.append({'q':float(q),'regime':str(reg),'threshold':float(thr),'confirmation_windows':int(nconf),'n':len(g),'successes':int(g.cue_correct_success.sum()),'rate':float(g.cue_correct_success.mean()),'false_grasp_rate':float(g.false_grasp.mean())})
    except Exception as exc:
        raise SystemExit(f'Arm S integrity validation failed: {type(exc).__name__}: {exc}') from exc
elif sp.exists() and sp.stat().st_size:
    raise SystemExit('sensitivity_episodes.csv exists without WP7_STATUS.json; preserve the run and reconcile its status before analysis.')

# H-R1 inference is read only from the independently validated WP5 analysis.
# C2 must never refit GEE or bypass WP5's full-cohort/V1/source-provenance gates.
R1={};qeq=[]
wp5_analysis_path=RES/'WP5_ANALYSIS.json'
quality_path=RES/'decoder_quality_R1.json'
wp5_payload=None
if wp5_analysis_path.exists():
    wp5_payload=json.loads(wp5_analysis_path.read_text())
    allowed_raw=wp5_payload.get('confirmatory_H_R1_allowed',False)
    if not isinstance(allowed_raw,bool):
        raise SystemExit('WP5 confirmatory_H_R1_allowed must be a JSON boolean; refusing ambiguous truth-casting.')
    allowed=allowed_raw
    inferential=wp5_payload.get('H_R1_inference',{}) or {}
    R1['WP5_confirmatory_H_R1_allowed']=allowed
    R1['WP5_inference_status']=inferential.get('status','UNKNOWN')
    R1['V1']=wp5_payload.get('V1',{})
    R1['quality']=wp5_payload.get('decoder_quality',{})
    if allowed:
        if inferential.get('status')!='TESTED_CONDITIONAL_ON_V1':
            raise SystemExit('WP5 claims H-R1 is allowed but its inference status is not TESTED_CONDITIONAL_ON_V1; WP5 artifacts are inconsistent.')
        R1['H-R1']={
            'status':'TESTED_CONDITIONAL_ON_V1',
            'supported':None,
            'GEE_global_decoder_effect':inferential.get('GEE_global_decoder_effect'),
            'pairwise_GEE_contrasts':inferential.get('pairwise_GEE_contrasts',[]),
            'subject_cluster_bootstrap_risk_differences':inferential.get('subject_cluster_bootstrap_risk_differences',{}),
            'subject_cluster_signflip_pairwise':inferential.get('subject_cluster_signflip_pairwise',[]),
            'protocol_McNemar_sensitivity_nominal':inferential.get('protocol_McNemar_sensitivity_nominal',[]),
            'n_episodes':inferential.get('n_episodes'),'n_subjects':inferential.get('n_subjects'),
            'source':'WP5_ANALYSIS.json; no duplicate GEE refit in C2',
        }
    else:
        R1['H-R1']={'status':inferential.get('status','NOT_TESTED'),'supported':False,
                    'reason':'WP5 confirmatory gate did not authorize H-R1; C2 does not bypass the gate.',
                    'source':'WP5_ANALYSIS.json'}

if quality_path.exists() and wp5_payload is not None and wp5_payload.get('confirmatory_H_R1_allowed',False):
    Q=json.loads(quality_path.read_text())
    if Q.get('V1',{}).get('passed') is not True:
        raise SystemExit('WP5 confirmatory gate says H-R1 is allowed, but decoder_quality_R1.json does not pass V1.')
    Rall=pd.read_csv(r0path) if r0path.exists() else pd.DataFrame()
    if len(Rall):
        for col in ['cue_correct_success','task_completion','false_grasp','miss','invalid_state_detected']:
            if col not in Rall.columns:raise SystemExit(f'real_episodes.csv missing {col} needed for WP5-to-C2 descriptive mapping.')
            Rall[col]=parse_bool_series(Rall[col],col)
    R1df=Rall[(Rall.arm.astype(str)=='R1')&(Rall.decoder.astype(str).isin(['D1','D2','D3','D4']))&(Rall.variant.astype(str)=='raw')].copy() if len(Rall) else pd.DataFrame()
    if not len(R1df):
        raise SystemExit('WP5 authorized H-R1, but no raw D1-D4 R1 rows are available for q-equivalent descriptive mapping.')
    # q_eq is exploratory only; it is gated by the same WP5 audit and uses
    # subject-resampled outcomes. It does not modify the confirmatory H-R1 test.
    from sklearn.isotonic import IsotonicRegression
    for vname,row in Q.get('variants',{}).items():
        decoder=vname.split('_')[0];variant='plt' if vname.endswith('_plt') else 'raw'
        subset=Rall[(Rall.arm.astype(str)=='R1')&(Rall.decoder.astype(str)==decoder)&(Rall.variant.astype(str)==variant)].copy()
        if not len(subset):continue
        ece_real=float(row['ece']);s=float(subset.cue_correct_success.mean());candidates=[]
        for reg0 in ['cal','flat']:
            for qq in sorted(D.q.unique()):
                cell=D[(D.q==qq)&(D.regime==reg0)&(D.rho==1.)]
                conf=np.concatenate([cell.decoy_confidence.to_numpy(float),cell.grasp_confidence.to_numpy(float)])
                corr=np.concatenate([(cell.decoy_label.astype(str).to_numpy()=='OPEN'),(cell.grasp_label.astype(str).to_numpy()=='CLOSE')])
                ece_em=expected_calibration_error(conf,corr,n_bins=10)
                share_em=float(np.mean(conf>=.75))
                em=float(cell.cue_correct_success.mean())
                candidates.append({'distance':abs(ece_em-ece_real),'regime':reg0,'q_for_ece':float(qq),'ece':float(ece_em),'share':share_em,'success':em})
        selected=min(candidates,key=lambda x:(x['distance'],x['regime'],x['q_for_ece']))
        reg=selected['regime']
        curve=sorted([(x['q'],x['rate'],x['n']) for x in cell_rows if x['regime']==reg and x['rho']==1],key=lambda z:z[0])
        qx=np.asarray([x[0] for x in curve],dtype=float);sy=np.asarray([x[1] for x in curve],dtype=float);weights=np.asarray([x[2] for x in curve],dtype=float)
        # Monte-Carlo cell rates can wiggle despite a monotone registered q
        # design. Isotonic regression makes the inverse curve well-defined;
        # linear interpolation is then applied to its monotone block means.
        iso_y=IsotonicRegression(increasing=True,out_of_bounds='clip').fit_transform(qx,sy,sample_weight=weights)
        levels,inverse=np.unique(np.round(iso_y,12),return_inverse=True)
        block_q=np.asarray([qx[inverse==j].mean() for j in range(len(levels))],dtype=float)
        invertible=len(levels)>=2
        subjects_v=sorted(subset.subject.astype(str).unique());rngv=np.random.default_rng(20261008);qboot=[]
        smat=subset.assign(subject=subset.subject.astype(str)).groupby('subject').cue_correct_success.mean()
        if invertible:
            q_est=float(np.interp(s,levels,block_q));clipped=bool(s<levels[0] or s>levels[-1])
            for _ in range(10000):
                bs=rngv.choice(subjects_v,len(subjects_v),replace=True);ss=float(np.mean([smat.loc[z] for z in bs]));qboot.append(float(np.interp(ss,levels,block_q)))
            boot_ci=np.percentile(qboot,[2.5,97.5]).tolist()
            eq_status='EXPLORATORY_CLIPPED_TO_CURVE' if clipped else 'EXPLORATORY'
        else:
            q_est=None;clipped=None;boot_ci=[None,None];eq_status='NOT_INVERTIBLE_FLAT_EMULATOR_CURVE'
        qeq.append({'variant':vname,'observed_success':s,'ece':ece_real,'share_conf_ge_0.75':row['share_conf_ge_0.75'],
                    'selected_emulator_regime':reg,'selected_emulator_ece':selected['ece'],
                    'selected_emulator_share_conf_ge_0.75':selected['share'],'selected_emulator_q_for_ece':selected['q_for_ece'],
                    'emulator_ece_selection_distance':selected['distance'],'emulator_ece_source':'observed q/regime/rho=1 cue predictions and their recorded replay confidences',
                    'inverse_curve':'isotonic monotone fit followed by linear interpolation; subject-bootstrap over observed R1 outcomes',
                    'q_eq':q_est,'bootstrap95':boot_ci,'bootstrap_clipped_to_curve':clipped,
                    'resamples':10000 if invertible else 0,'seed':20261008,'status':eq_status})
R1['q_eq']=qeq

family_p={'H-E1':H['H-E1']['cochran_armitage']['p_one_sided_increasing'],
          'H-E2':H['H-E2']['family_p_intersection_union'],
          'H-E3':H['H-E3']['family_p_bonferroni_global'],
          'H-E4':H['H-E4']['family_p_bonferroni_global']}
# The registered family has five members. If H-R1 is not testable, retain its
# family slot with p=1 only as a conservative Holm placeholder (not an observed p).
h1=R1.get('H-R1',{})
h1_tested=h1.get('status')=='TESTED_CONDITIONAL_ON_V1'
if h1_tested:
    gee_global=h1.get('GEE_global_decoder_effect') or {}
    if gee_global.get('p_value') is None:
        raise SystemExit('WP5 marked H-R1 tested but omitted its global GEE p_value.')
    family_p['H-R1']=float(gee_global['p_value'])
    h1['global_p_value']=float(gee_global['p_value'])
    h1['p_value_source']='WP5_ANALYSIS.json'
else:
    family_p['H-R1']=1.0
    h1['family_p_status']='NOT_TESTED_CONSERVATIVE_PLACEHOLDER'
    h1['family_p_placeholder']=1.0
    h1['family_p_note']='Not an observed statistical p-value; p=1 is used solely to retain the preregistered five-member Holm family.'
fkeys=['H-E1','H-E2','H-E3','H-E4','H-R1'];fadj=holm([family_p[k] for k in fkeys])
H['family_wise_Holm']={k:{'unadjusted_p':family_p[k],'holm_p':v,'significant_0.05':bool(v<.05),
                          'p_status':'TESTED' if (k!='H-R1' or h1_tested) else 'NOT_TESTED_CONSERVATIVE_PLACEHOLDER'}
                       for k,v in zip(fkeys,fadj)}
for k in ['H-E1','H-E2','H-E3','H-E4']:
    H[k]['family_wise_holm_p']=H['family_wise_Holm'][k]['holm_p']
    H[k]['supported']=bool(H[k].get('supported',False) and H['family_wise_Holm'][k]['significant_0.05'])
if h1_tested:
    h1['family_wise_holm_p']=H['family_wise_Holm']['H-R1']['holm_p']
    h1['supported']=bool(h1.get('GEE_global_decoder_effect',{}).get('p_value',1.)<.05 and H['family_wise_Holm']['H-R1']['significant_0.05'])
R1['H-R1']=h1
R1_episode_descriptive=[]
if r0path.exists():
    R1episodes=R[R.arm.astype(str)=='R1'] if 'R' in locals() else pd.read_csv(r0path)
    if len(R1episodes) and 'cue_correct_success' not in R1episodes.columns:
        raise SystemExit('R1 descriptive table lacks cue_correct_success.')
    for (decoder,variant),g in R1episodes.groupby(['decoder','variant'],sort=True):
        n=len(g)
        def ep_rate(col):
            k=int(g[col].sum());return {'successes':k,'rate':k/n,'exact95':exact(k,n)}
        R1_episode_descriptive.append({'decoder':str(decoder),'variant':str(variant),'n':n,'cue_correct_success':ep_rate('cue_correct_success'),'task_completion':ep_rate('task_completion'),'false_grasp':ep_rate('false_grasp'),'miss':ep_rate('miss')})
AN={'schema':'P6-C2-ANALYSIS-v1.2','per_cell':cell_rows,'hypotheses':H,'R0_descriptive':r0out,'R1':R1,'R1_episode_descriptive':R1_episode_descriptive,'sensitivity':sout,'sensitivity_integrity':sensitivity_integrity,'R1_status':R1.get('H-R1',{}).get('status','NOT_AVAILABLE'),'multiplicity':'Holm across the preregistered H-E1..H-E4 and H-R1 family; untestable H-R1 uses p=1 conservative placeholder, explicitly not an observed p-value','intervals':'Clopper-Pearson exact 95% unless explicitly Newcombe','seed':20261008,'c2_output_validation':_audit_report}
(RES/'ANALYSIS.json').write_text(json.dumps(AN,indent=2))
# F1 interface timeline with registered markers.
fig,ax=plt.subplots(figsize=(9,2.4));segments=[(0,2,'Warm-up','REST'),(2,3,'Decoy','decoder'),(3,4,'Scheduled REST','REST'),(4,5,'Grasp','decoder'),(5,7,'Tail','REST')]
for a,b,label,color in [(0,2,'Warm-up','#DDDDDD'),(2,3,'Decoy trial','#E69F00'),(3,4,'REST gap','#DDDDDD'),(4,5,'Grasp trial','#56B4E9'),(5,7,'REST tail','#DDDDDD')]:
 ax.barh(1,b-a,left=a,color=color,edgecolor='black');ax.text((a+b)/2,1,label,ha='center',va='center')
for x,label,y,rotation,ha in [(1.6,'approach',.35,45,'left'),(4.3,'grasp',.35,45,'left'),(4.9,'transport',.43,90,'right'),(5.0,'release',.12,90,'left')]:
 ax.axvline(x,color='#009E73',ls='--');ax.text(x,y,label,rotation=rotation,ha=ha,va='center',fontsize=8)
ax.set(xlim=(0,7),ylim=(0,1.8),xlabel='Time (s)',yticks=[]);ax.set_title('F1. C2 episode schedule and registered controller markers');fig.tight_layout();fig.savefig(FIG/'F1_interface_timeline.png');fig.savefig(FIG/'F1_interface_timeline.pdf');plt.close(fig)
# F2 dose response and F3 calibration crossover / F4 persistence.
fig,axs=plt.subplots(1,3,figsize=(12,3.5),sharey=True)
for ax,rho in zip(axs,[1.,.8,.5]):
 for reg in ['cal','flat']:
  sub=[x for x in cell_rows if x['rho']==rho and x['regime']==reg];sub.sort(key=lambda z:z['q']);x=[z['q'] for z in sub];y=[z['rate'] for z in sub];lo=[z['rate']-z['exact95'][0] for z in sub];hi=[z['exact95'][1]-z['rate'] for z in sub];ax.errorbar(x,y,yerr=[lo,hi],marker='o',label=f'{reg}: cue-correct',color=COL[reg],capsize=2)
  yt=[z['task_completion_rate'] for z in sub];tlo=[z['task_completion_rate']-z['task_completion_exact95'][0] for z in sub];thi=[z['task_completion_exact95'][1]-z['task_completion_rate'] for z in sub];ax.errorbar(x,yt,yerr=[tlo,thi],ls='--',marker='x',alpha=.75,color=COL[reg],label=f'{reg}: task completion (exact CI)',capsize=2)
 ax.set(title=f'ρ = {rho}',xlabel='Emulator accuracy q',ylim=(-.03,1.03));ax.grid(alpha=.2)
axs[0].set_ylabel('Cue-correct success (exact 95% CI)');handles,legend_labels=axs[-1].get_legend_handles_labels();fig.legend(handles,legend_labels,loc='lower center',bbox_to_anchor=(.5,.01),ncol=2,frameon=False);fig.suptitle('F2. Emulator dose–response',y=.98);fig.tight_layout(rect=[0,.16,1,.92]);fig.savefig(FIG/'F2_emulator_dose_response.png');fig.savefig(FIG/'F2_emulator_dose_response.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(5.5,3.5));
for q in sorted(set(x['q'] for x in cell_rows)):
 c=next((x for x in cell_rows if x['q']==q and x['rho']==1 and x['regime']=='cal'),None);f=next((x for x in cell_rows if x['q']==q and x['rho']==1 and x['regime']=='flat'),None)
 if c and f:
  rd=f['rate']-c['rate'];lo,hi=confint_proportions_2indep(f['successes'],f['n'],c['successes'],c['n'],method='newcomb');ax.errorbar(q,rd,yerr=[[rd-lo],[hi-rd]],fmt='o',color='#CC79A7',capsize=2)
ax.axhline(0,color='black',lw=.8);ax.set(xlabel='q',ylabel='Risk difference (flat − calibrated)',title='F3. Calibration contrast, ρ=1');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(FIG/'F3_calibration_crossover.png');fig.savefig(FIG/'F3_calibration_crossover.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8,3.4));
for q in [.7,.8,.9]:
 sub=[x for x in cell_rows if x['q']==q and x['regime']=='cal'];sub.sort(key=lambda z:-z['rho']);slo=[x['rate']-x['exact95'][0] for x in sub];shi=[x['exact95'][1]-x['rate'] for x in sub];axs[0].errorbar([x['rho'] for x in sub],[x['rate'] for x in sub],yerr=[slo,shi],marker='o',label=f'q={q}',capsize=2);flo=[x['false_grasp_rate']-x['false_grasp_exact95'][0] for x in sub];fhi=[x['false_grasp_exact95'][1]-x['false_grasp_rate'] for x in sub];axs[1].errorbar([x['rho'] for x in sub],[x['false_grasp_rate'] for x in sub],yerr=[flo,fhi],marker='s',label=f'q={q}',capsize=2)
axs[0].set(xlabel='Persistence ρ',ylabel='Cue-correct success',title='Success');axs[0].legend(frameon=False);axs[1].set(xlabel='Persistence ρ',ylabel='False-grasp rate',title='False grasp');axs[1].legend(frameon=False);fig.suptitle('F4. Persistence and false-grasp outcomes');fig.tight_layout();fig.savefig(FIG/'F4_persistence_false_grasp.png');fig.savefig(FIG/'F4_persistence_false_grasp.pdf');plt.close(fig)
# F5/F6 real decoder panel is explicitly marked blocked if files absent.
if (RES/'decoder_quality_R1.json').exists():
 Q=json.load(open(RES/'decoder_quality_R1.json'));items=list(Q['variants'].items());fig,axs=plt.subplots(1,2,figsize=(11,4))
 labels=[x[0] for x in items];ba=[x[1]['balanced_accuracy'] for x in items];lo=[x[1]['balanced_accuracy']-x[1]['balanced_accuracy_exact95'][0] for x in items];hi=[x[1]['balanced_accuracy_exact95'][1]-x[1]['balanced_accuracy'] for x in items]
 axs[0].errorbar(range(len(items)),ba,yerr=[lo,hi],fmt='o',capsize=3,color='#0072B2');axs[0].set_xticks(range(len(items)),labels,rotation=45,ha='right');axs[0].set(ylabel='Pooled balanced accuracy (exact 95% CI)',title='Held-out quality');axs[0].axhline(.5,color='gray',ls='--')
 for name,row in items:
  rb=row['reliability_bins'];axs[1].plot([x['mean_confidence'] for x in rb],[x['accuracy'] for x in rb],marker='o',label=name,alpha=.8)
 axs[1].plot([.5,1],[.5,1],color='black',ls='--');axs[1].set(xlim=(.5,1),ylim=(0,1),xlabel='Mean confidence',ylabel='Accuracy',title='Reliability');axs[1].legend(fontsize=7,ncol=2,frameon=False);fig.suptitle('F5. Real-decoder quality (D5 is within-subject reference)');fig.tight_layout();fig.savefig(FIG/'F5_real_decoder_quality.png');fig.savefig(FIG/'F5_real_decoder_quality.pdf');plt.close(fig)
 qeq_rows=R1.get('q_eq',[])
 if qeq_rows:
  fig,ax=plt.subplots(figsize=(7,4))
  for reg in ['cal','flat']:
   sub=sorted([x for x in cell_rows if x['rho']==1 and x['regime']==reg],key=lambda z:z['q']);ax.plot([x['q'] for x in sub],[x['rate'] for x in sub],marker='o',label=f'{reg} emulator')
  for x in qeq_rows:ax.errorbar(x['q_eq'],x['observed_success'],xerr=[[x['q_eq']-x['bootstrap95'][0]],[x['bootstrap95'][1]-x['q_eq']]],fmt='s',capsize=2,label=x['variant'])
  ax.set(xlabel='Accuracy / q-equivalent',ylabel='Cue-correct success',title='F6. Real decoders on emulator curve (EXPLORATORY)');ax.legend(fontsize=7,ncol=2,frameon=False);fig.tight_layout();fig.savefig(FIG/'F6_real_on_emulator_curve.png');fig.savefig(FIG/'F6_real_on_emulator_curve.pdf');plt.close(fig)
 else:
  fig,ax=plt.subplots(figsize=(7,3));ax.text(.5,.5,'q-equivalent mapping not authorized: WP5 confirmatory gate not passed or decoder outcomes unavailable',ha='center',va='center',wrap=True);ax.set_axis_off();ax.set_title('F6. Equivalent accuracy (NOT ESTIMATED)');fig.savefig(FIG/'F6_real_on_emulator_curve.png');fig.savefig(FIG/'F6_real_on_emulator_curve.pdf');plt.close(fig)
else:
 for n,title in [('F5_real_decoder_quality','F5. Real-decoder quality (WP5 unavailable)'),('F6_real_on_emulator_curve','F6. Equivalent accuracy (WP5 unavailable)')]:
  fig,ax=plt.subplots(figsize=(7,3));ax.text(.5,.5,'WP5 pending / blocked: EEGMMIDB acquisition and integrity validation',ha='center',va='center',wrap=True);ax.set_axis_off();ax.set_title(title);fig.savefig(FIG/f'{n}.png');fig.savefig(FIG/f'{n}.pdf');plt.close(fig)
# F7 sensitivity heatmap if present.
if sout and sensitivity_integrity.get('interpretation_allowed'):
 S=pd.DataFrame(sout);fig,axs=plt.subplots(2,4,figsize=(12,6),sharex=True,sharey=True)
 for ax,(q,reg) in zip(axs.flat,[(q,r) for q in [.6,.7,.8,.9] for r in ['cal','flat']]):
  z=S[(S.q==q)&(S.regime==reg)].pivot(index='threshold',columns='confirmation_windows',values='rate').sort_index(ascending=False);im=ax.imshow(z.to_numpy(),vmin=0,vmax=1,aspect='auto',cmap='viridis');ax.set_title(f'q={q}, {reg}');ax.set_xticks(range(len(z.columns)),z.columns);ax.set_yticks(range(len(z.index)),[f'{v:.2f}' for v in z.index]);ax.set_xlabel('' );ax.set_ylabel('' )
 fig.supxlabel('Confirmation windows',y=.04);fig.supylabel('Confidence threshold',x=.025);fig.suptitle('F7. Sensitivity heatmaps (Arm S)',y=.97);fig.subplots_adjust(left=.08,right=.88,bottom=.14,top=.87,wspace=.18,hspace=.3);cax=fig.add_axes([.91,.2,.022,.62]);fig.colorbar(im,cax=cax,label='cue-correct success');fig.savefig(FIG/'F7_sensitivity_heatmaps.png',bbox_inches='tight');fig.savefig(FIG/'F7_sensitivity_heatmaps.pdf',bbox_inches='tight');plt.close(fig)
# F8 regression control vs ceiling.
fig,ax=plt.subplots(figsize=(5,3.5));x0count=int(json.load(open(RES/'PREFLIGHT.json'))['checks']['X0_sparse_cadence_control'].get('successes',0));counts=[x0count,100];rates=[x/100 for x in counts];cis=[exact(x,100) for x in counts];ax.bar(['X0 C1 sparse','C2 oracle'],rates,color=['#D55E00','#009E73']);ax.errorbar([0,1],rates,yerr=[[rates[i]-cis[i][0] for i in range(2)],[cis[i][1]-rates[i] for i in range(2)]],fmt='none',ecolor='black',capsize=4);ax.set(ylabel='Cue-correct successes / 100 (exact 95% CI)',ylim=(0,1),title='F8. Regression control vs C2 ceiling');fig.tight_layout();fig.savefig(FIG/'F8_X0_vs_oracle.png');fig.savefig(FIG/'F8_X0_vs_oracle.pdf');plt.close(fig)
print('ANALYSIS_JSON_AND_FIGURES_DONE')
