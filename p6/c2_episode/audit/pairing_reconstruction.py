"""Independent reconstruction of the R1 episode pairing from the epoch manifest (no raw EDF needed).
Usage: python pairing_reconstruction.py <evidence_root>   (expects registry/epoch_manifest.csv, results/episode_mapping.csv, results/epoch_predictions.csv)
Rule (as recorded in run_wp5.py): pair the k-th T1 (decoy) with the k-th T2 (grasp) ordered by run then cue onset, per participant;
D1-D4: pooled R04/R08/R12; D5: R12 only, first seven pairs."""
import sys,pandas as pd
root=sys.argv[1].rstrip('/')+'/'
M=pd.read_csv(root+'registry/epoch_manifest.csv'); E=pd.read_csv(root+'results/episode_mapping.csv'); P=pd.read_csv(root+'results/epoch_predictions.csv')
M=M[M.subject.isin(set(E.subject))].copy(); M['run_n']=M.run.str[1:].astype(int)
def pair(df,runs=None,cap=None):
    out=[]
    for s,g in df.groupby('subject'):
        if runs: g=g[g.run.isin(runs)]
        t1=g[g.label=='T1'].sort_values(['run_n','cue_onset_s']); t2=g[g.label=='T2'].sort_values(['run_n','cue_onset_s'])
        for k in range(min(len(t1),len(t2),cap or 10**9)): out.append((s,k+1,t1.iloc[k].epoch_uid,t2.iloc[k].epoch_uid))
    return pd.DataFrame(out,columns=['subject','pair_index','decoy','grasp'])
ok=True
for name,dec,R in [('D1-D4',('D1','raw'),pair(M)),('D5',('D5','raw'),pair(M,['R12'],7))]:
    m=E[(E.decoder==dec[0])&(E.variant==dec[1])][['subject','pair_index','decoy_epoch_uid','grasp_epoch_uid']]
    j=R.merge(m,on=['subject','pair_index'],how='outer',indicator=True)
    same=(j._merge=='both').all() and (j.decoy==j.decoy_epoch_uid).all() and (j.grasp==j.grasp_epoch_uid).all()
    print(name,'rebuilt',len(R),'mapped',len(m),'identical' if same else 'MISMATCH'); ok&=bool(same)
p=P[(P.decoder=='D1')&(P.variant=='raw')].set_index('epoch_uid'); m=E[(E.decoder=='D1')&(E.variant=='raw')]
conf_ok=(abs(m.decoy_confidence.values-p.loc[m.decoy_epoch_uid,'confidence'].values).max()==0)
print('mapping confidences equal epoch_predictions (D1 raw, decoy slot):',conf_ok); sys.exit(0 if ok and conf_ok else 1)
