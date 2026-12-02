"""P3 chance-floor sensitivity. Usage: python p3_floor_sensitivity.py <evidence>/results <out.csv>
Floor A: pooled a(1-a) (original post-hoc floor). Floor B: participant-level a_s(1-a_s), weighted by episodes
(chance with heterogeneous confident-CLOSE rates). Floor C: participant-level class-specific product pg*(1-pd)
(no-pair-interaction benchmark; NOT a chance floor because it embeds class-specific discrimination).
Participant-cluster bootstrap (10,000 resamples, seed 20261128) for the excess under A and B."""
import sys,numpy as np,pandas as pd
R=pd.read_csv(sys.argv[1].rstrip('/')+'/real_episodes.csv'); rng=np.random.default_rng(20261128); rows=[]
for (dec,var),g in R.groupby(['decoder','variant']):
    g=g.copy(); g['dq']=((g.decoy_label=='CLOSE')&(g.decoy_confidence>=.75)).astype(float); g['gq']=((g.grasp_label=='CLOSE')&(g.grasp_confidence>=.75)).astype(float); g['y']=g.cue_correct_success.astype(float)
    s=g.groupby('subject').agg(dq=('dq','mean'),gq=('gq','mean'),y=('y','mean'),n=('y','size'))
    sa=(s.dq+s.gq)/2; Bf=(sa*(1-sa)).values; C=(s.gq*(1-s.dq)).values; y=s.y.values; n=s.n.values; dq=s.dq.values; gq=s.gq.values
    def est(idx):
        w=n[idx]/n[idx].sum(); a=((dq[idx]*w).sum()+(gq[idx]*w).sum())/2; return (y[idx]*w).sum(),a*(1-a),(Bf[idx]*w).sum(),(C[idx]*w).sum()
    full=est(np.arange(len(s))); bs=np.array([est(rng.integers(0,len(s),len(s))) for _ in range(10000)])
    exA=bs[:,0]-bs[:,1]; exB=bs[:,0]-bs[:,2]
    rows.append(dict(decoder=dec,variant=var,observed_pct=full[0]*100,floorA_pct=full[1]*100,excessA_pp=(full[0]-full[1])*100,excessA_lo=np.percentile(exA,2.5)*100,excessA_hi=np.percentile(exA,97.5)*100,
        floorB_pct=full[2]*100,excessB_pp=(full[0]-full[2])*100,excessB_lo=np.percentile(exB,2.5)*100,excessB_hi=np.percentile(exB,97.5)*100,floorC_pct=full[3]*100,excessC_pp=(full[0]-full[3])*100))
pd.DataFrame(rows).round(2).to_csv(sys.argv[2],index=False)
