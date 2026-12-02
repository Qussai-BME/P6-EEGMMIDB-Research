"""Participant-cluster bootstrap CIs for pooled balanced accuracy (epoch-level predictions).
Usage: python ba_cluster_bootstrap.py <evidence>/results <out.csv>   (10,000 resamples, seed 20261128)"""
import sys,numpy as np,pandas as pd
P=pd.read_csv(sys.argv[1].rstrip('/')+'/epoch_predictions.csv'); rng=np.random.default_rng(20261128); rows=[]
for (dec,var),g in P.groupby(['decoder','variant']):
    s=g.subject.unique(); idx={k:i for i,k in enumerate(s)}
    t1=np.array([((x.label_true=='T1').sum(),((x.label_true=='T1')&(x.prediction=='T1')).sum()) for _,x in g.groupby('subject')])
    t2=np.array([((x.label_true=='T2').sum(),((x.label_true=='T2')&(x.prediction=='T2')).sum()) for _,x in g.groupby('subject')])
    def ba(ii): return 0.5*(t1[ii,1].sum()/t1[ii,0].sum()+t2[ii,1].sum()/t2[ii,0].sum())
    full=ba(np.arange(len(s))); bs=np.array([ba(rng.integers(0,len(s),len(s))) for _ in range(10000)])
    rows.append(dict(decoder=dec,variant=var,n_participants=len(s),balanced_accuracy=round(full,3),cluster_boot_lo=round(np.percentile(bs,2.5),3),cluster_boot_hi=round(np.percentile(bs,97.5),3)))
pd.DataFrame(rows).to_csv(sys.argv[2],index=False)
