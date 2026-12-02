"""Independent recomputation of P6 headline numbers from Evidence v1.1 raw episode CSVs.
Usage: python audit_recompute.py <path-to-extracted-evidence>/results"""
import sys,math,json,pandas as pd,numpy as np
from scipy import stats
import statsmodels.api as sm, statsmodels.formula.api as smf
R=sys.argv[1].rstrip('/')+'/'
E=pd.read_csv(R+'emulator_episodes.csv'); Rl=pd.read_csv(R+'real_episodes.csv'); S=pd.read_csv(R+'sensitivity_episodes.csv')
print('episodes: E=%d R1=%d S=%d total=%d'%(len(E),len(Rl),len(S),len(E)+len(Rl)+len(S)))
def ca(k,n,s):
    k,n,s=map(lambda a:np.array(a,float),(k,n,s)); N=n.sum();P=k.sum();m=(n*s).sum()/N
    v=(P/N)*(1-P/N)*(n*(s-m)**2).sum(); z=(k@s-P*m)/math.sqrt(v); return z,2*stats.norm.sf(abs(z))
print('\nH-E4 (calibrated, scores = rho; z>0 => success rises with rho)')
ps=[]
for q in (.7,.8,.9):
    g=E[(E.q==q)&(E.regime=='cal')].groupby('rho').agg(k=('cue_correct_success','sum'),n=('cue_correct_success','count'),fg=('false_grasp','mean')).sort_index(ascending=False)
    z,p=ca(g.k,g.n,g.index); ps.append(p); print(q,dict(g.k),'z=%.3f p=%.4g'%(z,p),'false_grasp%',(g.fg*100).round(1).to_dict())
order=np.argsort(ps); holm=[None]*3; run=0
for r,i in enumerate(order): run=max(run,min(1,ps[i]*(3-r))); holm[i]=run
print('Holm(3 q-levels):',[float('%.4g'%h) for h in holm])
print('\nR1 table (cue-correct / task completion / false grasp / miss, %) and slot-level gate pass')
Rl['slot']=((Rl.decoy_confidence>=.75).astype(int)+(Rl.grasp_confidence>=.75).astype(int))/2
t=Rl.groupby(['decoder','variant']).agg(cue=('cue_correct_success','mean'),tc=('task_completion','mean'),fg=('false_grasp','mean'),miss=('miss','mean'),gate=('slot','mean'),subj=('subject','nunique'))
print((t*[100,100,100,100,100,1]).round(2).to_string())
print('\nP3 chance-matched floor a(1-a), a=P(confident CLOSE)')
for (d,v),g in Rl.groupby(['decoder','variant']):
    a=(((g.decoy_label=='CLOSE')&(g.decoy_confidence>=.75)).sum()+((g.grasp_label=='CLOSE')&(g.grasp_confidence>=.75)).sum())/(2*len(g))
    print(d,v,'a=%.4f floor=%.2f%% obs=%.2f%% excess=%+.2f pp'%(a,a*(1-a)*100,g.cue_correct_success.mean()*100,(g.cue_correct_success.mean()-a*(1-a))*100))
d=Rl[(Rl.variant=='raw')&(Rl.decoder.isin(['D1','D2','D3','D4']))].copy(); d['y']=d.cue_correct_success.astype(int)
m=smf.gee('y ~ C(decoder)',groups='subject',data=d,family=sm.families.Binomial(),cov_struct=sm.cov_struct.Exchangeable()).fit()
b=m.params.values[1:];V=m.cov_params().values[1:,1:];chi=float(b@np.linalg.solve(V,b))
print('\nH-R1 GEE Wald chi2(3)=%.3f p=%.3g n=%d clusters=%d'%(chi,stats.chi2.sf(chi,3),len(d),d.subject.nunique()))
