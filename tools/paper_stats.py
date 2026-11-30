"""Recompute the statistics reported in the paper (main results, margin over ADSNet with Holm correction,
ablation with Welch tests) from the per-run CSVs in paper_results/retrain_2026/per_run."""
import pandas as pd, numpy as np, glob, json
from scipy import stats
import os, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P=os.path.join(ROOT,'paper_results','retrain_2026','per_run')+'/'; D=os.path.join(ROOT,'paper_results','retrain_2026','summary')+'/'
DS3=['Kvasir-SEG','CVC-ColonDB','ETIS-LaribPolypDB']
def holm(p):
    p=np.asarray(p,float); o=np.argsort(p); n=len(p); out=np.empty(n); m=0
    for r,i in enumerate(o): m=max(m,min(1,(n-r)*p[i])); out[i]=m
    return out
# ---- per-seed results (full model), long format like r2/results_per_seed.csv
rows=[]
for s in (0,1,2):
    f=pd.read_csv(P+f'final_results_improved_seed{s}.csv')
    for _,r in f.iterrows():
        rows.append(dict(seed=s,dataset=r.dataset,tta=False,dice=r.dice_no_tta,iou=r.iou_no_tta,n_images=r.n_images))
        rows.append(dict(seed=s,dataset=r.dataset,tta=True,dice=r.dice,iou=r.iou,n_images=r.n_images))
h=pd.read_csv(P+'heldout_results.csv'); print(h.head(12))
for _,r in h[h.dataset.str.startswith('CVC-300')].iterrows():
    rows.append(dict(seed=int(r.seed),dataset='CVC-300',tta=bool(r.tta),dice=r.dice,iou=r.iou,n_images=int(r.n)))
res=pd.DataFrame(rows); res.to_csv(D+'results_per_seed.csv',index=False)
summ=res.groupby(['dataset','tta']).agg(dice_mean=('dice','mean'),dice_std=('dice','std'),iou_mean=('iou','mean'),iou_std=('iou','std'),n=('n_images','first')).reset_index()
summ.to_csv(D+'results_summary.csv',index=False); print(summ.round(4).to_string())
# ---- ADSNet comparison
ADS={'Kvasir-SEG':0.920,'CVC-ColonDB':0.815,'ETIS-LaribPolypDB':0.798}
rb=[]
for d in DS3:
    for tta in (False,True):
        x=res[(res.dataset==d)&(res.tta==tta)].sort_values('seed').dice.values
        t=stats.ttest_1samp(x,ADS[d],alternative='greater')
        m=x.mean()-ADS[d]; se=x.std(ddof=1)/np.sqrt(3); q=stats.t.ppf(0.975,2)
        rb.append(dict(dataset=d,tta=tta,ours=f'{x.mean():.3f} ± {x.std(ddof=1):.3f}',adsnet=ADS[d],margin=round(m,4),
          ci95_margin=f'[{m-q*se:+.3f}, {m+q*se:+.3f}]',seeds_above=f'{int((x>ADS[d]).sum())}/3',p_one_sided=t.pvalue))
rb=pd.DataFrame(rb); rb['p_holm']=holm(rb.p_one_sided); rb.to_csv(D+'robustness_vs_adsnet.csv',index=False); print(rb.round(4).to_string())
# ---- ablation
TAG={'full':'improved','no_edge':'abl_no_edge','no_csaf':'abl_no_csaf','no_tricks':'abl_no_tricks'}
ab=[]
for v,t in TAG.items():
    for s in (0,1,2):
        f=pd.read_csv(P+f'final_results_{t}_seed{s}.csv')
        for _,r in f.iterrows(): ab.append(dict(variant=v,seed=s,dataset=r.dataset,dice=r.dice_no_tta,iou=r.iou_no_tta,dice_tta=r.dice,iou_tta=r.iou))
ab=pd.DataFrame(ab); ab.to_csv(D+'ablation_per_seed.csv',index=False)
out=[]
for metric in ['dice','dice_tta']:
    for d in DS3:
        full=ab[(ab.dataset==d)&(ab.variant=='full')].sort_values('seed')[metric].values
        for v in TAG:
            x=ab[(ab.dataset==d)&(ab.variant==v)].sort_values('seed')[metric].values
            p=np.nan if v=='full' else stats.ttest_ind(full,x,equal_var=False).pvalue
            out.append(dict(metric=metric,dataset=d,variant=v,mean=x.mean(),std=x.std(ddof=1),delta=x.mean()-full.mean(),welch_p=p))
out=pd.DataFrame(out); out['p_holm']=np.nan
for m in ['dice','dice_tta']:
    idx=out[(out.metric==m)&(out.variant!='full')].index; out.loc[idx,'p_holm']=holm(out.loc[idx,'welch_p'])
out.to_csv(D+'ablation_stats.csv',index=False); print(out.round(4).to_string())
cmp=pd.read_csv(D+'ablation_summary.csv'); print('notebook ablation summary (dice_no_tta):'); print(cmp[cmp.metric=='dice_no_tta'].round(4).to_string())
