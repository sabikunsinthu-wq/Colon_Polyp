"""Plots of the paper (Figs. 3, S2-S6) from paper_results/retrain_2026."""
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.ticker
R=os.path.join(ROOT,'paper_results','retrain_2026','summary')+'/'
OUT=os.path.join(ROOT,'paper_figures','out')+'/'; os.makedirs(OUT,exist_ok=True)
BLUE,ORANGE,AQUA='#2a78d6','#eb6834','#1baf7a'
INK,INK2,GRID='#0b0b0b','#52514e','#dddcd8'
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':9,'axes.titlesize':9.5,'axes.labelsize':9,
 'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':8.5,'axes.edgecolor':INK2,'axes.linewidth':0.6,'text.color':INK,
 'axes.labelcolor':INK,'xtick.color':INK2,'ytick.color':INK2,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.5,
 'axes.axisbelow':True,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':300})
DS=['Kvasir-SEG','CVC-ColonDB','ETIS-LaribPolypDB','CVC-300']
SH={'Kvasir-SEG':'Kvasir-SEG','CVC-ColonDB':'CVC-ColonDB','ETIS-LaribPolypDB':'ETIS','CVC-300':'CVC-300'}
res=pd.read_csv(R+'results_per_seed.csv'); print(res.dataset.unique())
def save(fig,name):
    fig.savefig(OUT+name+'.pdf',bbox_inches='tight'); fig.savefig(OUT+name+'.png',bbox_inches='tight',dpi=300); plt.close(fig)

# ---- Fig A: Dice and IoU per dataset, no TTA vs TTA, seeds as dots
fig,axs=plt.subplots(2,1,figsize=(6.5,5.0),sharex=True)
for ax,met,lab in zip(axs,['dice','iou'],['Dice','IoU']):
    for k,(tta,col,off) in enumerate([(False,BLUE,-0.18),(True,ORANGE,0.18)]):
        for i,d in enumerate(DS):
            v=res[(res.dataset==d)&(res.tta==tta)][met].values
            ax.bar(i+off,v.mean(),width=0.32,color=col,alpha=0.9,zorder=2,label=('without TTA' if not tta else 'with TTA') if i==0 else None,edgecolor='white',linewidth=0.6)
            ax.scatter(np.full(len(v),i+off),v,s=9,color=INK,zorder=3,linewidths=0)
            ax.text(i+off,v.max()+0.012,f'{v.mean():.3f}',ha='center',va='bottom',fontsize=8,color=INK)
    ax.set_xticks(range(len(DS))); ax.set_xticklabels([SH[d] for d in DS]); ax.set_ylim(0.6,1.04); ax.set_ylabel(lab); ax.grid(axis='x',visible=False)
axs[0].legend(loc='upper right',frameon=False,ncol=2,handlelength=1.2)
axs[0].set_title('(a) Dice',loc='left'); axs[1].set_title('(b) IoU',loc='left')
fig.tight_layout(h_pad=1.0); save(fig,'fig_dice_iou')

# ---- Fig B: comparison with published methods (dot plot, 3 panels)
cp=pd.read_csv(R+'comparison_published.csv')
pub=cp.iloc[:5].copy(); cols=['Kvasir-SEG','CVC-ColonDB','ETIS']
for c in cols: pub[c]=pub[c].astype(float)
ours={d:res[(res.dataset==dd)&(~res.tta)].dice.values for d,dd in zip(cols,['Kvasir-SEG','CVC-ColonDB','ETIS-LaribPolypDB'])}
order=pub.method.tolist()
fig,axs=plt.subplots(1,3,figsize=(6.5,2.9),sharey=True)
for ax,c in zip(axs,cols):
    y=np.arange(len(order)+1)[::-1]
    for yi,m in zip(y[1:],order):
        v=pub.loc[pub.method==m,c].values[0]; ax.hlines(yi,0.5,v,color=GRID,lw=1,zorder=1); ax.scatter(v,yi,s=26,color=BLUE,zorder=3)
        ax.text(v+0.012,yi,f'{v:.3f}',va='center',fontsize=8,color=INK2)
    o=ours[c]; ax.hlines(y[0],0.5,o.mean(),color=GRID,lw=1,zorder=1)
    ax.scatter(o,np.full(3,y[0]),s=9,color=ORANGE,alpha=0.6,zorder=3,linewidths=0); ax.scatter(o.mean(),y[0],s=34,color=ORANGE,zorder=4,marker='D')
    ax.text(o.max()+0.012,y[0],f'{o.mean():.3f}',va='center',fontsize=8,color=INK)
    ax.set_xlim({'Kvasir-SEG':0.86,'CVC-ColonDB':0.66,'ETIS':0.58}[c],{'Kvasir-SEG':0.96,'CVC-ColonDB':0.88,'ETIS':0.89}[c])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.2f')); ax.set_title(c,loc='left'); ax.set_xlabel('Dice'); ax.grid(axis='y',visible=False)
axs[0].set_yticks(y); axs[0].set_yticklabels(['BAMSF-Net (ours)']+order)
for t in axs[0].get_yticklabels():
    if t.get_text().startswith('BAMSF'): t.set_fontweight('bold'); t.set_color(INK)
fig.tight_layout(w_pad=0.8); save(fig,'fig_compare')

# ---- Fig C: margin over ADSNet, forest plot
rb=pd.read_csv(R+'robustness_vs_adsnet.csv')
import re
fig,ax=plt.subplots(figsize=(5.2,3.1))
labels=[];
rows=rb.iloc[::-1].reset_index(drop=True)
for i,r in rows.iterrows():
    lo,hi=[float(x) for x in re.findall(r'[-+]?\d*\.\d+',r.ci95_margin)]
    sig=r.p_holm<0.05
    ax.hlines(i,lo,hi,color=(ORANGE if sig else INK2),lw=1.6,zorder=2)
    ax.scatter(r.margin,i,s=30,color=(ORANGE if sig else INK2),zorder=3,marker='D' if sig else 'o')
    labels.append(f"{SH[r.dataset]}, {'TTA' if r.tta else 'no TTA'}")
    ax.text(0.0875,i,f"{r.p_holm:.3f}",va='center',ha='right',fontsize=8,color=INK)
ax.axvline(0,color=INK,lw=0.8,zorder=1); ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels)
ax.set_xlim(-0.02,0.09); ax.set_xlabel('Dice margin over ADSNet (95% CI)'); ax.grid(axis='y',visible=False)
ax.text(0.0875,len(rows)-0.35,'$p_{Holm}$',ha='right',fontsize=8.5,color=INK2)
ax.set_ylim(-0.6,len(rows)-0.1)
save(fig,'fig_margin')

# ---- Fig D: ablation, dots per seed, 3 panels
ab=pd.read_csv(R+'ablation_per_seed.csv'); VN={'full':'Full model','no_edge':'No boundary head','no_csaf':'No CSAF','no_tricks':'No training tricks'}
fig,axs=plt.subplots(1,3,figsize=(6.5,2.8),sharey=True); vs=['full','no_edge','no_csaf','no_tricks']
for ax,d in zip(axs,['Kvasir-SEG','CVC-ColonDB','ETIS-LaribPolypDB']):
    for yi,v in zip(range(len(vs))[::-1],vs):
        x=ab[(ab.dataset==d)&(ab.variant==v)].dice.values; col=ORANGE if v=='full' else BLUE
        ax.hlines(yi,x.min(),x.max(),color=col,lw=1.2,alpha=0.7); ax.scatter(x,np.full(len(x),yi),s=10,color=col,alpha=0.7,linewidths=0,zorder=3)
        ax.scatter(x.mean(),yi,s=36,color=col,marker='D',zorder=4); ax.text(x.mean(),yi+0.2,f'{x.mean():.3f}',fontsize=8,color=INK,va='bottom',ha='center')
    ax.set_ylim(-0.5,len(vs)-0.4); ax.set_title(SH[d],loc='left'); ax.set_xlabel('Dice'); ax.grid(axis='y',visible=False)
axs[0].set_yticks(range(len(vs))[::-1]); axs[0].set_yticklabels([VN[v] for v in vs])
fig.tight_layout(w_pad=1.0); save(fig,'fig_ablation_dots')

# ---- Fig E: Grad-CAM faithfulness, full model vs no boundary head (deletion and insertion AUC per seed)
gc=pd.read_csv(R+'gradcam_summary.csv')
G3=['Kvasir-SEG','CVC-ColonDB','ETIS-LaribPolypDB']; MODELS=[('improved','Full',BLUE),('abl_no_edge','No BH',ORANGE)]
fig,axs=plt.subplots(2,1,figsize=(6.5,5.6))
for ax,(a,b,ttl,pcol) in zip(axs,[('del_auc_cam','del_auc_rand','(a) Deletion AUC (Grad-CAM lower than random = faithful)','p_deletion'),
                                   ('ins_auc_cam','ins_auc_rand','(b) Insertion AUC (Grad-CAM higher than random = faithful)','p_insertion')]):
    for i,d in enumerate(G3):
        for j,(m,lab,col) in enumerate(MODELS):
            c=i+(-0.2 if j==0 else 0.2); s=gc[(gc.dataset==d)&(gc.model==m)].sort_values('seed')
            for off,(cc,key,ll) in zip((-0.07,0.07),[(AQUA,b,'Random order'),(col,a,f'Grad-CAM, {"full model" if j==0 else "no boundary head"}')]):
                ax.scatter(np.full(len(s),c+off),s[key],s=14,color=cc,zorder=3,linewidths=0,label=ll if (i==0 and (j==0 or key==a)) else None)
                ax.hlines(s[key].mean(),c+off-0.06,c+off+0.06,color=cc,lw=2,zorder=2)
            for _,r in s.iterrows(): ax.plot([c-0.07,c+0.07],[r[b],r[a]],color=GRID,lw=0.8,zorder=1)
            ax.text(c,0.19,f'{lab}\n{int((s[pcol]<0.05).sum())}/3',ha='center',va='bottom',fontsize=7.5,color=INK2)
    ax.set_xticks(range(3)); ax.set_xticklabels([SH[d] for d in G3]); ax.set_ylim(0.17,1.03); ax.set_ylabel('AUC')
    ax.set_title(ttl,loc='left',fontsize=9); ax.grid(axis='x',visible=False); ax.tick_params(axis='x',pad=2)
axs[0].legend(loc='lower center',bbox_to_anchor=(0.5,1.08),frameon=False,ncol=3,handletextpad=0.2,columnspacing=1.0,fontsize=8)
fig.tight_layout(h_pad=1.2); save(fig,'fig_faithfulness_new')

# ---- Fig S2: training curves of the four configurations
P=os.path.join(ROOT,'paper_results','retrain_2026','per_run')+'/'
CFG=[('improved','Full model'),('abl_no_edge','No boundary head'),('abl_no_csaf','No CSAF'),('abl_no_tricks','No training tricks')]
CC={'improved':ORANGE,'abl_no_edge':BLUE,'abl_no_csaf':AQUA,'abl_no_tricks':'#7a5fb0'}
fig,ax=plt.subplots(1,2,figsize=(6.5,2.6))
for t,lab in CFG:
    for s in (0,1,2):
        d=pd.read_csv(P+f'training_log_{t}_seed{s}.csv')
        ax[0].plot(d.epoch,d.train_loss,color=CC[t],lw=0.9,alpha=0.85,label=lab if s==0 else None)
        ax[1].plot(d.epoch,d.val_dice_kvasir,color=CC[t],lw=0.9,alpha=0.85)
ax[0].set_ylabel('Training loss'); ax[1].set_ylabel('Dice, Kvasir-SEG test images'); ax[1].set_ylim(0.85,0.945)
for a in ax: a.set_xlabel('Epoch')
ax[0].legend(frameon=False,fontsize=7.5); ax[0].set_title('(a) Training loss',loc='left'); ax[1].set_title('(b) Dice (monitoring only)',loc='left')
fig.tight_layout(); save(fig,'fig_training_curves_new')
print('figs done')
