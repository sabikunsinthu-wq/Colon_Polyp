import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Builds Fig. 2 (predictions) and Fig. 6 (Grad-CAM) by cropping panels from the figures written by
# scripts/03_explain_llm.py (seed 0, full model; rows = 2 best, 2 median, 2 worst of the 60 audited images by Dice).
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
P=os.path.join(ROOT,'paper_results','retrain_2026','per_run')+'/'; OUTD=os.path.join(ROOT,'paper_figures','out'); os.makedirs(OUTD,exist_ok=True)
COLS=[(64,384),(404,725),(745,1066),(1086,1406)]
ROWS=[(83,403),(420,740),(757,1077),(1094,1414),(1431,1751),(1768,2089)]
plt.rcParams.update({'font.family':'STIXGeneral','font.size':9})
def crop(ds,row,col):
    im=Image.open(P+f'gradcam_improved_{ds}.jpg').convert('RGB')
    (x0,x1),(y0,y1)=COLS[col],ROWS[row]; return np.asarray(im.crop((x0+2,y0+2,x1-2,y1-2)))
def dice(ds):
    x=pd.read_csv(P+'explain_metrics_improved_seed0.csv'); v=np.sort(x[x.dataset==ds].dice.values)[::-1]; n=len(v)
    return [v[i] for i in (0,1,n//2-1,n//2,n-2,n-1)]
SH={'Kvasir-SEG':'Kvasir-SEG','CVC-ColonDB':'CVC-ColonDB','ETIS-LaribPolypDB':'ETIS'}
# Fig 2: ColonDB and ETIS, best / median / worst; image, ground truth, prediction
fig,axs=plt.subplots(3,7,figsize=(9.6,4.3),gridspec_kw={'width_ratios':[1,1,1,0.12,1,1,1]})
for g,ds in enumerate(['CVC-ColonDB','ETIS-LaribPolypDB']):
    dv=dice(ds)
    for r,(row,lab) in enumerate([(0,'best'),(2,'median'),(5,'worst')]):
        for c in range(3):
            ax=axs[r,c+4*g]; ax.imshow(crop(ds,row,c)); ax.set_xticks([]); ax.set_yticks([])
            if r==0: ax.set_title(['image','ground truth','prediction'][c],fontsize=9)
            if c==0: ax.set_ylabel(f'{lab}\nDice {dv[row]:.2f}',fontsize=8.5)
    axs[0,1+4*g].text(0.5,1.28,f'{SH[ds]} (seed 0)',transform=axs[0,1+4*g].transAxes,ha='center',fontsize=10)
for r in range(3): axs[r,3].axis('off')
fig.tight_layout(w_pad=0.3,h_pad=0.4); fig.savefig(os.path.join(OUTD,'fig_predictions_wide.png'),dpi=250,bbox_inches='tight',facecolor='white'); plt.close(fig)
# Fig 6: Grad-CAM, median (left) and worst (right) per dataset; image, Grad-CAM, prediction
fig,axs=plt.subplots(3,7,figsize=(9.6,4.3),gridspec_kw={'width_ratios':[1,1,1,0.12,1,1,1]})
for g,(row,lab) in enumerate([(2,'median'),(5,'worst')]):
    for r,ds in enumerate(['Kvasir-SEG','CVC-ColonDB','ETIS-LaribPolypDB']):
        dv=dice(ds)
        for c,src in enumerate([0,3,2]):
            ax=axs[r,c+4*g]; ax.imshow(crop(ds,row,src)); ax.set_xticks([]); ax.set_yticks([])
            if r==0: ax.set_title(['image','Grad-CAM (white: ground truth)','prediction'][c],fontsize=8.5)
            if c==0: ax.set_ylabel(f'{SH[ds]}\n{lab}, Dice {dv[row]:.2f}',fontsize=8)
for r in range(3): axs[r,3].axis('off')
fig.tight_layout(w_pad=0.3,h_pad=0.4); fig.savefig(os.path.join(OUTD,'fig_gradcam_wide.png'),dpi=250,bbox_inches='tight',facecolor='white'); plt.close(fig)
# Fig S6: explanation cards (trim right margin)
im=Image.open(P+'explanation_cards_improved_seed0.png').convert('RGB'); a=np.asarray(im); nz=np.where((a<240).any(axis=2).any(axis=0))[0]
im.crop((max(nz.min()-10,0),0,min(nz.max()+15,im.width),im.height)).save(os.path.join(OUTD,'fig_explanations.png'))
print('ok')
