"""Static training diagnostic figure from epoch logs only."""
import os,sys
sys.dont_write_bytecode=True
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(HERE/'runs/mpl_cache')
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from registry import BASE,OUT,key
def main():
    old=pd.read_json(BASE/'runs/epochs.jsonl',lines=True);new=pd.read_json(OUT/'epochs.jsonl',lines=True)
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for col,kind in enumerate(['M4_Dense_Exact','M4_Cluster_Full']):
        tag=key('AQBeijing66','O2',2021,kind)
        for label,df,color in [('Original',old,'#b45309'),('Fixed protocol',new,'#0369a1')]:
            d=df[df.key==tag].sort_values('epoch')
            for row,metric in enumerate(['rec','val_mae']):
                use=d[d.epoch>0] if metric=='rec' else d
                axes[row,col].plot(use.epoch,use[metric],'-o',label=label,color=color,ms=4)
        for row,metric in enumerate(['Train reconstruction loss','Validation MAE']):
            ax=axes[row,col];ax.axvline(4.5,color='#64748b',ls='--',lw=1);ax.set(xlabel='Epoch',ylabel=metric,title=kind);ax.grid(alpha=.2);ax.legend(frameon=False)
    fig.suptitle('AQBeijing66 / O2 / seed 2021 — Stage 2 starts at epoch 5')
    fig.savefig(OUT/'tables/front_training_curves.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
