"""Plots for the mechanism and the paired ablation."""
import csv
import numpy as np
from report_figures import save, plt, ink, muted, teal, gray
from adaptive import bm, OUT, TEST, ROOT, case_path

def balls():
    images = bm.read_idx(ROOT/'datasets/MNIST/t10k-images-idx3-ubyte.gz',3)
    with np.load(case_path('test','MNIST',0)) as data:
        H = data['H']
        order = np.argsort(H,kind='stable')
        # Choose ranks before reading any ground truth.
        groups = [np.flatnonzero(data['owner']==order[round(q*(len(H)-1))]) for q in (.1,.9)]
        fig,ax = plt.subplots(figsize=(11.4,2.56))
        fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
        ax.axis('off')
        n = max(map(len,groups))
        ax.set(xlim=(-2.65,n+.05),ylim=(-.16,3.14))
        for j,ids in enumerate(groups):
            y = 1.95-1.61*j
            color = (ink,teal)[j]
            ax.text(-2.55,y+.57,['第 10 百分位','第 90 百分位'][j],
                    fontsize=13.2,weight='bold',color=color)
            ax.text(-2.55,y+.13,f'{len(ids)} 张  ·  均值 {data["coefficient"][ids].mean():.3f}',
                    fontsize=11.2,color=muted)
            for k,idx in enumerate(ids):
                ax.imshow(images[idx],cmap='gray',vmin=0,vmax=255,extent=(k+.03,k+.95,y,y+.92),
                          interpolation='nearest',aspect='auto')
                ax.text(k+.5,y-.09,f'{data["coefficient"][idx]:.2f}',ha='center',
                        va='top',color=color,fontsize=12.6)
        ax.axhline(1.46,lw=.85,color=gray)
        save(fig,'adaptive_balls')


def paired():
    with (OUT/'paired.csv').open(encoding='utf8') as f:
        data={(r['dataset'],r['method'],r['reference']):r for r in csv.DictReader(f)
              if r['suite']=='common'}
    controls = [('Adaptive','Mean','自适应 − 同均值固定'),
                ('Adaptive','F100','自适应 − 固定 1.0'),
                ('Centered','F50','均值调回 0.5 − 固定 0.5')]
    names=['MNIST','Fashion','KMNIST','CIFAR 浅层','CIFAR 深度']
    fig,axes=plt.subplots(1,3,figsize=(11.3,2.88),sharey=True)
    fig.subplots_adjust(left=.13,right=.99,wspace=.075,top=.82,bottom=.16)
    limit=max(abs(1000*float(data[d,m,r]['mean'])) for d in TEST for m,r,_ in controls)
    limit=max(5.8,limit+1.7)
    for a,(m,r,title) in zip(axes,controls):
        vals=np.array([1000*float(data[d,m,r]['mean']) for d in TEST])
        pos=np.arange(5)
        colors=[teal if v>=0 else '#a34c34' for v in vals]
        a.axvline(0,lw=.9,color=muted,zorder=1)
        a.set(xlim=(-limit,limit),ylim=(4.62,-.65))
        a.spines['left'].set_visible(False)
        a.set_yticks(pos,names,fontsize=11.6)
        a.tick_params(axis='y',length=0,pad=8)
        a.barh(pos,vals,color=colors,height=.48)
        for i,v in enumerate(vals):
            a.text(v+(.15 if v>=0 else -.15),i,f'{v:+.2f}',ha='left' if v>=0 else 'right',
                   va='center',fontsize=10.7)
        a.set_xticks([-4,0,4])
        a.set_title(title,fontsize=12.2,weight='bold',pad=10)
    save(fig,'adaptive_pairs')


if __name__=='__main__':
    balls()
    paired()
