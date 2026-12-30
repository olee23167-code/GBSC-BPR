"""Aggregate matched classes across seeds and draw the first cases in test order."""
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sc_fagc import save_csv

ROOT=Path(__file__).resolve().parent
R=ROOT/'results'
F=R/'figures'
OUT=R/'transfer'
NAMES=['飞机','汽车','鸟','猫','鹿','狗','青蛙','马','船','卡车']


def confusion(z):
    y,p=z['y'],z['E0.375']
    counts=np.zeros((10,10),int)
    np.add.at(counts,(y,p),1)
    rows,cols=linear_sum_assignment(counts,maximize=True)
    mapping=np.zeros(10,dtype=int)
    mapping[cols]=rows
    if not np.all(counts.sum(1)==1000):
        raise ValueError('CIFAR-10 每个真实类别应有 1000 张图像')
    return counts[:,cols],mapping[p]


def plot():
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,
                         'axes.unicode_minus':False,'text.color':'#183445'})
    navy,teal,red='#173749','#00786f','#ac502d'
    records=[]
    curves=[]
    for key in ('ResNet18','DINO384'):
        tables=[]
        for s in range(5):
            filename=(R/'matched'/f'test_CIFAR-ResNet18_{s}.npz' if key=='ResNet18'
                      else OUT/f'DINO384_{s}.npz')
            with np.load(filename) as z:
                mat,pred=confusion(z)
                tables.append(mat)
                for i in range(10):
                    records.append(dict(setting=key,seed=s,truth=i,correct=mat[i,i],
                                        **{f'cluster_{j}':n for j,n in enumerate(mat[i])}))
                if s==0 and key=='DINO384':
                    y,ix,p=z['y'],z['indices'],pred
        curves.append(np.mean(tables,axis=0).diagonal()/10)
    save_csv(OUT/'classes.csv',records)
    fig,ax=plt.subplots(figsize=(9.4,2.95))
    fig.subplots_adjust(left=.08,right=.99,top=.81,bottom=.15)
    for shift,vals,color,text in [(-.2,curves[0],'#627e96','ResNet-18 · PCA40'),
                                 (.2,curves[1],teal,'DINOv2 · 384 维归一化')]:
        x=np.arange(10)+shift
        ax.bar(x,vals,width=.37,color=color,label=text)
        for a,b in zip(x,vals):
            ax.text(a,b+1.4,f'{b:.1f}',ha='center',va='bottom',fontsize=9.1,color=color)
    ax.set(xlim=(-.6,9.6),ylim=(0,115),yticks=[0,25,50,75,100],ylabel='类内匹配比例（%）')
    ax.set_xticks(range(10),NAMES)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#e2eaed')
    ax.tick_params(length=0,pad=6,colors=navy)
    ax.spines[:].set_visible(False)
    ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,1.32),frameon=False)
    fig.savefig(F/'transfer_classes.png',dpi=220,bbox_inches='tight',pad_inches=.055)
    plt.close(fig)
    images=np.load(ROOT/'datasets/CIFAR-10/images.npy',mmap_mode='r')
    fig=plt.figure(figsize=(9.4,2.08))
    cases=[]
    for row,(truth,bad) in enumerate([(2,4),(5,3)]):
        bot=.50-.47*row
        fig.text(.006,bot+.195,'真实类别\n'+NAMES[truth],color=navy,ha='left',va='center',fontsize=11.5)
        for group,chosen in enumerate([truth,bad]):
            ids=np.flatnonzero((y==truth)&(p==chosen))[:4]
            if len(ids)!=4:
                raise ValueError(f'图 13 样例不足，真实类 {truth}，匹配类 {chosen}')
            left=.10+group*.458
            color=teal if group==0 else red
            for j,q in enumerate(ids):
                a=fig.add_axes([left+j*.094,bot,.088,.399])
                a.imshow(images[ix[q]].transpose(1,2,0),interpolation='nearest')
                a.set_axis_off()
                cases.append(dict(index=ix[q],truth=truth,cluster=chosen))
            fig.text(left+.377,bot+.195,'分到\n'+NAMES[chosen]+'簇',color=color,va='center',fontsize=10.7)
    save_csv(OUT/'cases.csv',cases)
    fig.savefig(F/'transfer_cases.png',dpi=220,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)


if __name__=='__main__':
    plot()
