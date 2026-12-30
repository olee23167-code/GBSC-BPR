"""Publication figures drawn from the original and supplementary records."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from scipy.optimize import linear_sum_assignment
from cifar_car_clusters import matched
from scale60 import SETS

R=Path(__file__).resolve().parent/'results'
OUT=R/'figures'
S=R/'supplement'
fonts={font.name for font in font_manager.fontManager.ttflist}
font=next((n for n in ('Microsoft YaHei','Noto Sans CJK SC','Noto Sans SC','SimHei') if n in fonts),'sans-serif')
ink='#132d3a'
muted='#455864'
teal='#086b68'
gray='#d0dcdf'
plt.rcParams.update({'font.family':font,'font.size':10,'axes.unicode_minus':False,
                     'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':muted})


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=325,facecolor='white',bbox_inches='tight',pad_inches=.035)
    plt.close(fig)


def flow():
    """Pipeline shared by the residual and diffusion variants (not the baselines)."""
    fig=plt.figure(figsize=(10.4,3.6))
    ax=fig.add_axes([0,0,1,1],xlim=(0,104),ylim=(0,36))
    ax.axis('off')
    steps=[
        ('图像表征','像素或视觉特征','PCA40 或保留全维'),
        ('分球与构图','在同一输入上划分粒球','构建对称 16 近邻图'),
        ('边权归并','跨球边按目标球累加','球内边保留在对角项'),
        ('稀疏谱求解','求归一化球图的谱坐标','按粒球归属复制到点'),
        ('残差与传播','首步按跨球残差回填','多步时沿点图继续传播'),
        ('聚类输入','谱坐标逐行归一化','可拼接归一化视觉特征'),
        ('图像聚类','运行 K-means','按已知簇数划分图像'),
        ('外部评价','对照真实类别','计算 ARI、NMI 和 ACC')]
    def arrow(a,b,dashed=False):
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='-|>',lw=1.4,
                    color=muted,linestyle='--' if dashed else '-',shrinkA=0,shrinkB=0,mutation_scale=12))
    for i,(title,l1,l2) in enumerate(steps):
        x=.4+27*(i if i<4 else 7-i)
        y=21.4 if i<4 else .6
        active=i in (2,3,4)
        col=teal if active else ink
        ax.add_patch(FancyBboxPatch((x,y),22.2,14,boxstyle='round,pad=0,rounding_size=0.65',
                     facecolor='#e9f5f2' if active else '#f6f8f9',lw=1.15,
                     edgecolor=col,linestyle='--' if i==7 else '-'))
        ax.text(x+11.1,y+10.7,f'{i+1}  {title}',fontsize=13.7,ha='center',va='center',weight='bold',color=col)
        for yy,t in [(6.4,l1),(2.8,l2)]:
            ax.text(x+11.1,y+yy,t,ha='center',va='center',fontsize=11.6)
        if i<3:
            arrow((x+22.6,y+7),(x+26.65,y+7))
        elif i==3:
            arrow((x+11.1,y-.4),(x+11.1,15.1))
        elif i<7:
            arrow((x-.35,y+7),(x-4.4,y+7),i==6)
    ax.text(.5,18,'多步传播',fontsize=11.7,weight='bold',color=teal,va='center')
    ax.text(10.8,18,'固定步数（如 12 步），或在离差首次降至首步的 37.5% 及以下时停止（最多 48 步）。',
            fontsize=11.4,color=muted,va='center')
    save(fig,'flow')


def scale():
    with (R/'scale60_summary.csv').open(encoding='utf8') as stream:
        data={(r['dataset'],int(r['n']),r['method']):r for r in csv.DictReader(stream)}
    fig,axs=plt.subplots(2,4,figsize=(10.8,4.5),sharex=True,sharey='row')
    fig.subplots_adjust(left=.08,right=.986,bottom=.12,top=.79,wspace=.12,hspace=.15)
    n=[2000,10000,30000,60000]
    for j,d in enumerate(SETS):
        for m,c,ls,mark in [('NC-Soft',teal,'-','o'),('kNN-SC',ink,'--','s'),('KMeans','#967143',':','^'),('CL-GBSC','#758590','-.','x')]:
            for row,key in enumerate(['ari_mean','end_to_end_s_median']):
                ax=axs[row,j]
                v=[float(data[d,k,m][key]) for k in n]
                ax.plot(np.arange(4),v,ls,color=c,marker=mark,ms=5,label=m,lw=1.6)
                ax.grid(axis='y',color=gray,lw=.6)
                ax.set_xlim(-.17,3.17)
        axs[0,j].set_title(d,fontsize=12,weight='bold')
        axs[1,j].set_xticks(range(4),['2k','10k','30k','60k'])
    axs[0,0].set_ylim(-.02,.72)
    axs[1,0].set_ylim(0,26)
    axs[0,0].set_ylabel('平均 ARI',fontsize=11.5)
    axs[1,0].set_ylabel('端到端时间（秒）',fontsize=11.5)
    fig.legend(*axs[0,0].get_legend_handles_labels(),ncol=4,frameon=False,loc='upper center',fontsize=11.5)
    save(fig,'scales')


def confusion():
    src=np.load(S/'feature_labels.npz')
    y=src['y']
    names=['飞机','汽车','鸟','猫','鹿','狗','青蛙','马','船','卡车']
    cmap=LinearSegmentedColormap.from_list('tone',['#f6f8fa','#aecfcd','#24857f','#0d3445'])
    fig,axs=plt.subplots(1,2,figsize=(10.6,5.05))
    fig.subplots_adjust(left=.057,right=.996,wspace=.19,bottom=.12,top=.88)
    for ax,f,title in zip(axs,('RGB-gradient','ResNet18'),('颜色与梯度','ResNet-18')):
        pred=matched(y,src[f+'_0_BPR-NC'])
        counts=np.zeros((10,10),int)
        np.add.at(counts,(y,pred),1)
        perc=counts/counts.sum(axis=1,keepdims=True)*100
        ax.imshow(perc,cmap=cmap,vmin=0,vmax=80,aspect='auto',interpolation='nearest')
        ax.set_xticks(range(10),names,fontsize=10.4)
        ax.set_yticks(range(10),names,fontsize=10.4)
        ax.set_title(f'{title}    ACC = {np.mean(y==pred):.3f}',weight='bold',fontsize=12,pad=10)
        ax.tick_params(length=0,pad=4)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for i,j in np.ndindex(perc.shape):
            v=perc[i,j]
            if i==j or v>=12:
                ax.text(j,i,f'{v:.1f}',ha='center',va='center',fontsize=10.8,weight='bold' if i==j else 'normal',
                        color='white' if v>42 else ink)
        print(f,counts.diagonal(),np.round(perc.max(1),2))
    save(fig,'feature_confusion')


def sensitivity():
    with (S/'segment_runs.csv').open(encoding='utf8') as stream:
        rows=list(csv.DictReader(stream))
    fig,ax=plt.subplots(figsize=(9.5,3.1))
    km=list(range(5,41,5))
    v=np.array([[100*float(r['acc']) for r in rows if int(r['k'])==k] for k in km])
    y=v.mean(1)
    for j,row in enumerate(v):
        ax.scatter(km[j]+np.linspace(-.86,.86,len(row)),row,s=19,c='#687b85',marker='o',alpha=.73,label='单次结果' if not j else None)
    ax.plot(km,y,ls='-',lw=1.8,color=teal,label='十次均值',marker='D',ms=6)
    ax.axhline(64.81,c=ink,ls='--',lw=1.3,label='原文表 3（64.81%）')
    ax.set_xticks(km)
    ax.set_xticklabels([f'k = {k}' for k in km],fontsize=11)
    ax.set_ylim(45,70)
    ax.set_ylabel('ACC（%）',fontsize=12)
    ax.grid(axis='y',lw=.6,color=gray)
    ax.set_axisbelow(True)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.0),ncol=3,frameon=False,fontsize=11)
    save(fig,'segment_grid')


def repeats():
    fig,axs=plt.subplots(1,2,figsize=(10.4,2.85),sharex=True)
    fig.subplots_adjust(wspace=.20,bottom=.17,top=.72)
    for a,d in zip(axs,['MNIST','CIFAR-10']):
        with (S/f'timing_full_{d}.csv').open(encoding='utf8') as stream:
            rows=[r for r in csv.DictReader(stream) if int(r['round'])>0]
        assert len(rows)==12
        for m,col,mk,ls in [('NC-Sparse',ink,'s','--'),('BPR-NC',teal,'o','-')]:
            a.plot(range(1,7),[float(r['total_s']) for r in rows if r['method']==m],label=m,color=col,ls=ls,marker=mk)
        a.set_title(d,fontsize=12,weight='bold')
        a.set_xticks(range(1,7))
        a.set_xlabel('测量轮次')
        a.grid(axis='y',lw=.6,color=gray)
    axs[0].set_ylabel('端到端时间（秒）')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
    save(fig,'repeat_pairs')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    flow()
    scale()
    confusion()
    sensitivity()
    repeats()
