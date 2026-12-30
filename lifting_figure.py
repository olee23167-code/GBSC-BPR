"""Show the depth sweep and the stopping criterion on validation and check data."""
import csv
import numpy as np
from report_figures import save,plt,ink,muted,teal,gray
from audit_lifting import selection, PARTS, OUT, TEST
import lifting as lf

names = ['MNIST','Fashion','KMNIST','CIFAR 浅层','CIFAR 深度']
rust = '#a24929'


def draw():
    choices = selection()
    target = lf.RULES[choices['stop']]
    fixed = int(choices['depth'][1:])
    with (OUT/'summary.csv').open(encoding='utf8') as fp:
        table={(r['split'],r['dataset'],r['method']):r for r in csv.DictReader(fp)}
    steps=np.arange(1,lf.MAX_DEPTH+1)
    fig,ax = plt.subplots(1,2,figsize=(11.2,3.65))
    fig.subplots_adjust(left=.075,right=.98,bottom=.17,top=.77,wspace=.23)
    a,b=ax
    for j,d in enumerate(TEST):
        with np.load(lf.archive(d,0)) as z:
            ratios=z['ratios']
        t=lf.choose_depth(ratios,target)
        line = a.plot(steps,ratios,lw=1.8,color=[teal,ink,rust,'#6a5284','#91711c'][j],
                     label=names[j],linestyle=['-','--','-.',':','-'][j])[0]
        a.plot(t,ratios[t-1],'o',color=line.get_color(),ms=5)
    a.axhline(target,color=muted,lw=.85,ls=':')
    a.set(xlim=(1,48),ylim=(-.02,1.04),xticks=[1,8,16,24,32,40,48],xlabel='传播步数',ylabel='保留的加权离差比例')
    a.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.02),fontsize=9.6,columnspacing=.9,frameon=False)
    vals=[float(table['tune','ALL',f'D{t}']['ari']) for t in steps]
    b.plot(steps,vals,color=ink,lw=1.7,label='统一步数')
    b.scatter(fixed,vals[fixed-1],color=teal,s=42,zorder=4,label=f'选定 {fixed} 步')
    b.axhline(float(table['tune','ALL',choices['stop']]['ari']),color=rust,ls='--',
              lw=1.6,label=f'阈值 {target:g}')
    b.set(xlim=(1,48),xticks=[1,8,16,24,32,40,48],xlabel='固定传播步数',ylabel='调参组平均 ARI')
    b.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.02),fontsize=9.8,frameon=False)
    for axx in (a,b):
        axx.grid(axis='y',color=gray,lw=.6,alpha=.6)
    save(fig,'lifting_depth')


if __name__=='__main__':
    draw()
