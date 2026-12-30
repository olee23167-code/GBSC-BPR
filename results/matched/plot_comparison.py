"""Make the comparison figure from archived summaries."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties

p=Path(__file__).resolve().parent
k=json.loads((p/'sc_selection.json').read_text('utf8'))['k']
tb={(r['dataset'],r['method']):r for r in csv.DictReader((p/'summary.csv').read_text('utf8').splitlines()) if r['split']=='check'}
sets=['MNIST','Fashion-MNIST','KMNIST','CIFAR-10','CIFAR-ResNet18','ALL']
names=['MNIST','Fashion-MNIST','KMNIST','CIFAR-10 浅层','CIFAR-10 深度','五种设置平均']
teal='#026d68'
navy='#132f44'
slate='#4e6478'
rust='#b44924'
white='#ffffff'
f=plt.figure(figsize=(12.7,6.42),dpi=145,facecolor=white)
ax=f.add_axes([0,0,1,1])
ax.set_xlim(0,1270)
ax.set_ylim(642,0)
ax.axis('off')
def label(x,y,s,fs=12,col=navy,b=False,align='left'):
    ax.text(x,y,s,fontproperties=FontProperties(family='Microsoft YaHei' if not s.isascii() else 'DejaVu Sans',size=fs,weight='bold' if b else 'normal'),color=col,va='center',ha=align)
def box(x,y,w,h,c):
    ax.add_patch(Rectangle((x,y),w,h,fc=c,ec='none'))
box(28,26,5,64,teal)
label(49,43,'自适应传播与两种图聚类方法的对比',20,navy,True)
label(49,83,f'复核组  /  每种设置含三个万张图像块。SC-FAGC 采用本地复现，调参组选出 k = {k}。',11.3,slate)
box(28,115,1214,51,'#ecf2f5')
label(48,140,'数据与表征',11.9,slate,True)
cols=[298,463,611]
for x,h in zip(cols,['本文 ARI','SC-FAGC','kNN-SC']):
    label(x,140,h,11.7,teal if x==298 else slate,True,'center')
label(953,140,'ARI 差值  ·  本文减去 SC-FAGC',11.7,slate,True,'center')
box(28,469,1214,60,'#eaf6f4')
mid=938
ax.plot([mid,mid],[166,529],lw=.95,color='#abbfc7')
for i,(d,lab) in enumerate(zip(sets,names)):
    y=196+i*60.6
    if i<5:
        box(28,y+29.7,1214,.75,'#d9e4e8')
    label(48,y,lab,11.6,navy,i==5)
    vals=[float(tb[d,m]['ari']) for m in ['E0.375','SC-FAGC-tuned','kNN-SC']]
    for j,(x,v) in enumerate(zip(cols,vals)):
        label(x,y,f'{v:.5f}',12.4,teal if j==0 else navy,i==5 or v==max(vals),'center')
    val=vals[0]-vals[1]
    signed=val*min(2350,171/max(abs(float(tb[n,'SC-FAGC-tuned']['stop_minus_method'])) for n in sets))
    c=teal if val>=0 else rust
    box(mid+min(0,signed),y-8,abs(signed),16,c)
    label(mid+signed+(11 if val>=0 else -11),y,f'{val:+.5f}',11.2,c,True,'left' if val>=0 else 'right')
label(45,565,'ARI 越高越好。每组方法使用相同的 PCA 40 维特征，簇数均为 10。两种 CIFAR-10 表征共用图像。',11.25,slate)
label(45,600,'浅层采用颜色与梯度特征，深度采用冻结的 ResNet-18 特征。各列均为本地实验结果。',11.25,slate)
f.savefig(p/'comparison.png')
plt.close(f)
