"""Illustrative kinematic traces and logged posterior trajectories; no model fitting."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from b31_scene import ROOT,PERM,motion,COVER

if font_manager.findfont('Microsoft YaHei',fallback_to_default=True):
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
d = np.load(ROOT/'tracks350000.npz')
p = np.load(ROOT/'posterior350000.npz')['joint'][0]
fig,axes = plt.subplots(2,2,figsize=(11,7.4),gridspec_kw={'width_ratios':[1,1.4]})
navy = '#162f46'
fig.subplots_adjust(left=.07,right=.965,top=.81,bottom=.12,hspace=.59,wspace=.28)
fig.text(.06,.93,'遮挡后，新的运动证据能否分清身份？',fontsize=19,weight='bold',color=navy)
fig.text(.06,.874,'常规测试集 · 双相机模型种子 31 · 左侧为仿真真值，右侧为六种身份排列的模型分数',fontsize=11,color='#475c6b')
for row,(i,title) in enumerate([(16,'运动线索有用'),(605,'可见轨迹完全相同')]):
    ax,b = axes[row]
    label = d['label'][i]
    t = np.linspace(-.6,1.6,441)
    z = motion(t,d['params'][i],PERM[label])
    ax.axhspan(-COVER,COVER,color='#edf1f6')
    for j,c in enumerate(['#006a75','#c44418','#7057b3']):
        ax.plot(*z[:,j].T,ls=':',lw=1.8,color=c)
        for side in [-1,1]:
            v = z[z[:,j,1]*side>COVER,j]
            ax.plot(*v.T,lw=2.8,color=c)
        ax.scatter(*z[0,j],color=c,s=42)
        ax.scatter(*z[-1,j],color=c,s=48,marker='^')
    ax.set(xlim=(-.78,.78),ylim=(-.74,.74),xticks=[],yticks=[])
    ax.text(.02,.64,'遮挡区',transform=ax.transAxes,fontsize=9,color='#526779')
    ax.set_title(f'{title}  ·  序列 {i}',loc='left',fontsize=12,color=navy)
    for j in range(6):
        b.plot(range(1,6),p[i,:,j],color='#087775' if j==label else '#a6b5c5',
               marker='o',ms=4,lw=2.6 if j==label else 1,zorder=3 if j==label else 1)
    b.axhline(.9,color='#c44418',ls='--',lw=1.1)
    b.set(xticks=range(1,6),xlim=(.85,5.15),ylim=(0,1.04),yticks=[0,.25,.5,.75,1])
    b.grid(axis='y',alpha=.19)
    b.set_title('真实排列末帧得分 %.1f%%   ·   %s'%(p[i,-1,label]*100,'已放行' if p[i].max()>=.9 else '继续等待'),loc='left',color=navy,fontsize=12)
    b.set_xlabel('重现后的观测帧',color=navy)
    for a in (ax,b):
        a.spines[['top','right','left','bottom']].set_visible(False)
        a.tick_params(length=0,colors='#475c6b')
fig.text(.065,.025,'左图虚线为隐藏路径，颜色仅供读图。右图绿色为真实排列，灰色为其他排列，红线为 0.90 放行阈值。',fontsize=10,color=navy)
fig.savefig(ROOT/'examples.png',dpi=144)
