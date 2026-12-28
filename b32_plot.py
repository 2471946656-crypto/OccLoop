"""Recreate the B32 budget and dropout figure from saved counts."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root = Path('b32')
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans']
audit = json.loads((root/'audit.json').read_text())
sensitivity = json.loads((root/'sensitivity.json').read_text())
navy,teal,orange = '#192f48','#00756d','#b34322'
fig,(a,b) = plt.subplots(1,2,figsize=(11,4.9))
fig.subplots_adjust(top=.72,bottom=.21,wspace=.24,left=.075,right=.965)
fig.text(.052,.884,'识别正确与只剩一种可行排列，差距有多大？',color=navy,weight='bold',fontsize=18)
fig.text(.052,.80,'两批新测试共 2,400 段序列  ·  每次观测同步采集两个视角  ·  不使用真实轨迹做决策',color='#485f76',fontsize=11)
keys = ['none','one','two','three','five','seven','eight','nine']
ticks = [0,1,2,3,5,7,8,9]
sums = lambda f: np.array([sum(audit[s][k][f] for s in ('380000','390000')) for k in keys])/24
a.plot(ticks,100-sums('velocity_wrong'),'o-',color=teal,lw=2,label='速度外推全对率')
a.plot(ticks,sums('unique'),'o-',color=orange,lw=2,label='仅剩一种排列')
a.set(xticks=ticks,ylim=(-6,109),yticks=[0,25,50,75,100],xlabel='遮挡区观测次数')
a.set_title('固定时刻方案  ·  百分比',loc='left',color=navy,fontsize=12,weight='bold')
a.legend(frameon=False,loc='center right',fontsize=10)
drop = np.mean([[u['unique'] for u in v['missing']] for v in sensitivity.values()],0)*100
b.bar(np.arange(9),drop,color=orange,width=.62)
for i,z in enumerate(drop):
    b.text(i,z+.6,f'{z:.1f}',ha='center',color=navy,fontsize=9)
b.set(xticks=np.arange(9),ylim=(0,27),yticks=[0,5,10,15,20,25],xlabel='漏掉的时刻编号（0 至 8）')
b.set_title('九次中漏掉一次后的唯一候选比例  ·  百分比',loc='left',color=navy,fontsize=12,weight='bold')
for ax in (a,b):
    ax.set_axisbelow(True)
    ax.grid(axis='y',alpha=.22)
    ax.tick_params(length=0,colors='#475c6b')
    ax.spines[['top','right','bottom','left']].set_visible(False)
fig.text(.055,.052,'唯一候选由运动约束筛选。多种候选幸存时，速度外推仍可猜中。八次方案由开发集挑选。',color=navy,fontsize=10)
fig.savefig(root/'budget.png',dpi=132)
