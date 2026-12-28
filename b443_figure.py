"""Static plot of the analytic, identity-indexed trajectories in the first released quartet."""
import numpy as np
from b443_twins import TWIN,name,path,truth,P

INK = '#122d42'
TRACK = ['#00756b','#8655b5','#af451f']


def plot():
    with np.load(name(0)) as f:
        i = np.flatnonzero(f['common'])[0]
        params = f['params'][i]
        seed = f['seed'][i]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="636" viewBox="0 0 1080 636">',
           '<title>同样的两次观测，四种不同的换位历史</title>',
           '<rect width="1080" height="636" fill="#f5f8fa"/>',
           '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    def text(x,y,value,size=16,color=INK,weight=400,align='start'):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{align}">{value}</text>')
    def line(x,y,a,b,color=INK,width=1,dash='none'):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')
    text(34,42,'两次观测相同，四种换位历史',27,INK,700)
    text(34,72,'横轴为遮挡过程中的时间，纵轴为横向位置。线条按入口身份着色。',16,'#435d72')
    for i,c in enumerate(TRACK):
        x = 786+i*92
        line(x,36,x+24,36,c,4)
        text(x+31,41,'工件 '+str(i+1),15)
    line(34,97,64,97,'#d39d35',7)
    text(75,102,'原取图时刻  3/8、5/8',15)
    line(308,97,340,97,'#387bb3',2.5,'5 3')
    text(350,102,'改时刻对照  1/8、7/8',15)
    text(1045,102,'V003  ·  '+str(seed),14,'#496376',400,'end')
    for i,p in enumerate(params):
        x0,y0 = 28+520*(i%2),120+225*(i//2)
        svg.append(f'<rect x="{x0}" y="{y0}" width="504" height="213" rx="10" fill="#ffffff" stroke="#d8e3ea"/>')
        text(x0+21,y0+31,['不换位','只在前段换位','只在后段换位','两段都换位'][i],18,INK,600)
        order = '  '.join(str(v+1) for v in P[truth(p)])
        text(x0+480,y0+31,'出口顺序   '+order,15,'#455f73',500,'end')
        x = lambda t: x0+41+t*411
        y = lambda v: y0+112-(v-p[1])*47/p[0]
        for l in range(3):
            line(x(0),y0+65+l*47,x(1),y0+65+l*47,'#dce6ec')
            text(x0+21,y0+70+l*47,str(3-l),13,TRACK[2-l],600,'middle')
            text(x0+476,y0+70+l*47,str(P[truth(p)][2-l]+1),13,TRACK[P[truth(p)][2-l]],600,'middle')
        for v,t in zip([0,.125,.375,.625,.875,1],['0','1/8','3/8','5/8','7/8','1']):
            if v in (.375,.625):
                line(x(v),y0+47,x(v),y0+176,'#f4dea4',11)
            if v in (.125,.875):
                line(x(v),y0+47,x(v),y0+176,'#387bb3',2,'5 3')
            text(x(v),y0+197,t,13,'#465f73',400,'middle')
        t = np.linspace(0,1,201)
        z = path(t,p)
        for j in range(3):
            coords = ' '.join(f'{x(a):.1f},{y(b):.1f}' for a,b in zip(t,z[:,j,0]))
            svg.append(f'<polyline points="{coords}" fill="none" stroke="{TRACK[j]}" stroke-width="3.4" stroke-linecap="round"/>')
        for v in [.375,.625]:
            for l in range(3):
                svg.append(f'<circle cx="{x(v)}" cy="{y0+65+l*47}" r="4" fill="#fff" stroke="#936512" stroke-width="2"/>')
    text(34,593,'线条交叉处，工件沿纵向错开。图上只画横坐标。相机看到同形工件，看不到轨迹颜色。',16,INK,500)
    text(34,617,'这是一个构造的反例。所有原始快门区间内，四种历史的双相机像素逐字节相同。',15,'#435d72')
    svg.append('</g></svg>')
    return '\n'.join(svg)+'\n'


if __name__=='__main__':
    (TWIN/'histories.svg').write_text(plot(),encoding='utf-8')
