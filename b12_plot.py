"""Plot paired effects directly from released B12 aggregates, no extra dependencies."""
import json
from pathlib import Path

ROOT = Path('b12')


def plot():
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="470" viewBox="0 0 1060 470">',
             '<title>B12 paired reductions in released identity error</title>',
             '<rect width="100%" height="100%" fill="#f8fafc"/>',
             '<g font-family="Arial,sans-serif" fill="#162b42">']
    def label(x,y,s,size=16,weight=400,anchor='start',color='#162b42'):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
    def line(x,y,u,v,c,w=1):
        parts.append(f'<path d="M{x} {y} L{u} {v}" stroke="{c}" stroke-width="{w}"/>')
    def pos(x):
        return 482+40*x
    label(32,43,'B12   /   Does environmental feedback reduce identity errors?',26,700)
    label(32,76,'Multi-change streams   ·   1,920 releases per method   ·   97.5% paired intervals in percentage points',16)
    for i in range(-4,8):
        line(pos(i),112,pos(i),370,'#64748b' if i==0 else '#dce4eb',2 if i==0 else 1)
        label(pos(i),392,str(i),14,400,'middle')
    label(1025,110,'Reduction [interval]',15,700,'end')
    for j,(start,title) in enumerate([(102000,'PRIMARY'),(105000,'STRESS')]):
        data = json.loads((ROOT/f'{start}.json').read_text())
        y = 131+j*132
        label(32,y,title,15,700,color='#45627e')
        for i,(name,text) in enumerate([('rnn_','vs. feedback disabled'),('step_qwr','vs. selected classical rule')]):
            r = data[name]['multi']
            delta = 100*(r['wrong']-data['rnn_qwr']['multi']['wrong'])/r['released']
            lo,hi = [100*x for x in r['ci']]
            c = '#047857' if lo>0 else '#b33b1a' if hi<0 else '#52657a'
            yy = y+36+43*i
            label(32,yy+6,text,17)
            line(pos(lo),yy,pos(hi),yy,c,4)
            for x in [pos(lo),pos(hi)]:
                line(x,yy-8,x,yy+8,c,2)
            parts.append(f'<circle cx="{pos(delta)}" cy="{yy}" r="7" fill="{c}" stroke="white" stroke-width="1.5"/>')
            label(1025,yy+6,f'{delta:+.2f}  [{lo:+.2f}, {hi:+.2f}]',17,700,'end',c)
    label(32,440,'Negative favors the comparator',16,700,color='#b33b1a')
    label(1025,440,'Positive favors the recurrent model with feedback',16,700,'end','#047857')
    parts.append('</g></svg>')
    (ROOT/'effects.svg').write_text('\n'.join(parts)+'\n',encoding='utf-8')


if __name__=='__main__':
    plot()
