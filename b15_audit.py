"""Inspect write allocation on the first stress sample and swap the cameras."""
from b15 import ROOT,np,load,encode,unit,scores,json


def inspect(start):
    x,y = load(start)
    with np.load(ROOT/'select.npz') as f:
        w = list(f.values())
    d,c = encode(w,x[:,0],1)
    q,_ = encode(w,x[:,1],1)
    a = c[3]
    z = c[2][...,0]
    err = {}
    for name,weight in [('normal',a),('swapped',a[...,::-1]),('top',np.array([0,1])),
                        ('overview',np.array([1,0]))]:
        memory,_ = unit((z*weight).sum(-1))
        err[name] = int((scores(memory,q)[0].argmax(1)!=y).sum())
    err['decisive'] = float((a.max(-1)>.75).mean())
    if start==157000:
        plot(x[0,0],a[0],d[0])
    return err


def plot(sample,w,d):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="620" viewBox="0 0 840 620">',
           '<rect width="840" height="620" fill="#f5f8fb"/>',
           '<g font-family="Arial,sans-serif" fill="#19314a">',
           '<text x="26" y="40" font-size="24" font-weight="bold">B15   /   Writing a visual memory</text>',
           '<text x="26" y="68" font-size="15">Seed 157000   ·   Entry only   ·   Each row is one part, with 36 sampled locations</text>']
    for j,title in enumerate(['Oblique RGB','Top RGB','Top weight','Memory']):
        out.append(f'<text x="{155+180*j}" y="106" text-anchor="middle" font-size="16">{title}</text>')
    for i in range(3):
        out.append(f'<text x="24" y="{202+150*i}" font-size="20">{i+1}</text>')
        for j in range(4):
            if j<2:
                colors = sample[i,:,j]*64+128
            else:
                val = w[i,:,1] if j==2 else np.clip(d[i]*1.5+.5,0,1)
                colors = np.array([224,112,55])*(1-val[:,None])+np.array([16,98,174])*val[:,None]
                if j==3:
                    colors = np.tile(val[:,None]*255,(1,3))
            for k,color in enumerate(colors):
                rgb = '#%02x%02x%02x'%tuple(color.astype(int))
                out.append(f'<rect x="{86+j*180+k%6*23}" y="{118+i*150+k//6*23}" width="22" height="22" fill="{rgb}"/>')
    out.append('<text x="26" y="593" font-size="15">Orange favors oblique, blue favors top. Memory shows normalized values from dark to light.</text>')
    out.append('</g></svg>')
    (ROOT/'write.svg').write_text('\n'.join(out)+'\n',encoding='utf-8')


if __name__=='__main__':
    result = {s:inspect(s) for s in [157000,158000]}
    (ROOT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
