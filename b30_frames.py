"""Store lossless camera frames before rectification. Verify historical prefix crops."""
from b30_bank import geometry,ROOT,TEST,latent,shade,unit,LIGHTS,N,H,W,cv2,np,ProcessPoolExecutor,sys,Path
from b30_probe import TRAIN,DEV


def frames(seed,p,twin,geo):
    bg,q,eye,maps,xy = geo
    m,perm,a,tilt,power,gain,shift,noise = latent(seed,p,twin,True)
    out = bg[[0,1,0,1,4,5]].copy().reshape(3,2,H,W,3)
    patch = np.empty((3,3,2,12,12,3),np.uint8)
    for f in range(3):
        t = int(f==2)
        for j in range(2):
            diffuse,spec = shade(m,perm if t else np.arange(3),eye[t,j],unit(LIGHTS[f]),power,shift[t],True)
            rgb = (diffuse[...,None]*[.92,.96,1]+spec[...,None])*gain[t,j]
            signal = np.sqrt(rgb.clip(0,1))*255+noise[f,j]
            for i in range(3):
                y,x,uv = maps[6*t+3*j+i]
                out[f,j,y,x] = cv2.remap(signal[i].astype('f'),uv,None,cv2.INTER_LINEAR)[:,0].clip(0,255)
            for i in range(3):
                patch[f,i,j] = cv2.remap(out[f,j],xy[6*t+3*j+i],None,cv2.INTER_LINEAR)
    return out,patch


def build(s,edge):
    geo = geometry(edge)
    p = 237000+s%10000
    with np.load(Path('b'+str(s//10000-2))/f'patch{s}_0.npz') as f:
        imgs,patch = map(np.stack,zip(*(frames(s+i,p,t,geo) for i,t in enumerate(f['twins']))))
        np.testing.assert_array_equal(patch,f['patch'][:,:3])
    np.savez_compressed(ROOT/f'frames{s}.npz',frames=imgs)
    print(s,flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,TRAIN+DEV+TEST,[Path(sys.argv[1])]*15))
