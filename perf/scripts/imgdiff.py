import sys, numpy as np
def rd(f):
    d=open(f,'rb').read(); p=d.split(b'\n',3); w,h=map(int,p[1].split())
    return np.frombuffer(p[3],np.uint8)[:w*h*3].reshape(h,w,3).astype(float)
A,B=rd(sys.argv[1]),rd(sys.argv[2]); d=np.abs(A-B).max(2)
h,w=d.shape; bs=16; H,W=h//bs*bs,w//bs*bs
blk=lambda X:X[:H,:W].reshape(H//bs,bs,W//bs,bs,3).mean((1,3))
bd=np.abs(blk(A)-blk(B)).max()
print(f"{int((d>0).sum())} px differ ({int((d>8).sum())} >8/255); mean signed {(A-B).mean():+.3f}; worst 16x16-block mean {bd:.2f}/255")
