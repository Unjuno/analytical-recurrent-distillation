"""python depth.py > scores.csv. NumPy 2.3.5 FP64 CPU."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np
def relu(x):return np.maximum(x,0)
def data(task,seed):
    rng=np.random.default_rng(seed)
    if task=='xor':
        u=rng.permutation(65536)[:12288]
        x=((u[:,None]>>np.arange(16))&1).astype(float)
        y=x.sum(1)%2
        h=x
        for _ in range(4):
            d=h[:,::2]-h[:,1::2]
            h=relu(d)+relu(-d)
        # Width 16 shallow parity construction using the Hamming weight
        w=x.sum(1)
        out=w.copy()
        for j in range(1,16):out+=2*(-1)**j*relu(w-j)
        assert np.array_equal(out,y)
    else:
        x=rng.random((12288,1))
        h=x
        for _ in range(8): h=2*relu(h)-4*relu(h-.5)
        y=(abs((x[:,0]*128%1)-.5)<.25).astype(float)
    logit=8*(2*h[:,0]-1)
    assert np.array_equal(logit>0,y)
    return 2*x-1,y,logit
def sig(a):return .5+.5*np.tanh(.5*a)
def run(x,y,z,seed,kd,gate):
    rng=np.random.default_rng(100+seed)
    n=4096; d=x.shape[1]
    # Residual input is zero padded to 64. Scalar head, skip uses first d weights.
    p=[rng.normal(size=(d,64))/np.sqrt(d),rng.uniform(-.7,.7,64),
       rng.normal(size=64)/8,np.zeros(1),np.zeros(d),np.zeros(1)]
    def forward(u):
        W,b,v,c,q,r=p
        h=relu(u@W+b)
        a=np.exp(u@q+r) if gate else np.ones(len(u))
        f=h@v
        return u@v[:d]+c+a*f,h,a,f
    target=sig(z) if kd else y
    m=[0]*6; s=m.copy();t=0
    for epoch in range(100):
        for i in rng.permutation(n).reshape(-1,128):
            t+=1; u=x[i];l,h,a,f=forward(u)
            e=(sig(l)-target[i])/len(i)
            dh=(e*a)[:,None]*p[2]*(h>0)
            dv=h.T@(e*a);dv[:d]+=u.T@e
            da=e*a*f
            grads=[u.T@dh,dh.sum(0),dv,e.sum(),u.T@da,da.sum()]
            for j in range(6 if gate else 4):
                g=grads[j];m[j]=.9*m[j]+.1*g;s[j]=.999*s[j]+.001*g*g
                p[j]-=.003*m[j]/(1-.9**t)/(np.sqrt(s[j]/(1-.999**t))+1e-8)
    l=forward(x)[0];assert np.isfinite(l).all()
    hits=(l>0)==y
    return hits[:n].mean(),hits[n:].mean()
print('task,seed,method,train_accuracy,test_accuracy')
for task in ['xor','tent']:
    for seed in range(5):
        x,y,z=data(task,seed)
        for name,k,g in [('labels',0,0),('KD',1,0),('KD_gain',1,1),('labels_gain',0,1)]:
            print(task,seed,name,*run(x,y,z,seed,k,g),sep=',',flush=True)
