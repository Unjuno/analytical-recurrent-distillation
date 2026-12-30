"""Reconstructed from the research conversation; rerun with numpy and sklearn."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
X,Y=load_digits(return_X_y=True)
def soft(x):
    a=np.exp(x-x.max(1,keepdims=True))
    return a/a.sum(1,keepdims=True)
def fit(p,depth,targets,learn,gate=False):
    m=[0]*len(p); v=m.copy(); t=0
    for epoch in range(60):
        for i in np.array_split(rng.permutation(len(train)),16):
            t+=1
            h=x[i]; states=[]
            for w,b in zip(p[:2*depth:2],p[1:2*depth:2]):
                r=np.maximum(h@w+b,0)
                states.append((h,r,w))
                h=h+r
            g=[None]*len(p)
            if gate:
                a=np.exp(x[i]@p[-2]+p[-1])
                h=x[i]+a*r
            err=(soft(h@p[12]+p[13])-targets[i])/len(i)
            g[12:14]=[h.T@err,err.sum(0)]
            d=err@p[12].T
            if gate:
                da=(d*r).sum(1,keepdims=True)*a
                g[-2:]=[x[i].T@da,da.sum(0)]
                d=d*a
            for j in reversed(range(depth)):
                h,r,w=states[j]
                e=d*(r>0)
                g[2*j:2*j+2]=[h.T@e,e.sum(0)]
                d=d+e@w.T
            for j in learn:
                m[j]=.9*m[j]+.1*g[j]; v[j]=.999*v[j]+.001*g[j]**2
                p[j]-=.002*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
def oracle(base,slope,goal):
    b=np.take_along_axis(base,goal[:,None],1)-base
    s=np.take_along_axis(slope,goal[:,None],1)-slope
    b[np.arange(len(goal)),goal]=1
    cut=-b/np.where(s==0,1,s)
    lo=np.maximum(0,np.where(s>0,cut,-np.inf).max(1))
    hi=np.where(s<0,cut,np.inf).min(1)
    ok=(hi>lo)&~((s==0)&(b<=0)).any(1)
    a=np.where(np.isfinite(hi),(lo+hi)/2,lo+1)
    assert ((base+slope*a[:,None]).argmax(1)[ok]==goal[ok]).all()
    return ok
print('seed,method,agree_count,correct_count,n')
for seed in range(5):
    rng=np.random.default_rng(seed)
    train,test=train_test_split(np.arange(len(Y)),test_size=450,stratify=Y,random_state=seed)
    x=(X-X[train].mean(0))/8
    p=[]
    for j in range(6): p.extend([rng.normal(size=(64,64))*.05,np.zeros(64)])
    p.extend([rng.normal(size=(64,10))*.1,np.zeros(10)])
    fit(p,6,np.eye(10)[Y],range(14))
    h=x
    for j in range(6): h=h+np.maximum(h@p[j*2]+p[j*2+1],0)
    logits=h@p[12]+p[13]; goal=logits.argmax(1)
    def report(name,z):
        pred=z[test].argmax(1)
        print(seed,name,sum(pred==goal[test]),sum(pred==Y[test]),len(test),sep=',')
    report('teacher',logits)
    base=x@p[12]+p[13]
    for name,learn,gate in [('labels',[0,1,12,13],False),('first',[],False),('scale',[14,15],True),('distill',[0,1],False),('both',[0,1,14,15],True)]:
        q=[u.copy() for u in p]+[np.zeros((64,1)),np.zeros(1)]
        rng=np.random.default_rng(100+seed)
        if name=='labels':
            q[0]=rng.normal(size=(64,64))*.05; q[1]=np.zeros(64)
            q[12]=rng.normal(size=(64,10))*.1; q[13]=np.zeros(10)
            fit(q,1,np.eye(10)[Y],learn)
            report(name,(x+np.maximum(x@q[0]+q[1],0))@q[12]+q[13]); continue
        if learn: fit(q,1,soft(logits),learn,gate)
        slope=np.maximum(x@q[0]+q[1],0)@q[12]
        z=base+np.exp(x@q[14]+q[15])*slope
        report(name,z)
        ok=oracle(base,slope,goal)
        assert np.all(ok[z.argmax(1)==goal])
        if name=='first': print(seed,'oracle',sum(ok[test]),'',len(test),sep=',')
