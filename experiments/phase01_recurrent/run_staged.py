import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import torch as T, numpy as np, time, csv, json, platform
from torch import nn
import torch.nn.functional as F
T.set_num_threads(1)
T.set_default_dtype(T.float32)
N=4096; V=2048; TEST=8192; WIDTH=32; SEEDS=5
# Constructed exact dense teachers. XOR packs adjacent pair outputs into first half, zero pads.
def teacher(task):
    d=16 if task=='xor' else 1
    w=T.zeros(2*d if task=='xor' else 2,d)
    b=T.zeros(len(w)); v=T.zeros(d,len(w))
    if task=='xor':
        for i in range(8):
            w[2*i,2*i]=1;w[2*i,2*i+1]=-1;w[2*i+1]=-w[2*i]
            v[i,2*i:2*i+2]=1
    else:
        w[:,0]=1;b[1]=-.5;v[0]=T.tensor([2.,-4.])
    return w,b,v
def step(x,weights):
    w,b,v=weights
    return F.linear(F.relu(F.linear(x,w,b)),v)
def trajectory(x,weights,L):
    out=[x]
    for _ in range(L):out.append(step(out[-1],weights))
    return T.stack(out,1)
def logits(h):return 8*(2*h[...,0]-1)
def data(task,seed):
    rng=np.random.default_rng(seed)
    if task=='xor':
        u=rng.permutation(65536)[:N+V+TEST]
        x=T.tensor(((u[:,None]>>np.arange(16))&1),dtype=T.float32)
        y=x.sum(1)%2; L=4
    else:
        x=T.tensor(rng.random((N+V+TEST,1)),dtype=T.float32)
        y=(abs((x[:,0]*128%1)-.5)<.25).float(); L=8
    a=trajectory(x,teacher(task),L)
    assert T.equal((logits(a[:,-1])>0).float(),y)
    return x,y,a,L
class Shared(nn.Module):
    def __init__(self,d,mode):
        super().__init__();self.mode=mode;self.d=d
        self.inp=nn.Linear(d+(2 if mode=='compose' else 0),WIDTH)
        self.out=nn.Linear(WIDTH,d)
        if mode=='gain':
            self.gate=nn.Linear(d+2,1)
            nn.init.zeros_(self.gate.weight);nn.init.zeros_(self.gate.bias)
    def forward(self,x,k=1):
        if self.mode=='compose':
            c=x.new_tensor([float(k==2),float(k==4)]).expand(len(x),2)
            return x+self.out(F.relu(self.inp(T.cat([x,c],1))))
        delta=self.out(F.relu(self.inp(x)))
        if self.mode=='gain' and k>1:
            c=x.new_tensor([float(k==2),float(k==4)]).expand(len(x),2)
            g=2*k*T.sigmoid(self.gate(T.cat([x,c],1)))
            return x+g*delta
        return x+delta
def loss_roll(model,a,y,kd,L):
    h=a[:,0];loss=0
    for j in range(L):
        h=model(h)
        if kd:loss=loss+F.mse_loss(h,a[:,j+1])/L
    loss=loss+F.binary_cross_entropy_with_logits(logits(h).clamp(-60,60),T.sigmoid(logits(a[:,-1])) if kd else y)
    return loss
def train(task,mode,a,y,L,seed):
    T.manual_seed(100+seed)
    d=a.shape[-1]; m=Shared(d,mode); opt=T.optim.Adam(m.parameters(),lr=.003)
    # Supervised one-step transitions are used ONLY for distillation.
    kd=mode!='plain'
    for epoch in range(100):
        for i in T.randperm(N).split(256):
            b=a[i]; target=y[i]
            opt.zero_grad()
            loss=loss_roll(m,b,target,kd,L) if not kd else 0.0
            if kd:
                h=b[:,:-1].reshape(-1,d); nxt=b[:,1:].reshape(-1,d)
                loss=loss+F.mse_loss(m(h),nxt)
                if epoch>=85: loss=loss+0.02*loss_roll(m,b,target,kd,L)
                if mode in ('gain','compose') and epoch>=50:
                    for k in (2,4):
                        # Only jumps leaving at least two real shared-cell evaluations overall.
                        if k>=L:continue
                        h=b[:,:-k].reshape(-1,d); nxt=b[:,k:].reshape(-1,d)
                        loss=loss+0.25*F.mse_loss(m(h,k),nxt)
            loss.backward();T.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        if epoch==69:
            for g in opt.param_groups:g['lr']=.0005
    return m
@T.no_grad()
def fixed(m,x,L,k=1):
    n=L//k
    for _ in range(n):x=m(x,k)
    return x
# Adaptive routing: compare predicted k-step update with k-step teacher states on a calibration set.
# Fit cheap linear predictor of jump error, use thresholds selected on validation by accuracy.
# A separate router predicts safe jump from current state using teacher trajectory + learned transition on calibration inputs.
class Router(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Linear(d+2,1)
    def forward(self,h,k):
        c=h.new_tensor([float(k==2),float(k==4)]).expand(len(h),2)
        return self.net(T.cat([h,c],1))[:,0]
def fit_router(m,a,L):
    d=a.shape[-1];r=Router(d);opt=T.optim.Adam(r.parameters(),lr=.02)
    data=[]
    with T.no_grad():
        for k in (2,4):
            if k>=L:continue
            h=a[:,:-k].reshape(-1,d);nxt=a[:,k:].reshape(-1,d)
            err=(m(h,k)-nxt).abs().amax(1)
            # Regress log of state error, higher means worse.
            data.append((h,k,T.log(err+1e-6)))
    for _ in range(100):
        opt.zero_grad();loss=sum(F.mse_loss(r(h,k),e) for h,k,e in data);loss.backward();opt.step()
    return r
@T.no_grad()
def adapt(m,r,x,L,threshold):
    h=x.clone();t=T.zeros(len(x),dtype=T.long); calls=T.zeros_like(t); routes=T.zeros_like(t); gain_calls=T.zeros_like(t)
    while (t<L).any():
        # First transition is always ordinary; at least two calls per item.
        active=T.where(t<L)[0];remaining=L-t[active]
        ks=T.ones(len(active),dtype=T.long)
        for k in (4,2):
            ii=T.where((remaining>=k)&(t[active]>0)&(ks==1))[0]
            if len(ii):
                routes[active[ii]]+=1
                ok=r(h[active[ii]],k)<=threshold
                ks[ii[ok]]=k
        for k in (1,2,4):
            j=active[ks==k]
            if len(j):
                h[j]=m(h[j],k);t[j]+=k;calls[j]+=1
                if k>1:gain_calls[j]+=1
    assert int(calls.min())>=2
    return h,calls,routes,gain_calls
def acc(h,y):return float(((logits(h)>0)==y.bool()).float().mean())
def mac(m):
    return m.inp.in_features*WIDTH+WIDTH*m.d
def params(m):return sum(p.numel() for p in m.parameters())
# Manual operator power: for XOR parity of disjoint groups, compose k levels into parallel group parity
# using exact dense ReLU spline on group sums. For tent, closed form using fractional part.
def manual(x,k,task):
    if task=='tent':
        return 1-2*T.abs(T.frac(x*(2**(k-1)))-.5)
    group=2**k
    s=x.reshape(len(x),-1,group).sum(2)
    out=s.clone()
    for j in range(1,group):out+=2*(-1)**j*F.relu(s-j)
    return F.pad(out,(0,16-out.shape[1]))
# Manual repeated jumps, 2 steps per call for XOR, 4 for tent.
# Count dense MAC-equivalent for exact XOR shortcut implemented as group sums and ReLU weighted sums;
# scalar ops separately for manual since no GEMV.
def benchmark(fn,x):
    with T.no_grad():
        for _ in range(5): fn(x)
        ts=[]
        for _ in range(21):
            t=time.perf_counter_ns();fn(x);ts.append((time.perf_counter_ns()-t)/1000)
    return float(np.median(ts)),float(min(ts)),float(max(ts))
def row(task,seed,name,h,y,calls,macs,p,fn,x,extra=None):
    a=acc(h,y)
    b1=benchmark(fn,x[:1]);b128=benchmark(fn,x[:128])
    return dict(task=task,seed=seed,method=name,accuracy=a,top1=a,calls=float(calls),dense_MAC=float(macs),parameters=p,us_b1=b1[0],us_b1_min=b1[1],us_b1_max=b1[2],us_b128=b128[0],us_b128_min=b128[1],us_b128_max=b128[2],**(extra or {}))
def main():
    rows=[]
    for task in ('xor','tent'):
        for seed in range(SEEDS):
            x,y,a,L=data(task,seed);xt=x[N+V:];yt=y[N+V:]
            w=teacher(task);d=x.shape[1]
            # Teacher distinct copies for accounting, exact weights repeated.
            fn=lambda u:trajectory(u,w,L)[:,-1]
            rows.append(row(task,seed,'teacher',fn(xt),yt,L,L*2*w[0].numel(),L*sum(t.numel() for t in w),fn,xt))
            k=L//2
            fn=lambda u:manual(manual(u,k,task),k,task)
            assert T.equal((logits(fn(xt))>0).float(),yt)
            rows.append(row(task,seed,'manual_compose',fn(xt),yt,2,0,0,fn,xt,dict(scalar_ops=2*(16-16//(2**k)+5*(16//(2**k))*(2**k-1)) if task=='xor' else 10)))
            # Exact fixed teacher cell repeated, parameter sharing.
            fn=lambda u:trajectory(u,w,L)[:,-1]
            rows.append(row(task,seed,'exact_shared_control',fn(xt),yt,L,L*2*w[0].numel(),sum(t.numel() for t in w),fn,xt))
            for mode in ('plain','KD','gain','compose'):
                m=train(task,mode,a,y,L,seed)
                m.eval()
                with T.no_grad():
                    for k in (1,2,4):
                        if k>=L or L%k or (k>1 and mode not in ('gain','compose')):continue
                        fn=lambda u,k=k:fixed(m,u,L,k)
                        cost=mac(m)+(d+2 if mode=='gain' and k>1 else 0)
                        rows.append(row(task,seed,mode+'_stride'+str(k),fn(xt),yt,L//k,(L//k)*cost,params(m),fn,xt))
                if mode in ('gain','compose'):
                    r=fit_router(m,a[:N],L)
                    # Threshold chosen on held-out validation, maximum allowable 1pp loss vs stride 1.
                    av=a[N:N+V];yv=y[N:N+V];base=acc(fixed(m,av[:,0],L),yv)
                    cand=[]
                    for th in [-float('inf'),-9,-7,-5,-3,-2,-1,0,1,3,float('inf')]:
                        h,c,rt,g=adapt(m,r,av[:,0],L,th)
                        score=acc(h,yv);cand.append((float(c.float().mean()),-score,th,score))
                    best=min(c for c in cand if c[3]>=base-.01)
                    th=best[2]
                    fn=lambda u:adapt(m,r,u,L,th)[0]
                    h,c,rt,g=adapt(m,r,xt,L,th)
                    cost=float(c.float().mean())*mac(m)+float(rt.float().mean())*(d+2)+(float(g.float().mean())*(d+2) if mode=='gain' else 0)
                    rows.append(row(task,seed,mode+'_adaptive',h,yt,c.float().mean(),cost,params(m)+params(r),fn,xt,dict(threshold=th,validation_base=base,validation_accuracy=best[3],router_calls=float(rt.float().mean()),gain_calls=float(g.float().mean()))))
                T.save(m.state_dict(),f'staged_{task}_{seed}_{mode}.pt')
            print(task,seed,[(r['method'],round(r['accuracy'],4),round(r['calls'],2)) for r in rows if r['task']==task and r['seed']==seed],flush=True)
            fields=sorted(set().union(*(r.keys() for r in rows)))
            with open('staged.csv','w') as f:
                wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main()
