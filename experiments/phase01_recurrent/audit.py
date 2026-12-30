"""Re-evaluate staged models after training, with no trajectory storage in timed teacher.
Router re-fit deterministically, threshold selected only from validation. Save test predictions."""
from run import *
from symbolic import gf2_fit,power,fit_pwl,pwl_power,make_fn
def main():
    rows=[];pred={}
    for task in ('xor','tent'):
        for seed in range(SEEDS):
            x,y,a,L=data(task,seed);xt=x[N+V:];yt=y[N+V:];d=x.shape[1];w=teacher(task)
            nparams=sum(t.numel() for t in w)
            def add(name,fn,calls,macs,p,**extra):
                with T.no_grad():
                    h=fn(xt)
                    pred[f'{task}_{seed}_{name}']=(logits(h)>0).numpy()
                    rows.append(row(task,seed,name,h,yt,calls,macs,p,fn,xt,extra))
            pred[f'{task}_{seed}_target']=yt.numpy()
            weights=[tuple(t.clone() for t in w) for _ in range(L)]
            def tf(u):
                for weight in weights:u=step(u,weight)
                return u
            def sf(u):
                for _ in range(L):u=step(u,w)
                return u
            add('teacher',tf,L,L*2*w[0].numel(),L*nparams,scalar_ops=L*2*len(w[1]))
            add('exact_shared_control',sf,L,L*2*w[0].numel(),nparams,scalar_ops=L*2*len(w[1]))
            k=L//2
            add('manual_compose',lambda u:manual(manual(u,k,task),k,task),2,0,0,scalar_ops=2*(16-16//(2**k)+4*(16//(2**k))*(2**k-1)) if task=='xor' else 12)
            h=a[:N,:-1].reshape(-1,d);n=a[:N,1:].reshape(-1,d)
            if task=='xor':
                q=gf2_fit(h,n)
                for k in (1,L//2):
                    B=power(q,k)
                    def fn(u):
                        for _ in range(L//k):u=(u@B)%2
                        return u
                    add('learn_GF2_stride'+str(k),fn,L//k,L//k*d*d,d*d,scalar_ops=L//k*d)
            else:
                q=fit_pwl(h,n)
                for k in (1,L//2):
                    g=pwl_power(q,k);s=make_fn(g)
                    def fn(u):
                        for _ in range(L//k):u=s(u)
                        return u
                    add('learn_PWL_stride'+str(k),fn,L//k,L//k,len(g[0])-2+g[1].size,scalar_ops=(L//k)*int(np.ceil(np.log2(len(g[1]))+1)),regions=len(g[1]))
            for mode in ('plain','KD','gain','compose'):
                m=Shared(d,mode);m.load_state_dict(T.load(f'staged_{task}_{seed}_{mode}.pt',weights_only=True));m.eval()
                for k in (1,2,4):
                    if k>=L or L%k or (k>1 and mode not in ('gain','compose')):continue
                    fn=lambda u:fixed(m,u,L,k)
                    cost=mac(m)+(d+2 if mode=='gain' and k>1 else 0)
                    sc=2*WIDTH+2*d+(4+d if mode=='gain' and k>1 else 0)
                    add(mode+'_stride'+str(k),fn,L//k,L//k*cost,params(m),scalar_ops=L//k*sc)
                if mode in ('gain','compose'):
                    T.manual_seed(500+seed);r=fit_router(m,a[:N],L)
                    av=a[N:N+V];yv=y[N:N+V];base=acc(fixed(m,av[:,0],L),yv)
                    cand=[]
                    for th in [-float('inf'),-9,-7,-5,-3,-2,-1,0,1,3,float('inf')]:
                        h,c,rt,g=adapt(m,r,av[:,0],L,th);score=acc(h,yv)
                        cand.append((float(c.float().mean()),-score,th,score))
                    best=min(c for c in cand if c[3]>=base-.01)
                    th=best[2];_,c,rt,g=adapt(m,r,xt,L,th)
                    calls=float(c.float().mean());routes=float(rt.float().mean());jumps=float(g.float().mean())
                    cost=calls*mac(m)+routes*(d+2)+(jumps*(d+2) if mode=='gain' else 0)
                    sc=calls*(2*WIDTH+2*d)+routes*2+(jumps*(4+d) if mode=='gain' else 0)
                    add(mode+'_adaptive',lambda u:adapt(m,r,u,L,th)[0],calls,cost,params(m)+params(r),scalar_ops=sc,threshold=th,validation_base=base,validation_accuracy=best[3],router_calls=routes,jump_calls=jumps)
                    T.save(dict(weights=r.state_dict(),threshold=th),f'router_{task}_{seed}_{mode}.pt')
            print(task,seed,flush=True)
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with open('audited.csv','w') as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)
    np.savez_compressed('test_predictions.npz',**pred)
if __name__=='__main__':main()
