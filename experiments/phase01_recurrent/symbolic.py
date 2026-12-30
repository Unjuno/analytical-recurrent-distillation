"""Fit operators using only teacher training transitions. No exact teacher weights supplied."""
from run import *
def gf2_fit(X,Y):
    a=T.cat([X,Y],1).to(T.int64).numpy()%2
    d=X.shape[1]; rank=0
    for j in range(d):
        ix=np.flatnonzero(a[rank:,j])
        if len(ix)==0:raise ValueError('rank deficient')
        i=rank+ix[0];a[[rank,i]]=a[[i,rank]]
        mask=a[:,j].astype(bool);mask[rank]=False
        a[mask]^=a[rank];rank+=1
    assert not a[rank:].any()
    return T.tensor(a[:d,d:],dtype=T.float32)
def power(A,k):
    B=T.eye(len(A))
    while k:
        if k&1:B=(B@A)%2
        A=(A@A)%2;k//=2
    return B
def fit_pwl(X,Y):
    # Infer changepoints from slope differences of sorted observed scalar pairs.
    x,y=np.asarray(X).ravel().astype('float64'),np.asarray(Y).ravel().astype('float64')
    ix=np.argsort(x);x=x[ix];y=y[ix]
    # Bin into 128 ranges, fit local slopes, then locate change by merging runs and line intersection.
    bins=np.minimum(np.floor(x*128).astype(int),127)
    slopes=[];lines=[]
    for j in range(128):
        u=x[bins==j];v=y[bins==j]
        if len(u)<3:raise ValueError('insufficient samples')
        slope,intercept=np.polyfit(u,v,1)
        slopes.append(slope);lines.append((slope,intercept))
    # A generic greedy segmentation: slope changes > .05 create groups.
    groups=np.split(np.arange(128),np.where(np.abs(np.diff(slopes))>.05)[0]+1)
    segments=[]
    for g in groups:
        if len(g)<3:continue
        sel=np.isin(bins,g);segments.append(tuple(np.polyfit(x[sel],y[sel],1)))
    # infer knots from adjacent affine segment intersections
    knots=[0.]
    for (a,b),(c,d) in zip(segments,segments[1:]):knots.append((d-b)/(a-c))
    knots.append(1.)
    assert len(segments)==len(knots)-1 and np.all(np.diff(knots)>0)
    return np.array(knots),np.array(segments)
def pwl_compose(f,g):
    # f(g(x)), piecewise affine over [0,1]. Split each g segment at preimages of f's internal knots.
    fk,fl=f;gk,gl=g;knots=[gk[0]];lines=[]
    for l,r,(a,b) in zip(gk[:-1],gk[1:],gl):
        inside=(fk[1:-1]-b)/a if abs(a)>1e-15 else np.array([])
        bounds=[l,*sorted(inside[(inside>l)&(inside<r)]),r]
        for u,v in zip(bounds,bounds[1:]):
            j=np.clip(np.searchsorted(fk[1:-1],a*(u+v)/2+b),0,len(fl)-1)
            c,d=fl[j];knots.append(v);lines.append((c*a,c*b+d))
    return np.array(knots),np.array(lines)
def pwl_power(f,k):
    g=(np.array([0.,1.]),np.array([[1.,0.]]))
    while k:
        if k&1:g=pwl_compose(f,g)
        k//=2
        if k:f=pwl_compose(f,f)
    return g
def make_fn(f):
    k,l=f;k=T.tensor(k[1:-1],dtype=T.float32);l=T.tensor(l,dtype=T.float32)
    def fn(x):
        i=T.bucketize(x[:,0].contiguous(),k)
        return (l[i,0]*x[:,0]+l[i,1])[:,None]
    return fn
def main():
    rows=[]
    for task in ('xor','tent'):
        for seed in range(SEEDS):
            x,y,a,L=data(task,seed);d=x.shape[1];xt=x[N+V:];yt=y[N+V:]
            h=a[:N,:-1].reshape(-1,d);n=a[:N,1:].reshape(-1,d)
            t=time.perf_counter()
            if task=='xor':
                A=gf2_fit(h,n);assert T.equal((h@A)%2,n)
                for k in (1,L//2):
                    B=power(A,k)
                    def fn(u):
                        for _ in range(L//k): u=(u@B)%2
                        return u
                    r=row(task,seed,'learn_GF2_stride'+str(k),fn(xt),yt,L//k,(L//k)*d*d,d*d,fn,xt,dict(scalar_ops=(L//k)*d,fit_compose_seconds=time.perf_counter()-t))
                    rows.append(r)
            else:
                f=fit_pwl(h,n)
                for k in (1,L//2):
                    g=pwl_power(f,k);step=make_fn(g)
                    def fn(u):
                        for _ in range(L//k):u=step(u)
                        return u
                    p=len(g[0])-2+g[1].size
                    rows.append(row(task,seed,'learn_PWL_stride'+str(k),fn(xt),yt,L//k,L//k,p,fn,xt,dict(scalar_ops=(L//k)*int(np.ceil(np.log2(len(g[1]))+1)),fit_compose_seconds=time.perf_counter()-t,regions=len(g[1]))))
            print(task,seed,[(r['method'],r['accuracy']) for r in rows[-2:]],flush=True)
    fields=sorted(set().union(*(r.keys() for r in rows)))
    with open('symbolic.csv','w') as f:
        wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader();wr.writerows(rows)
if __name__=='__main__':main()
