from experiment import *
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
class Peak(TorchDispatchMode):
 def __init__(self,p,x):
  super().__init__();self.ignore={u.untyped_storage().data_ptr() for u in tree_leaves((p,x))};self.live={};self.peak=0
 def __torch_dispatch__(self,func,types,args=(),kwargs=None):
  res=func(*args,**(kwargs or {}))
  for u in tree_leaves(res):
   if isinstance(u,t.Tensor):
    st=u.untyped_storage();key=st.data_ptr()
    if key not in self.ignore:
     self.live[key]=(weakref.ref(st),st.nbytes())
  self.live={k:v for k,v in self.live.items() if v[0]() is not None}
  self.peak=max(self.peak,sum(v[1] for v in self.live.values()))
  return res
t.set_grad_enabled(False)
t.set_grad_enabled(False)
def apply(h,ids,M,b):
 if len(h)==1:
  j=int(ids[0]);return linear(h,M[j],b[j])
 out=t.empty_like(h)
 for j in range(len(M)):
  ix=t.where(ids==j)[0]
  if len(ix):out.index_copy_(0,ix,linear(h.index_select(0,ix),M[j],b[j]))
 return out
def forward(p,x,mode,trace=False):
 a,b,P,R,r,M,c,W,e=p
 h=linear(x,a,b).relu()@P
 if mode=='dyn':
  log=[]
  for _ in range(4):
   i=linear(h,R,r).argmax(1)
   if trace:log.append(i)
   h=apply(h,i,M,c)
  if trace:return t.stack(log,1)
 else:
  ids=linear(h,R,r).view(len(h),4,4).argmax(2)
  if trace:return ids
  if mode=='seq':
   for i in ids.unbind(1):h=apply(h,i,M,c)
  else:
   pairs=ids[:,::2]*4+ids[:,1::2]
   for i in pairs.unbind(1):h=apply(h,i,M,c)
 return linear(h,W,e)
def fit5(w,x,s):
 P,z=project(w,x);u=t.cat(z[:-1]);v=t.cat(z[1:])
 center=t.tensor(KMeans(4,n_init=5,random_state=s).fit(u.numpy()).cluster_centers_).float()
 R=2*center;r=-center.square().sum(1)
 idx=linear(u.float(),R,r).argmax(1);ms=[];cs=[]
 for j in range(4):
  a=u[idx==j];b=v[idx==j];U=t.cat((a,t.ones(len(a),1)),1)
  A=t.eye(33,dtype=t.double)[:,:32]+t.linalg.solve(U.T@U+.01*t.eye(33),U.T@(b-a))
  ms.append(A[:-1].T);cs.append(A[-1])
 M=t.stack(ms).float();c=t.stack(cs).float()
 end=(w[5][0]@P,w[5][1]);start=(*w[0],P)
 dyn=(*start,R,r,M,c,*end)
 ids=forward(dyn,x,'dyn',True)
 U=t.cat([z[0],t.ones(len(x),1)],1)
 B=t.linalg.solve(U.T@U+.01*t.eye(33),U.T@nn.functional.one_hot(ids,4).reshape(len(x),16).double()).float()
 head=(*start,B[:-1].T.contiguous(),B[-1].clone())
 seq=(*head,M,c,*end)
 J=t.stack([M[j]@M[i] for i in range(4) for j in range(4)])
 q=t.stack([M[j]@c[i]+c[j] for i in range(4) for j in range(4)])
 return dyn,seq,(*head,J,q,*end)
rows=[];raw=[];pred={}
for task in ('shell','spiral','digits'):
 for s in range(5):
  x,y,n,_=data(task,s);w,_,_,fixed=t.load(f'{task}{s}.pt',weights_only=True)
  dyn,seq,jump=fit5(w,x[:n],s)
  t.save((dyn,seq,jump),f'op_{task}{s}.pt')
  x=x[n:];y=y[n:];key=f'{task}{s}_';pred[key+'label']=y.numpy()
  a=forward(dyn,x,'dyn',True);b=forward(seq,x,'seq',True)
  pred[key+'routes']=a.numpy();pred[key+'forecast']=b.numpy()
  for name,p in [('teacher',w),('fixed',fixed),('dyn',dyn),('seq',seq),('jump',jump)]:
   fn=teach if name=='teacher' else student if name=='fixed' else lambda p,x:forward(p,x,name)
   out=fn(p,x).argmax(1);pred[key+name]=out.numpy()
   if name=='teacher':ref=out
   row=[task,s,name,float((out==y).float().mean()),float((out==ref).float().mean()),sum(u.numel()*4 for u in tree_leaves(p))]
   for size in [1,128]:
    probe=Peak(p,x[:size])
    with probe:fn(p,x[:size])
    us=[];xs=[x[i:i+size] for i in np.random.default_rng(s).integers(len(x)-size+1,size=168)]
    for u in xs[:10]:fn(p,u)
    for j in range(21):
     chunk=xs[j*8:j*8+8];start=time.perf_counter_ns()
     for u in chunk:fn(p,u)
     us.append((time.perf_counter_ns()-start)/8000)
    raw.append([task,s,name,size,*us]);row.extend([probe.peak,np.median(us)])
   rows.append(row)
  print(task,s,flush=True)
for f,rs in [('results',[['task','seed','method','accuracy','agreement','bytes','work1','us1','work128','us128']]+rows),('times',raw)]:
 with open(f+'.csv','w') as fp:csv.writer(fp).writerows(rs)
np.savez_compressed('pred.npz',**pred)
