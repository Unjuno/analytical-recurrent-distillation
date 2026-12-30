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
rows=[];raw=[];pred={}
for task in ('shell','spiral','digits'):
 for s in range(5):
  x,y,n,c=data(task,s);x=x[n:];y=y[n:];pred[f'{task}{s}_label']=y.numpy()
  ms=t.load(f'{task}{s}.pt',weights_only=True)
  ref=teach(ms[0],x).argmax(1)
  for k,p in zip([0,1,2,4],ms):
   fn=student if k else teach
   z=fn(p,x).argmax(1);pred[f'{task}{s}_{k}']=z.numpy()
   row=[task,s,k,len(x),float((z==y).float().mean()),float((z==ref).float().mean()),sum(u.numel()*4 for u in tree_leaves(p))]
   for b in [1,128]:
    probe=Peak(p,x[:b])
    with probe:fn(p,x[:b])
    ts=[];inputs=[x[i:i+b] for i in np.random.default_rng(s).integers(0,len(x)-b+1,336)]
    for u in inputs[:10]:fn(p,u)
    for j in range(21):
     chunk=inputs[16*j:16*j+16]
     start=time.perf_counter_ns()
     for u in chunk:fn(p,u)
     ts.append((time.perf_counter_ns()-start)/16000)
    raw.append([task,s,k,b,*ts]);row.extend([probe.peak,np.median(ts)])
   rows.append(row)
for file,rs in [('results',[['task','seed','experts','n','accuracy','agreement','bytes','work1','us1','work128','us128']]+rows),('timings',raw)]:
 with open(file+'.csv','w') as f:csv.writer(f).writerows(rs)
np.savez_compressed('predictions.npz',**pred)
