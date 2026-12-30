import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import torch as t, numpy as np, csv,time,weakref
from torch import nn
from torch.nn.functional import linear
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
t.set_num_threads(1)
def data(task,s):
 if task=='digits':
  x,y=load_digits(return_X_y=True)
  i,j=train_test_split(np.arange(len(y)),test_size=450,stratify=y,random_state=s)
  return t.tensor(x[np.r_[i,j]]/16,dtype=t.float32),t.tensor(y[np.r_[i,j]]),len(i),10
 g=t.Generator().manual_seed(400+s); n=16384
 y=t.randint(2,(n,),generator=g)
 if task=='shell':
  x=t.randn(n,16,generator=g);x=x/x.norm(dim=1,keepdim=True)*(3+2*y[:,None]+.15*t.randn(n,1,generator=g))
 else:
  u=t.rand(n,generator=g);v=4*np.pi*u+np.pi*y
  x=t.stack((u*v.cos(),u*v.sin()),1)+.025*t.randn(n,2,generator=g)
 return x,y,8192,2
def teach(w,x,trace=False):
 h=linear(x,*w[0]).relu()
 if trace:a=[h]
 for j in range(1,5):
  h=h+.25*linear(h,*w[j]).relu()
  if trace:a.append(h)
 return a if trace else linear(h,*w[5])
def train(task,s,x,y,n,c):
 t.manual_seed(500+s)
 m=nn.ModuleList([nn.Linear(x.size(1),128),*[nn.Linear(128,128) for _ in range(4)],nn.Linear(128,c)])
 w=[(l.weight,l.bias) for l in m];o=t.optim.AdamW(m.parameters(),lr=.002)
 for ep in range(25 if task=='shell' else 60):
  for i in t.randperm(n).split(128 if task=='digits' else 256):
   loss=nn.functional.cross_entropy(teach(w,x[i]),y[i]);o.zero_grad();loss.backward();o.step()
 return [(a.detach(),b.detach()) for a,b in w]
def project(w,x):
 a=teach(w,x,True);H=t.cat(a).double();H-=H.mean(0)
 V=t.linalg.eigh(H.T@H)[1].flip(1)
 P=t.linalg.qr(t.cat((w[5][0].T.double(),V[:,:32]),1))[0][:,:32]
 return P.float().contiguous(),[h.double()@P for h in a]
def fit(w,P,z,k,s):
 if k>1:
  km=KMeans(k,n_init=5,random_state=s).fit(z[0].numpy())
  centers=t.tensor(km.cluster_centers_).float()
  route=(2*centers,-centers.square().sum(1))
  labels=linear(z[0].float(),*route).argmax(1)
 else:route=();labels=t.zeros(len(z[0]))
 mat=[];bias=[]
 for j in range(k):
  idx=labels==j
  u=t.cat([h[idx] for h in z[:-1]]);v=t.cat([h[idx] for h in z[1:]])
  U=t.cat([u,t.ones(len(u),1)],1);I=t.eye(33,dtype=t.double)
  B=I.clone();B[:,:32]+=t.linalg.solve(U.T@U+0.01*I,U.T@(v-u))
  C=(B@B).float();mat.append(C[:-1,:-1].T);bias.append(C[-1,:-1])
 return (*w[0],P,*route,t.stack(mat),t.stack(bias),w[5][0]@P,w[5][1])
def student(p,x):
 a,b,P,*route,M,c,W,e=p
 h=linear(x,a,b).relu()@P
 if route:
  ids=linear(h,*route).argmax(1)
  if len(x)==1:
   j=int(ids[0]);A=M[j];v=c[j]
   for _ in range(2):h=linear(h,A,v)
  else:
   out=t.empty_like(h)
   for j in range(len(M)):
    ix=t.where(ids==j)[0]
    if len(ix):
     u=h.index_select(0,ix)
     for _ in range(2):u=linear(u,M[j],c[j])
     out.index_copy_(0,ix,u)
   h=out
 else:
  A=M[0];v=c[0]
  for _ in range(2):h=linear(h,A,v)
 return linear(h,W,e)
if __name__=='__main__':
 for task in ('shell','spiral','digits'):
  for s in range(5):
   if os.path.exists(f"{task}{s}.pt"):continue
   x,y,n,c=data(task,s);w=train(task,s,x,y,n,c)
   P,z=project(w,x[:n]);models=[w]+[fit(w,P,z,k,s) for k in (1,2,4)]
   t.save(models,f'{task}{s}.pt')
   print(task,s,[round(float(((teach if j==0 else student)(m,x[n:]).argmax(1)==y[n:]).float().mean()),4) for j,m in enumerate(models)],flush=True)
   del models,P,z,w,x,y
   import ctypes,gc;gc.collect();ctypes.CDLL("libc.so.6").malloc_trim(0)
