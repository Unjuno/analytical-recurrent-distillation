import torch as t, numpy as np,time,csv
from torch import nn
t.set_num_threads(1)
def data(d,s):
 g=t.Generator().manual_seed(700+s+100*d)
 y=t.randint(10,(18432,),generator=g)
 centers=t.randn(10,d,generator=g)
 centers=centers/centers.norm(dim=1,keepdim=True)*4
 x=centers[y]+t.randn(len(y),d,generator=g)
 return x,y
def init(d):
 return nn.ModuleList([nn.Linear(d,128),*[nn.Linear(128,128) for _ in range(4)],nn.Linear(128,10)])
def run(m,x,trace=False):
 h=m[0](x).relu();a=[h] if trace else []
 for j in range(1,5):
  h=h+.25*m[j](h).relu()
  if trace:a.append(h)
 return a if trace else m[5](h)
if __name__=='__main__':
 for d in (16,32,64,128):
  for s in range(5):
   x,y=data(d,s);t.manual_seed(42+s);m=init(d);o=t.optim.AdamW(m.parameters(),lr=.002)
   for ep in range(15):
    for i in t.randperm(8192).split(256):
     loss=nn.functional.cross_entropy(run(m,x[i]),y[i]);o.zero_grad();loss.backward();o.step()
   t.save(m.state_dict(),f'{d}_{s}.pt')
   print(d,s,float((run(m,x[8192:10240]).argmax(1)==y[8192:10240]).float().mean()),flush=True)
