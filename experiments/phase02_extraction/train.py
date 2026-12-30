import torch as t, numpy as np
from torch import nn
t.set_num_threads(1)
def net(d):return nn.Sequential(nn.Linear(d,32),nn.ReLU(),nn.Linear(32,1))
def dataset(task,s):
 r=np.random.default_rng(s)
 if task=='xor':
  x=t.tensor((r.permutation(65536)[:14336,None]>>np.arange(16))&1,dtype=t.float32)
  y=x.sum(1)%2;d,L=2,4
 else:
  x=t.tensor(r.random((14336,1)),dtype=t.float32);y=((x[:,0]*128%1-.5).abs()<.25).float();d,L=1,8
 states=[x]
 for _ in range(L):
  a=states[-1]
  states.append((a[:,::2]-a[:,1::2]).abs() if d==2 else 1-(2*a-1).abs())
 assert t.equal(states[-1][:,0]>.5,y.bool())
 return states,y,d,L
def step(m,x,d):return m(x.reshape(-1,d)).reshape(len(x),-1)
if __name__=='__main__':
 for task in ['xor','tent']:
  for seed in range(5):
   t.manual_seed(seed)
   a,y,d,L=dataset(task,seed); models=[]
   for j in range(L):
    m=net(d);opt=t.optim.LBFGS(m.parameters(),max_iter=300,line_search_fn='strong_wolfe',tolerance_change=1e-13)
    u=a[j][:4096];v=a[j+1][:4096]
    def closure():
     opt.zero_grad();loss=(step(m,u,d)-v).square().mean();loss.backward();return loss
    opt.step(closure);models.append(m)
   t.save([m.state_dict() for m in models],f'{task}{seed}.pt')
   with t.no_grad():
    h=a[0][6144:]
    for m in models:h=step(m,h,d)
    print(task,seed,((h[:,0]>.5)==y[6144:]).float().mean().item(),flush=True)
