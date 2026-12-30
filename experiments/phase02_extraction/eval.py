from train import *
import csv,time
t.set_grad_enabled(False)
rows=[]; raw=[];pred={}
def grid(n,d):
 i=t.arange(n**d)
 return t.stack([(i//(n**j))%n for j in range(d)],1).float()/(n-1)
def lookup(x,tab,n,d):
 q=(x.reshape(-1,d)*(n-1)).round().clamp_(0,n-1).long()
 i=q[:,0]
 for j in range(1,d):i=i+n**j*q[:,j]
 return tab[i].reshape(len(x),-1)
def loop(x,tabs,n,d):
 for tab in tabs:x=lookup(x,tab,n,d)
 return x
def build(models,d,L,bits,shared):
 # Quantize each stage on a regular grid. Compose the extracted tables offline.
 n=2**(bits//d);g=grid(n,d)
 tabs=[m(g).flatten() for m in models]
 if shared:tabs=[t.stack(tabs).mean(0)]*L
 k=L//2;D=d**k;N=2**(bits//D);G=grid(N,D)
 jumps=[loop(G,tabs[j:j+k],n,d).flatten() for j in range(0,L,k)]
 if shared:jumps=[jumps[0]]*2
 return [(tabs,n,d),(jumps,N,D)]
def measure(fn,x):
 for _ in range(10):fn(x)
 times=[]
 for _ in range(31):
  start=time.perf_counter_ns()
  for j in range(10):fn(x)
  times.append((time.perf_counter_ns()-start)/10000)
 return times
for task in ['xor','tent']:
 for s in range(5):
  a,y,d,L=dataset(task,s);x=a[0];models=[]
  for w in t.load(f'{task}{s}.pt',weights_only=True):
   m=net(d);m.load_state_dict(w);models.append(m.eval())
  def teacher(u):
   for m in models:u=step(m,u,d)
   return u
  v=x[4096:6144];test=x[6144:]; tv=teacher(v)[:,0]>.5;tt=teacher(test)[:,0]>.5
  pred[f'{task}{s}_labels']=y[6144:].numpy()
  def report(name,fn,calls,count,bits,va,secs):
   out=fn(test)[:,0]>.5;pred[f'{task}{s}_{name}']=out.numpy()
   r=[task,s,name,calls,count,bits,va,float((out==tt).float().mean()),float((out==y[6144:]).float().mean()),secs]
   for batch in (1,128):
    ts=measure(fn,test[:batch]);raw.append([task,s,name,batch,*ts]);r.append(np.median(ts))
   rows.append(r)
  report('teacher',teacher,L,sum(p.numel() for m in models for p in m.parameters()),0,1,0)
  for shared in [True,False]:
   for bits in (4,8,12,16,20):
    start=time.perf_counter();pairs=build(models,d,L,bits,shared);secs=time.perf_counter()-start
    va=[float(((loop(v,*p)[:,0]>.5)==tv).float().mean()) for p in pairs]
    if min(va)>=.999 or bits==20:break
   for j,p in enumerate(pairs):
    name=('shared' if shared else 'indexed')+('_jump' if j else '_step')
    report(name,lambda u:loop(u,*p),len(p[0]),len(p[0][0])*(1 if shared else len(p[0])),bits,va[j],secs)
  print(task,s,[(r[2],r[5],round(r[7],5)) for r in rows[-5:]],flush=True)
with open('results.csv','w') as f:
 w=csv.writer(f);w.writerow('task seed method loops floats bits validation_match match accuracy build_sec us1 us128'.split());w.writerows(rows)
with open('timings.csv','w') as f:csv.writer(f).writerows(raw)
np.savez_compressed('outputs.npz',**pred)
