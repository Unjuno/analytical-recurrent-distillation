from train import *
import torch.nn.functional as F
t.set_grad_enabled(False)
def basis(m,x):
 a=run(m,x,True)
 H=t.cat(a).double();H-=H.mean(0)
 _,_,V=t.linalg.svd(H,full_matrices=False)
 P=t.linalg.qr(t.cat([m[5].weight.T.double(),V[:64].T],1),mode='reduced')[0]
 return a,P
def extract(a,P,r):
 P=P[:,:r]
 z=[u.double()@P for u in a]
 u=t.cat(z[:-1]);v=t.cat(z[1:])
 A=t.linalg.lstsq(t.cat([u,t.ones(len(u),1)],1),v,driver='gels').solution
 B=t.eye(r+1,dtype=t.double); B[:,:r]=A
 return P.float().contiguous(),B,(m[5].weight@P.float()).contiguous()
def model(m,P,B,W,k):
 # shared operator applied 4/k times, only composed weights retained
 C=t.linalg.matrix_power(B,k).float()
 M=C[:-1,:-1].T.contiguous(); b=C[-1,:-1].clone()
 stem=m[0];bias=m[5].bias
 def fn(x):
  h=stem(x).relu()@P
  for _ in range(4//k):h=F.linear(h,M,b)
  return F.linear(h,W,bias)
 return fn,sum(u.numel() for u in [stem.weight,stem.bias,P,M,b,W,bias])
def bench(f,x):
 for _ in range(8):f(x)
 ts=[]
 for _ in range(21):
  start=time.perf_counter_ns()
  for j in range(16):f(x)
  ts.append((time.perf_counter_ns()-start)/16000)
 return ts
rows=[];pred={};times=[];val=[]
for d in (16,32,64,128):
 for s in range(5):
  x,y=data(d,s);m=init(d);m.load_state_dict(t.load(f'{d}_{s}.pt',weights_only=True));m.eval()
  xt=x[10240:];xv=x[8192:10240];yt=y[10240:];ref=run(m,xt);tv=run(m,xv).argmax(1)
  pred[f'{d}_{s}_labels']=yt.numpy()
  choices=[];a,Q=basis(m,x[:2048])
  for r in (10,16,32,64):
   P,B,W=extract(a,Q,r)
   fn,_=model(m,P,B,W,2)
   score=(fn(xv).argmax(1)==tv).sum().item()
   choices.append((score,-r,P,B,W));val.append([d,s,r,score])
  _,neg,P,B,W=max(choices,key=lambda c:c[:2]);r=-neg
  t.save((P,B,W),f'op_{d}_{s}.pt')
  def report(name,fn,count,n,work):
   z=fn(xt);p=z.argmax(1);pred[f'{d}_{s}_{name}']=p.numpy()
   row=[d,s,name,r,n,count*4,work*4,float((p==yt).float().mean()),float((p==ref.argmax(1)).float().mean())]
   for batch in (1,128):
    ts=bench(fn,xt[:batch]);times.append([d,s,name,batch,*ts]);row.append(np.median(ts))
   rows.append(row)
  report('teacher',lambda u:run(m,u),sum(p.numel() for p in m.parameters()),4,384)
  for k in (1,2):
   fn,count=model(m,P,B,W,k)
   report('step' if k==1 else 'jump',fn,count,4//k,256)
  # projection and readout only, diagnostic
  report('skip',lambda u:F.linear(m[0](u).relu()@P,W,m[5].bias),128*d+128+128*r+10*r+10,0,256)
  print(d,s,r,rows[-2][7:],flush=True)
for name,values in [('results',[['dim','seed','model','rank_selected','loops','weight_bytes','live_activation_bytes_per_item','accuracy','agreement','us1','us128']]+rows),('timing',times),('validation',val)]:
 with open(name+'.csv','w') as f:csv.writer(f).writerows(values)
np.savez_compressed('predictions.npz',**pred)
