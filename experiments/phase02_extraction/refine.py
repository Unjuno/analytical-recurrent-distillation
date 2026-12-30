exec(open('eval.py').read().split("for task in ['xor','tent']:")[0])
def interp(u,tabs):
 for tab in tabs:
  z=(u+.01)*(65536/1.02)
  i=z.floor().long().clamp_(0,65535)
  u=t.lerp(tab[i],tab[i+1],z-i)
 return u
for s in range(5):
 a,y,d,L=dataset('tent',s);test=a[0][6144:]
 models=[]
 for w in t.load(f'tent{s}.pt',weights_only=True):
  m=net(d);m.load_state_dict(w);models.append(m)
 def apply(u,ms):
  for m in ms:u=step(m,u,d)
  return u
 teacher=lambda x:apply(x,models)
 tt=teacher(test)>.5
 g=t.linspace(-.01,1.01,65537)[:,None]
 tabs=[apply(g,models[i:i+4]).flatten() for i in (0,4)]
 for name,fn in [('teacher',teacher),('indexed',lambda x:interp(x,tabs)),('shared',lambda x:interp(x,[avg,avg]))]:
  avg=(tabs[0]+tabs[1])/2
  h=fn(test)>.5;out=[s,name,int((h!=tt).sum()),int((h[:,0]!=y[6144:].bool()).sum())]
  for batch in (1,128):
   ts=measure(fn,test[:batch]);raw.append([s,name,batch,*ts]);out.append(np.median(ts))
  rows.append(out);print(*out)
with open('refine.csv','w') as f:csv.writer(f).writerows(rows)
with open('refine_times.csv','w') as f:csv.writer(f).writerows(raw)
