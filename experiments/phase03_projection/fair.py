exec(open('evaluate.py').read().split('rows=[]')[0])
records=[]
for d in (16,32,64,128):
 for s in range(5):
  x,y=data(d,s);x=x[10240:];m=init(d);m.load_state_dict(t.load(f'{d}_{s}.pt',weights_only=True))
  P,B,W=t.load(f'op_{d}_{s}.pt',weights_only=True)
  weights=[(l.weight,l.bias) for l in m]
  def tf(x):
   h=F.linear(x,*weights[0]).relu()
   for w,b in weights[1:5]:h=h+.25*F.linear(h,w,b).relu()
   return F.linear(h,*weights[5])
  def student(k):
   c=t.linalg.matrix_power(B,k).float()
   M=c[:-1,:-1].T.contiguous();b=c[-1,:-1].clone()
   def fn(x):
    h=F.linear(x,*weights[0]).relu()@P
    for _ in range(4//k):h=F.linear(h,M,b)
    return F.linear(h,W,weights[5][1])
   return fn
  for batch in (1,128):
   for name,fn in [('teacher',tf),('step',student(1)),('jump',student(2))]:
    records.append([d,s,batch,name,*bench(fn,x[:batch])])
with open('fair.csv','w') as f:csv.writer(f).writerows(records)
for d in (16,32,64,128):
 a=np.array([np.median(r[4:]) for r in records if r[0]==d]).reshape(5,2,3)
 print(d,np.median(a,0),np.median(a[:,:,:2]/a[:,:,2:],0))
