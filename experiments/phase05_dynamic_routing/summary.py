import csv,numpy as np
r=list(csv.reader(open('results.csv')))[1:];p=np.load('pred.npz')
for task in ('shell','spiral','digits'):
 print(task)
 for m in ('teacher','fixed','dyn','seq','jump'):
  a=np.array([v[3:] for v in r if v[0]==task and v[2]==m],float)
  assert len(a)==5
  for s in range(5):
   k=f'{task}{s}_';assert abs((p[k+m]==p[k+'label']).mean()-a[s,0])<1e-6
  if m=='teacher':t=a
  if m=='seq':seq=a
  print(m,np.round(np.median(a,0),5),np.round(np.median(t[:,[4,6]]/a[:,[4,6]],0),2))
 stats=[]
 for s in range(5):
  k=f'{task}{s}_';u=p[k+'routes'];v=p[k+'forecast']
  stats.append([(u[:,1:]!=u[:,:-1]).any(1).mean(),(u==v).all(1).mean(),(u==v).mean(),(p[k+'seq']!=p[k+'jump']).sum(),(p[k+'seq']==p[k+'dyn']).mean()])
 print('switch exact token mismatch agree',np.median(stats,0),np.sum(stats,0)[3], 'compose',np.median(seq[:,[4,6]]/a[:,[4,6]],0))
