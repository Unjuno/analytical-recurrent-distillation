import numpy as np,csv
rows=list(csv.reader(open('results.csv')))[1:];pred=np.load('predictions.npz')
for task in ('shell','spiral','digits'):
 print(task)
 for k in (0,1,2,4):
  a=np.array([v[4:] for v in rows if v[0]==task and int(v[2])==k],float)
  for i in range(5):
   key=f'{task}{i}_'; assert abs((pred[key+str(k)]==pred[key+'label']).mean()-a[i,0])<1e-6
  if k==0:base=a
  print(k,np.round(np.median(a,0),5),'speed',np.median(base[:,[4,6]]/a[:,[4,6]],0),'delta range',np.round(np.percentile((a[:,0]-base[:,0])*100,[0,50,100]),3))
