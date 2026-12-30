import numpy as np,csv
p=np.load('predictions.npz')
r=list(csv.reader(open('results.csv')))[1:]
for d in [16,32,64,128]:
 def get(m):return np.array([[float(v) for v in a[3:]] for a in r if int(a[0])==d and a[2]==m])
 t,s,j,b=map(get,['teacher','step','jump','skip'])
 diff=(j[:,4]-t[:,4])*100
 print(d,'ranks',j[:,0],'acc',np.median(t[:,4])*100,np.median(j[:,4])*100,'delta',diff,'match',np.median(j[:,5])*100,'skip',np.median(b[:,5])*100,'speed',np.median(t[:,6:]/j[:,6:],0),'compose',np.median(s[:,6:]/j[:,6:],0),'mem',np.median(1-j[:,2]/t[:,2])*100,'time',np.median(t[:,6:],0),np.median(j[:,6:],0))
 for i in range(5):
  k=f'{d}_{i}_';assert np.mean(p[k+'jump']==p[k+'teacher'])==j[i,5]
  print('jump vs step',sum(p[k+'jump']!=p[k+'step']),end=' ')
 print()
