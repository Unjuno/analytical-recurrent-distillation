import csv,numpy as np
r=list(csv.DictReader(open('results.csv')))
for task in ('xor','tent'):
 for m in ['teacher','shared_step','shared_jump','indexed_step','indexed_jump']:
  a=np.array([[float(i[k]) for k in ['match','accuracy','us1','us128','floats']] for i in r if i['task']==task and i['method']==m])
  if m=='teacher':base=a
  if m=='shared_step':step=a
  print(task,m,np.median(a,0),np.median(base[:,2:4]/a[:,2:4],0),np.min((a[:,1]-base[:,1])*100))
  if m=='shared_jump':print('step ratio',np.median(step[:,2:4]/a[:,2:4],0))
