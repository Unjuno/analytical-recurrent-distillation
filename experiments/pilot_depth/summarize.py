import csv,numpy as np
rows=list(csv.DictReader(open('scores.csv')))
assert len(rows)==40
for task in ['xor','tent']:
    vals={}
    for method in ['labels','KD','KD_gain','labels_gain']:
        a=np.array([[float(r[c])*100 for c in ('train_accuracy','test_accuracy')] for r in rows if r['task']==task and r['method']==method])
        vals[method]=a[:,1]
        print(task,method,np.median(a,0),a[:,1].min(),a[:,1].max())
    for base in ['labels','KD']:
        diff=vals['KD_gain']-vals[base]
        print('KD_gain minus',base,diff,np.median(diff))
