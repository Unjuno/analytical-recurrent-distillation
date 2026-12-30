import csv,numpy as np
r=list(csv.DictReader(open('audited.csv')))
p=np.load('test_predictions.npz')
for t in ('xor','tent'):
    print(t)
    for m in dict.fromkeys(i['method'] for i in r if i['task']==t):
        s=[i for i in r if i['task']==t and i['method']==m];assert len(s)==5
        for i in s:
            a=p[f"{t}_{i['seed']}_{m}"]; y=p[f"{t}_{i['seed']}_target"]
            assert abs((a==y).mean()-float(i['accuracy']))<1e-7
        z=lambda k:np.array([float(i[k]) for i in s])
        acc=z('accuracy')*100
        print(m, 'acc %.2f [%.2f,%.2f]'%(np.median(acc),min(acc),max(acc)), 'calls %.2f MAC %.1f scalar %.1f P %g us1 %.1f us128 %.1f'%(np.median(z('calls')),np.median(z('dense_MAC')),np.median(z('scalar_ops')),np.median(z('parameters')),np.median(z('us_b1')),np.median(z('us_b128'))))
