from run import *
for task in ('xor','tent'):
    for k in (2,4):
        rates=[];errors=[]
        for seed in range(SEEDS):
            x,y,a,L=data(task,seed)
            if k>=L:break
            a=a[N+V:]
            u=a[:,:-k];v=a[:,1:L+2-k]-u;target=a[:,k:]-u
            alpha=((v*target).sum(-1)/(v.square().sum(-1).clamp_min(1e-30))).clamp_min(0)
            err=(alpha[...,None]*v-target).abs().amax(-1)
            rates.append(float((err<1e-6).float().mean()));errors.append(float(err.mean()))
        if rates:print(task,k,rates,errors)
