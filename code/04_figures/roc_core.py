import numpy as np, pandas as pd

def auc_roc(score, label):
    s=np.asarray(score,float); y=np.asarray(label,int)
    order=np.argsort(s,kind="mergesort"); ranks=np.empty(len(s)); ranks[order]=np.arange(1,len(s)+1)
    pos=y==1; npos=pos.sum(); nneg=(~pos).sum()
    if npos==0 or nneg==0: return float("nan")
    return float((ranks[pos].sum()-npos*(npos+1)/2)/(npos*nneg))

def roc_curve(score,label):
    s=np.asarray(score,float); y=np.asarray(label,int)
    order=np.argsort(-s,kind="mergesort"); y=y[order]; s=s[order]
    tp=np.cumsum(y==1); fp=np.cumsum(y==0)
    P=max((y==1).sum(),1); N=max((y==0).sum(),1)
    tpr=np.concatenate([[0.0],tp/P]); fpr=np.concatenate([[0.0],fp/N])
    keep_n=np.r_[True, np.diff(s)!=0]
    keep=np.r_[True, keep_n]
    return fpr[keep], tpr[keep], s[keep_n]

def bootstrap_auc(score,label,groups=None,n=2000,seed=0):
    rng=np.random.default_rng(seed); s=np.asarray(score,float); y=np.asarray(label,int)
    if groups is None: groups=np.arange(len(s))
    groups=np.asarray(groups)
    ug=np.unique(groups); idx={g:np.where(groups==g)[0] for g in ug}
    out=[]
    for _ in range(n):
        pick=rng.choice(ug,len(ug),replace=True)
        ii=np.concatenate([idx[g] for g in pick])
        a=auc_roc(s[ii],y[ii])
        if a==a: out.append(a)
    return float(np.percentile(out,2.5)), float(np.percentile(out,97.5))
