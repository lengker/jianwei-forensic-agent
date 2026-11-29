"""Fit generation stacking on dev only, then report untouched test performance.
Requires scripts/eval_generation_guard.py output for both splits.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
TOOLS=['effort','npr','univfd']
def features(rows):
    return np.array([[logit(np.clip(next(t['fake_score'] for t in r['results'] if t['tool']==name),1e-5,1-1e-5)) for name in TOOLS] for r in rows])
def main():
    dev=json.loads((ROOT/'.cache/generation-dev/runs.json').read_text(encoding='utf-8'))
    test=json.loads((ROOT/'.cache/generation-guard/runs.json').read_text(encoding='utf-8'))
    def hashes(rows):return {hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest() for r in rows}
    if hashes(dev)&hashes(test):raise RuntimeError('dev/test duplicates: evaluation invalid')
    x=features(dev);y=np.array([r['label'] for r in dev]);mean=x.mean(0);scale=np.maximum(x.std(0),1e-6);x=(x-mean)/scale
    def loss(w):
        z=x@w[:3]+w[3]
        return np.mean(np.logaddexp(0,z)-y*z)+.01*np.sum(w[:3]**2)
    fitted=minimize(loss,np.zeros(4),method='BFGS')
    w=fitted.x;prob=expit(x@w[:3]+w[3])
    # Predeclared target: no more than 1% empirical dev false positives.
    real=np.sort(prob[y==0]);high=float(real[min(len(real)-1,int(np.ceil(.99*len(real))))])
    fake=np.sort(prob[y==1]);low=float(min(high, fake[max(0,int(np.floor(.01*len(fake)))-1)]))
    cfg={'version':1,'tools':TOOLS,'mean':mean.tolist(),'scale':scale.tolist(),'coef':w[:3].tolist(),'intercept':float(w[3]),'fake_threshold':high,'real_threshold':low,'fit_split':'dev','fit_n':len(dev),'target_dev_fpr':.01}
    def count(rows):
        p=expit(((features(rows)-mean)/scale)@w[:3]+w[3]);labels=np.array([r['label'] for r in rows]);return {'real':int(sum(labels==0)),'fake':int(sum(labels==1)),'false_positive':int(sum((labels==0)&(p>high))),'detected_fake':int(sum((labels==1)&(p>high))),'missed_fake':int(sum((labels==1)&(p<low))),'review_real':int(sum((labels==0)&(p>=low)&(p<=high))),'review_fake':int(sum((labels==1)&(p>=low)&(p<=high)))}
    report={'dev':count(dev),'test':count(test),'config':cfg}
    (ROOT/'.cache/generation-stack-evaluation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()
