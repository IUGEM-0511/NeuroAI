"""Exploratory soft-confirmation alternative designed after primary results.

One strong current frame plus moderate, direction-consistent prior evidence.
Never creates new accepted frames relative to the current shared candidate.
No previous frame is backfilled or used if quality rejected.
"""
import numpy as np
from . import continuous_intent as c
METHODS=("shared","persist2","score_persist2","soft2","soft2_q80","soft2_q95")
SOFT_MOTION=.55
SOFT_HAND=.52
SOFT_TARGET=.45
Q_RELAXED=.80
def soft(base,scores,ok,kind):
    base=np.asarray(base,int);s=np.asarray(scores)
    if s.shape!=(len(base),3) or len(ok)!=len(base) or kind not in ("motion","hand"):raise ValueError("Bad soft input")
    prev=np.zeros(len(base),bool)
    if len(base)>1:
        if kind=="motion":prev[1:]=ok[:-1]&(s[:-1,0]>=SOFT_MOTION)
        else:
            for k in (1,2):
                confidence=1-s[:-1,1] if k==1 else s[:-1,1]
                prev[1:]|=(base[1:]==k)&ok[:-1]&(s[:-1,0]>=SOFT_MOTION)&(confidence>=SOFT_HAND)&(s[:-1,2]>=SOFT_TARGET)
    return np.where(ok&prev,base,-1)
def compare(base,scores,ok,q80,q95,kind):
    s=soft(base,scores,ok,kind)
    return dict(shared=base.copy(),persist2=c.persist(base,2),score_persist2=c.persist(np.where(q95,base,-1),2),
                soft2=s,soft2_q80=np.where(q80,s,-1),soft2_q95=np.where(q95,s,-1))
def threshold80(source,cal,profile):
    if not getattr(profile,"ready",False):return None
    v=[]
    for z in cal.values():
        s=source.score(c.adapted(z,profile.ref,profile.ref_ok))[z["ok"],0]
        if len(s)<c.MIN_FIT:return None
        v.append(float(np.quantile(s,Q_RELAXED)))
    return max(c.MOTION,*v)
