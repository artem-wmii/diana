"""Reproducible ERGR/interactive granulation. No test labels used here."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import ctypes as C
import numpy as np
from time import perf_counter

EPS=.15
LIB=None
try:
    LIB=C.CDLL(str(Path(__file__).with_name("kernels.so")))
    F=np.ctypeslib.ndpointer(np.float32,flags="C_CONTIGUOUS")
    I=np.ctypeslib.ndpointer(np.int16,flags="C_CONTIGUOUS")
    LIB.counts.argtypes=[F,C.c_int,C.c_int,C.c_float,I]
    LIB.similarity.argtypes=[F,F,F,C.c_int,C.c_int,C.c_int,C.c_float,C.c_int,F]
    LIB.counts.restype=LIB.similarity.restype=None
except OSError:
    pass

def arr(x): return np.ascontiguousarray(x,dtype=np.float32)
def counts(x):
    x=arr(x); n,d=x.shape
    out=np.zeros((n,n),dtype=np.int16)
    if LIB is not None:
        LIB.counts(x,n,d,EPS,out)
    else:
        for a in range(d): out += np.abs(x[:,a,None]-x[None,:,a])<=np.float32(EPS)
    return out

def similarity(x,z,w=None):
    """Eq. (8); if w is given, feature weights are local to each prototype."""
    x,z=arr(x),arr(z); n,d=x.shape; p=len(z)
    out=np.empty((n,p),np.float32)
    if LIB is not None:
        LIB.similarity(x,z,arr(w) if w is not None else arr([0]),n,p,d,EPS,w is not None,out)
    else:
        # Chunk along queries to bound memory, float32 matches native kernel within rounding.
        for start in range(0,n,64):
            diff=np.abs(x[start:start+64,None,:]-z[None,:,:])
            v=(diff<=np.float32(EPS)).astype(np.float32)+.5*np.maximum(0,1-diff)
            if w is None: out[start:start+64]=v.mean(axis=2)/1.5
            else: out[start:start+64]=(v*w[None,:,:]).sum(axis=2)/(1.5*w.sum(axis=1))
    return out

def scale(train,test):
    lo=train.min(axis=0); span=train.max(axis=0)-lo
    safe=np.where(span>0,span,1)
    # Eq. (1): train-constant columns map to zero even for external queries.
    # No test clipping (graded L1 term explicitly bounded in Eq. 8).
    return arr(np.where(span>0,(train-lo)/safe,0)),arr(np.where(span>0,(test-lo)/safe,0))

@dataclass
class Memory:
    center: int
    members: np.ndarray
    fresh: np.ndarray
    radius_count: int
    stability: np.ndarray
    repaired: bool
    expanded: bool
    shell_purity: float

@dataclass
class Reflection:
    z: np.ndarray
    labels: np.ndarray
    centers: np.ndarray
    stability: np.ndarray
    measures: dict
    events: list[dict]

class Environment:
    """Fixed training universe + perceptual buffer; fresh coverage is the event channel."""
    def __init__(self,x,y,k):
        self.x=arr(x); self.y=np.asarray(y,dtype=int); self.k=k
        self.n,self.d=x.shape
        t0=perf_counter(); self.M=counts(self.x)
        self.hom=[]; self.hk=[]; self.rel=[]; self.rk=[]; self.rp=[]; self.opp=[]
        self.same=self.y[:,None]==self.y[None,:]
        self.common_s=perf_counter()-t0; self.hom_s=0.; self.rel_s=0.; self.opp_s=0.
        for i in range(self.n):
            t=perf_counter(); m=self.M[i]; same=self.same[i]
            kc=int(m[~same].max(initial=0))
            h=np.array([i]) if kc==self.d else np.flatnonzero(m>kc)
            self.hom.append(h); self.hk.append(min(kc+1,self.d))
            self.hom_s+=perf_counter()-t; t=perf_counter()
            # All thresholds are inspected; candidate is largest ball with >=85% class purity.
            # Exact conflicts are protected by original singleton invariant.
            if kc==self.d:
                self.rel.append(h); self.rk.append(self.d); self.rp.append(1.)
            else:
                hist=np.bincount(m,minlength=self.d+1)
                hist_same=np.bincount(m[same],minlength=self.d+1)
                nt=np.cumsum(hist[::-1])[::-1]; ns=np.cumsum(hist_same[::-1])[::-1]
                purity=ns/np.maximum(nt,1)
                candidates=np.flatnonzero((purity>=.85)&(ns>=len(h)))
                r=int(candidates[0]) if len(candidates) else kc+1
                self.rel.append(np.flatnonzero(same&(m>=r))); self.rk.append(r); self.rp.append(float(purity[r]))
            self.rel_s+=perf_counter()-t; t=perf_counter()
            opp=np.flatnonzero(~same)
            # Witnesses: top 5 conflicting objects by epsilon count; then L1 for ties.
            if len(opp):
                oo=np.lexsort((opp,np.abs(self.x[opp]-self.x[i]).mean(1),-m[opp]))
                opp=opp[oo[:5]]
            self.opp.append(opp); self.opp_s+=perf_counter()-t
        self.cache={}

    def prep_time(self,mode):
        return self.common_s+(self.hom_s if mode not in ("STD","CD") else 0)+(self.rel_s if mode=="I-REL" else 0)+(self.opp_s if mode=="I-GUARD" else 0)

    def fixed(self,mode,r):
        key=(mode,r)
        if key not in self.cache:
            k=int(np.ceil(r*self.d-1e-10))
            self.cache[key]=[np.flatnonzero((self.M[i]>=k)&(self.same[i] if mode=="CD" else True))
                             for i in range(self.n)]
        return self.cache[key]

    def reflect(self,mode,seed,r=None,trace=False,shared=False):
        """One random permutation; independent RNG streams for permutation and center weights."""
        if mode not in ('STD','CD','HOM','I-NOV','I-REL','I-GUARD'):
            raise ValueError(mode)
        rng=np.random.default_rng(seed)
        perm=rng.permutation(self.n)
        object_draws=np.random.default_rng(np.random.SeedSequence([seed,991])).exponential(1,self.n) if shared else None
        covered=np.zeros(self.n,bool); pure_cover=covered.copy(); ambiguous=covered.copy()
        zz=[]; yy=[]; cc=[]; stability=[]; events=[]
        good=0; l1=0.; epsmatch=0.; total=0; pure_members=0; overlaps=0; expanded=0; repaired=0; radius_sum=0.
        fixed=self.fixed(mode,r) if mode in ('STD','CD') else None
        for i in perm:
            g=fixed[i] if fixed is not None else self.hom[i]
            rc=int(np.ceil(r*self.d-1e-10)) if fixed is not None else self.hk[i]
            oldfresh=g[~covered[g]]
            ex=False; rp=1.
            # Listen to coverage state before deciding whether expansion is warranted.
            if mode=='I-REL':
                candidate=self.rel[i]; new=candidate[~covered[candidate]]
                if len(new)-len(oldfresh)>=max(2,int(np.ceil(.25*len(oldfresh)))):
                    g=candidate; rc=self.rk[i]; rp=self.rp[i]; ex=True
            fresh=g[~covered[g]]
            if not len(fresh): continue
            assert i in g
            # Reproducible center-local exponential draws, even when other centers are skipped.
            if shared:
                weights=object_draws[g]
            else:
                crng=np.random.default_rng(np.random.SeedSequence([seed,int(i),991]))
                weights=crng.exponential(1,len(g))
            orig=(self.x[g]*weights[:,None]).sum(0)/weights.sum()
            z=arr(orig)
            rep=False
            if mode.startswith('I-'):
                # Covered members contribute 20% of their original weight.
                # This is a soft response: center stays in the granule.
                weights*=np.where(covered[g],.2,1.)
                z=arr((self.x[g]*weights[:,None]).sum(0)/weights.sum())
                if mode=='I-GUARD':
                    # Reasoning module compares expected with observed effects;
                    # guard against centroid crossing a competing-class region.
                    cand=arr([z,self.x[fresh].mean(0),self.x[i],orig])
                    own=similarity(self.x[fresh],cand).mean(0)
                    opp=self.opp[i]
                    other=similarity(self.x[opp],cand).max(0) if len(opp) else np.zeros(len(cand))
                    value=own-.5*np.maximum(0,other-own+.05)
                    best=int(value.argmax())
                    if value[best]-value[0]>.025:
                        z=cand[best]; rep=True
            labs=self.y[g]
            hist=np.bincount(labs,minlength=self.k); label=int(hist.argmax())
            if hist[self.y[i]] == hist.max(): label=int(self.y[i])
            if mode!='STD': assert np.all(labs==self.y[i]) and label==self.y[i]
            diff=np.abs(self.x[fresh]-z)
            q=(diff<=np.float32(EPS)).mean(0).astype(np.float32)
            mem=Memory(int(i),g,fresh,rc,q,rep,ex,rp)
            # Persistent reflection state uses only z/label/center/stability.
            zz.append(z); yy.append(label); cc.append(i); stability.append(mem.stability)
            total+=len(g); pure_members+=int(hist.max()); overlaps+=len(g)-len(fresh)
            good+=int((self.y[fresh]==label).sum()); l1+=float(diff.mean(1).sum())
            epsmatch+=float((diff<=np.float32(EPS)).mean(1).sum())
            if np.count_nonzero(hist)==1: pure_cover[g]=True
            else: ambiguous[g]=True
            expanded+=int(ex); repaired+=int(rep); radius_sum+=rc/self.d
            covered[g]=True
            if trace:
                events.append(dict(step=len(cc),center=int(i),members=len(g),fresh=len(fresh),
                                   covered=int(covered.sum()),radius_count=rc,expanded=ex,repaired=rep,
                                   shell_purity=rp,mean_stability=float(q.mean())))
            if covered.all(): break
        assert covered.all() and len(zz)>0 and good<=self.n
        z=arr(zz); labels=np.asarray(yy,dtype=int); q=arr(stability)
        L=len(z)
        measures=dict(n_proto=L,reduction=1-L/self.n,first_label=good/self.n,
                      lower_cover=pure_cover.mean(),upper_ambiguity=ambiguous.mean(),
                      purity=pure_members/total,mae=l1/self.n,eps_fidelity=epsmatch/self.n,
                      class_retention=len(np.unique(labels))/self.k,mean_radius=radius_sum/L,
                      mean_members=total/L,overlap=overlaps/total,expanded=expanded/L,repaired=repaired/L,
                      proto_bytes=z.nbytes+labels.nbytes,mem_bytes=z.nbytes+labels.nbytes+q.nbytes,
                      original_bytes=self.x.nbytes+self.y.nbytes)
        return Reflection(z,labels,np.array(cc),q,measures,events)

def neighbors(x,R,memory=False):
    w=.25+.75*R.stability if memory else None
    s=similarity(x,R.z,w)
    idx=np.argsort(-s,axis=1,kind='stable')[:,:min(9,len(R.z))]
    weights=np.take_along_axis(s,idx,axis=1)**2+1e-6
    return idx,weights

def supports(neigh,labels,k):
    idx,w=neigh
    p=((labels[idx][:,:,None]==np.arange(k)[None,None,:])*w[:,:,None]).sum(1)
    return p/p.sum(1,keepdims=True)

def predict(x,R,k,memory=False):
    return supports(neighbors(x,R,memory),R.labels,k)

def vote(pred,k):
    return (pred[...,None]==np.arange(k)).sum(0)

def choose(scores,primary=None,secondary=None):
    """Exact-score ties: compare specified tie-break scores, then class index."""
    cand=scores==scores.max(axis=1,keepdims=True)
    for s in (primary,secondary):
        if s is not None:
            v=np.where(cand,s,-np.inf)
            cand &= v==v.max(axis=1,keepdims=True)
    return cand.argmax(1)

def aggregate(P,meta=None):
    mean=P.mean(0); obs=vote(P.argmax(2),P.shape[2]); poss=P/np.maximum(P.max(2,keepdims=True),1e-12)
    out={'AVG':mean.argmax(1), 'PL':choose(obs,mean),'POSS-S':choose(poss.sum(0),mean)}
    if meta is not None:
        predicted=vote(meta,P.shape[2])
        out['SPA']=choose(2*obs-predicted,obs,mean)
    return out

def committee(env,test,mode,memory,seeds,r=None):
    """ERGR primary CSGs, and original paper SPA meta-CSGs on relabeled reflections.
    Neighbors reused so relabeling changes only supports, not geometry.
    """
    base=[]; tr=[]; holder=[]; refl=[]; gran_time=0.; t1=perf_counter(); predict_time=0.; tr_time=0.
    for seed in seeds:
        st=perf_counter(); R=env.reflect(mode,seed,r); gran_time+=perf_counter()-st
        st=perf_counter(); te_neigh=neighbors(test,R,memory)
        base.append(supports(te_neigh,R.labels,env.k))
        predict_time+=perf_counter()-st
        st=perf_counter()
        tr.append(predict(env.x,R,env.k,memory))
        tr_time+=perf_counter()-st
        holder.append((R,te_neigh)); refl.append(R.measures)
    P=np.asarray(base); trP=np.asarray(tr); h=trP.argmax(2); total=vote(h,env.k); sumprob=trP.sum(0)
    # Meta classification; leave-one-out committee vote counts on ORIGINAL centers, Eq. 19.
    st=perf_counter(); meta=[]
    for j,(R,nei) in enumerate(holder):
        others=total-(h[j,:,None]==np.arange(env.k))
        loo=choose(others,sumprob-trP[j])
        ml=loo[R.centers]
        meta.append(supports(nei,ml,env.k).argmax(1))
    meta=np.asarray(meta); meta_time=perf_counter()-st
    st=perf_counter(); res=aggregate(P,meta); aggregation_time=perf_counter()-st
    timings=dict(gran_s=gran_time,base_test_s=predict_time,train_vote_s=tr_time,
                 meta_s=meta_time,aggregation_s=aggregation_time,total_s=perf_counter()-t1)
    return P,meta,res,refl,timings
