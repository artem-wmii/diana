"""New procedures operating only on training objects.
Each accepted granule owns the fresh objects and may contain already covered objects.
CM exchanges synchronous conflict messages, ADAPT listens to local coverage,
LISTEN protects minority-owned boundary objects by splitting the fresh cover.
"""
from granules import *
from dataclasses import dataclass

NEW=('I-CM','I-ADAPT','I-LISTEN')

class Interactive(Environment):
    def __init__(self,x,y,k):
        super().__init__(x,y,k)
        self.freq=np.bincount(y,minlength=k)
        self.adapt=[]
        for i in range(self.n):
            # One epsilon-count step beyond the homogeneous ball, conditional on local purity.
            threshold=max(0,self.hk[i]-1)
            shell=np.flatnonzero(self.M[i]>=threshold)
            same=shell[self.y[shell]==self.y[i]]
            pur=len(same)/len(shell)
            self.adapt.append((same,threshold,pur))
    def reflect_new(self,mode,seed,shared=True,trace=False):
        if mode not in NEW:return self.reflect(mode,seed,shared=shared,trace=trace)
        start=perf_counter()
        rng=np.random.default_rng(seed)
        draws=np.random.default_rng(np.random.SeedSequence([seed,991])).exponential(1,self.n)
        cover=np.zeros(self.n,bool); items=[]; expansion=0
        for i in rng.permutation(self.n):
            g=self.hom[i]; f=g[~cover[g]]; rc=self.hk[i]
            if mode=='I-ADAPT':
                cand,rr,purity=self.adapt[i]; ff=cand[~cover[cand]]
                if (self.hk[i]>1 and purity>=.85 and len(ff)-len(f)>=max(2,int(np.ceil(.25*len(f))))
                        and len(cand)<=3*len(g)):
                    g=cand;f=ff;rc=rr;expansion+=1
            if len(f)==0:continue
            w=draws[g].copy() if shared else np.random.default_rng(np.random.SeedSequence([seed,int(i),991])).exponential(1,len(g))
            w*=np.where(cover[g],.2,1.)
            z=arr(np.average(self.x[g],axis=0,weights=w))
            items.append(dict(center=int(i),members=g,fresh=f,z=z,rc=rc,action='accept'))
            cover[g]=True
            if cover.all():break
        assert cover.all()
        # Read immutable sender prototypes before any receiver updates.
        repairs=0; splits=0; messages=0
        Z=arr([it['z'] for it in items]); labels=np.array([self.y[it['center']] for it in items])
        if mode in ('I-CM','I-LISTEN'):
            # Each receiver listens to the three nearest opposing sender prototypes.
            mat=similarity(Z,Z)
            orig=items; items=[]
            for j,it in enumerate(orig):
                i=it['center'];f=it['fresh'];z=it['z']; c=self.y[i]
                other=np.flatnonzero(labels!=c)
                other=other[np.argsort(-mat[j,other],kind='stable')[:3]]
                witnesses=arr(np.concatenate((Z[other],self.x[self.opp[i]]),axis=0))
                if len(witnesses)==0:items.append(it);continue
                messages+=len(other)
                own=similarity(self.x[f],z[None,:])[:,0]
                opp=similarity(self.x[f],witnesses).max(1)
                margin=own-opp
                # A conflict is persistent if a fresh object resembles an opposing sender
                # at least as strongly as its current representative.
                risky=margin<.025
                it['conflicts']=int(risky.sum());it['senders']=len(other)
                if mode=='I-CM' and risky.any():
                    candidates=arr([z,self.x[f].mean(0),self.x[f[np.argmin(margin)]],self.x[i]])
                    s=similarity(self.x[f],candidates)
                    o=similarity(witnesses,candidates).max(0)
                    # Penalise loss of worst-quartile representation and conflict proximity.
                    obj=.7*s.mean(0)+.3*np.quantile(s,.25,axis=0)-.5*np.maximum(0,o-s.mean(0)+.025)
                    ix=int(obj.argmax())
                    if obj[ix]>obj[0]+.005:
                        it['z']=candidates[ix]; it['action']='repair'; repairs+=1
                if mode=='I-LISTEN' and len(f)>=3 and self.freq[c]<self.n/self.k and risky.any() and (~risky).any():
                    # A second representative is allocated only to a conflicting minority subset.
                    # Both children own disjoint subsets of the original fresh objects.
                    for mask,tag in [(~risky,'retain'),(risky,'split')]:
                        ff=f[mask]; center=int(ff[np.argmin(np.abs(self.x[ff]-self.x[ff].mean(0)).mean(1))])
                        items.append(dict(center=center,members=ff,fresh=ff,z=arr(self.x[ff].mean(0)),rc=it['rc'],action=tag,conflicts=int(tag=='split')*len(ff),senders=len(other)))
                    splits+=1;continue
                items.append(it)
        q=[];zz=[];cc=[];yy=[];loss=0.;eps=0.;total=0;events=[]
        owned=np.concatenate([it['fresh'] for it in items]);assert np.array_equal(np.sort(owned),np.arange(self.n))
        for it in items:
            f=it['fresh'];i=it['center'];z=it['z'];diff=np.abs(self.x[f]-z)
            assert np.all(self.y[f]==self.y[i])
            q.append((diff<=EPS).mean(0));zz.append(z);cc.append(i);yy.append(self.y[i])
            loss+=diff.mean(1).sum();eps+=(diff<=EPS).mean(1).sum();total+=len(it['members'])
            if trace:events.append(dict(center=i,action=it['action'],fresh=f.tolist(),members=it['members'].tolist(),radius=it['rc'],conflicts=it.get('conflicts',0),senders=it.get('senders',0),representative=z.tolist()))
        Z=arr(zz);q=arr(q);Y=np.array(yy);L=len(Y)
        measures=dict(n_proto=L,reduction=1-L/self.n,first_label=1.,lower_cover=1.,upper_ambiguity=0.,purity=1.,mae=loss/self.n,eps_fidelity=eps/self.n,class_retention=len(np.unique(Y))/self.k,mean_radius=np.mean([a['rc']/self.d for a in items]),mean_members=total/L,overlap=(total-self.n)/total,expanded=expansion/L,repaired=repairs/L,splits=splits,messages=messages,proto_bytes=Z.nbytes+Y.nbytes,mem_bytes=Z.nbytes+Y.nbytes+q.nbytes,original_bytes=self.x.nbytes+self.y.nbytes)
        return Reflection(Z,Y,np.array(cc),q,measures,events)

def balanced_support(nei,labels,k):
    p=supports(nei,labels,k)
    w=1/np.sqrt(np.maximum(np.bincount(labels,minlength=k),1))
    p=p*w
    return p/p.sum(1,keepdims=True)
