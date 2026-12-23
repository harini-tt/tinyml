"""Evaluate a stochastic block draft without making block boundaries observable.

Only for offline teacher forcing. Let an age be the number of accepted
proposals in the unfinished block. Conditional on its starting prefix, the
block proposal coordinates are independent and the bonus has law p.
Integrate over ages with weights under the decoder being evaluated, even
though the trajectory being replayed was sampled from the target.
"""
import torch
from .sampling import relaxed_law, direct_law


class Marginal:
    def __init__(self, width, stops, *, delta=1., audit=False):
        assert width>=2 and 0<=delta<=1
        self.width=width
        self.stops=tuple(stops)
        self.delta=delta
        self.audit=audit
        self.history=[]
        self.w=None
        self.deterministic_age=0

    def advance(self, p, fresh, y):
        """Return conditional law, upper bound before marginalizing, and a point-mass control."""
        k=self.width-1
        assert p.ndim==1 and fresh.shape==(k,len(p)) and p.dtype==torch.float64
        if self.w is None:
            self.w=p.new_zeros(k+1)
            self.w[0]=1
        # Independent of future teacher tokens. Keep the precomputed rows
        # for the last k starts. The CUDA graph reuses its output buffer.
        self.history.insert(0,fresh.clone())
        del self.history[k:]
        q=torch.stack([block[j] for j,block in enumerate(self.history)]).double()
        n=len(q)
        q=q/q.sum(-1,keepdim=True)
        r=relaxed_law(p[None].expand_as(q),q,self.delta,self.stops)
        w=self.w
        v=w[:n]
        conditional=(v[:,None]*r).sum(0)+w[k]*p
        upper=(v*((p.log()-r.log())*p).sum(1)).sum()
        # Both acceptances and corrections can generate the observed y.
        # At a bonus position all the probability flows to a fresh start.
        accepted=v*torch.minimum(q[:,y],r[:,y])
        reset=(v*(r[:,y]-q[:,y]).clamp_min(0)).sum()+w[k]*p[y]
        weight=w.new_zeros(k+1)
        weight[0]=reset
        weight[1:n+1]=accepted
        self.w=weight/conditional[y]
        a=self.deterministic_age
        if a==k:
            point=p
            self.deterministic_age=0
        else:
            assert a<n
            draft=q[a].argmax()
            point=direct_law(p.expand(2,-1),draft[None],self.delta,self.stops)[0]
            self.deterministic_age=a+1 if int(draft)==int(y) else 0
        if self.audit:
            assert (q>=0).all() and (p>0).all() and abs(float(p.sum())-1)<1.e-8
            assert (self.w>=0).all() and abs(float(self.w.sum())-1)<1.e-8
            assert abs(float(conditional.sum())-1.)<1.e-8 and (conditional>0).all()
            assert torch.allclose(conditional[list(self.stops)],p[list(self.stops)],rtol=1.e-8,atol=1.e-12)
            assert (conditional.log()-p.log()).abs().max()<=self.delta+1.e-8
        return conditional,upper,point

    def score(self, logits, rows, token):
        assert logits.ndim==1
        p=logits.double().softmax(-1)
        y=int(token)
        s,upper,point=self.advance(p,rows,y)
        logp=p.log()
        def measures(q):
            diff=logp-q.log()
            return torch.stack([p@diff,-(q@diff),.5*(p-q).abs().sum()])
        kl,ctrl=measures(s),measures(point)
        top,maximum=logits.max(0)
        stats=torch.stack([upper,logp[y]-s[y].log(),logp[y]-point[y].log(),
                           self.w.sum(),self.w.max(),-logp[y],-(p@logp),
                           top-logits[y],(maximum!=y).double(),*kl,*ctrl]).tolist()
        return dict(n=1,conditional_bound=stats[0],realized=stats[1],realized_point=stats[2],
                    mass=stats[3],posterior_max=stats[4],surprisal=stats[5],entropy=stats[6],
                    gaps=[stats[7]],argmax_miss=[bool(stats[8])],
                    sums={"full":stats[9:12],"point":stats[12:15]})
