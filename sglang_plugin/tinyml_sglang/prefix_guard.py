"""Symmetric log-likelihood-ratio guard for point-mass or replica drafts.

Accept/reject Y at position j under the usual relaxed law until the
*previous* emitted prefix has reached the threshold. Continue under the
exact target. Only one scan of candidate likelihood ratios is needed.
"""
from __future__ import annotations
import math
import torch

ROUNDING = 2.e-6


def log_weight(p, s, ids):
    j=ids.long().reshape(-1,1)
    a=p.gather(1,j).flatten().double()
    b=s.gather(1,j).flatten().double()
    # Never accept zero-target proposals. Such a row's through-state is
    # unused, including the weights for the discarded future candidates.
    return torch.where(a==b,0.,b.log()-a.log())


class PrefixGuard:
    def __init__(self, bound, delta, device, audit=False):
        assert math.isfinite(bound) and 0<delta<=1 and bound>=delta
        self.bound=bound
        self.delta=delta
        self.margin=bound-delta-ROUNDING
        self.score=torch.zeros((),dtype=torch.float64,device=device)
        self.pending=None
        self.audit=audit
        self.log=[]

    def closed(self):
        return abs(float(self.score))>=self.margin

    def plan(self,p,s,cand):
        """The last row in a direct block is always an exact bonus."""
        assert self.pending is None and p.shape==s.shape and len(p)
        assert len(cand) in (len(p),len(p)-1)
        z=log_weight(p[:len(cand)],s[:len(cand)],cand)
        zero=self.score.new_zeros(1)
        previous=torch.cat([zero,z.cumsum(0)])[:len(p)]
        open_rows=((previous+self.score).abs()<self.margin).int().cumprod(0).bool()
        law=torch.where(open_rows[:,None],s,p)
        self.pending=p,law,cand,open_rows
        if self.audit:
            assert torch.isfinite(law).all()
            assert torch.allclose(law.sum(-1),torch.ones(len(law),device=p.device,dtype=law.dtype),atol=2e-5)
            assert (law>=0).all()
        return law

    def commit(self,n,tokens):
        """Recompute on emitted IDs. Discard all suffixes, including their switches."""
        p,law,cand,open_rows=self.pending
        # Direct acceptance hands back a fixed-size output whose prefix is
        # valid. Pad positions after n are never read from the vocabulary.
        keep=torch.arange(len(p),device=p.device)<n
        ids=torch.where(keep,tokens.flatten()[:len(p)],0)
        values=torch.where(keep,log_weight(p,law,ids),0.)
        if self.audit:
            current=float(self.score)
            count=int(n)
            assert 1<=count<=len(p)
            assert torch.equal(ids[:count-1],cand[:count-1])
            path=values[:count].tolist()
            for j,w in enumerate(path):
                active=abs(current)<self.margin
                assert bool(open_rows[j])==active
                if not active:
                    assert w==0.
                assert abs(w)<=self.delta+ROUNDING
                current+=w
                assert abs(current)<=self.bound+1e-9
            self.log=path
            assert abs(current-(float(self.score)+float(values.sum())))<1.e-10
        self.score=self.score+values.sum()
        self.pending=None
