"""Offline forward and reverse KL sufficient statistics on the appropriate histories."""
import math
import torch
from .sampling import relaxed_law, direct_law


def score_path_rows(p, ids, stops, state, *, replica_logits=None, draft=None, native=False):
    """Use the posterior of a single route selected before generating the answer."""
    assert state is not None and (replica_logits is None)!=(draft is None)
    if native:
        assert replica_logits is not None
        q=replica_logits.double().softmax(-1)
    elif draft is None:
        r=replica_logits.double().softmax(-1)
        q=relaxed_law(p,r,1.,stops)
    else:
        q=direct_law(torch.cat((p,p[-1:])),draft.clamp_min(0),1.,stops)[:-1]
        q[draft<0]=p[draft<0]
    assert (q>0).all() and (p>0).all()
    lp,lq=p.log(),q.log()
    lr=(lq-lp).gather(1,ids).flatten()
    start=state.get("evidence",0.)
    score=start+lr.cumsum(0)
    # Posterior must not use the token whose distribution we are scoring.
    before=torch.cat((lr.new_tensor([start]),score[:-1]))
    state["evidence"]=score[-1].item()
    entropy=-(p*lp).sum(-1)
    surprise=-lp.gather(1,ids).flatten()
    own_entropy=-(q*lq).sum(-1)
    def measures(z):
        lz=z.log()
        d=lz-lp
        diff=(z-p).abs()
        assert (z.sum(-1)-1).abs().max()<1.e-9
        mask=d.abs()>1.+1.e-8
        return torch.stack([-(p*d).sum(),(z*d).sum(),.5*diff.sum(),
                            (p*mask).sum(),(z*mask).sum(),diff[:,stops].sum(),
                            d.gather(1,ids).sum()]).tolist()
    results={"law":measures(q)}
    if native:
        w=torch.sigmoid(math.log(4.)+before)[:,None]
        results["mix20"]=measures((1.-w)*p+w*q)
    else:
        assert max(results["law"][3:6])<1.e-8 and lr.abs().max()<=1.+1.e-8
    return dict(sums={k:v[:3] for k,v in results.items()},duplex=results,
                p_entropy=entropy.tolist(),surprisal=surprise.sum().item(),
                q_entropy=own_entropy.sum().item(),evidence=state["evidence"])
