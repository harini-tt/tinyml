"""DeepSpec block7 predicts from [0..6]. SGLang consumes [1..6].
Keep the first six predictions and the original 7-position attention context.
Both direct and hierarchy use this same mapping before graph sampling.
"""
import logging
log=logging.getLogger(__name__)
def align(h):
    assert h.ndim==2 and h.shape[0]%7==0
    return h.view(-1,7,h.shape[1]).roll(1,1).reshape_as(h)
def shifted(original,model,*a,**kw):
    out=original(model,*a,**kw)
    h=out.hidden_states
    assert h.shape[-1]==5120
    if not getattr(model,'_aligned_ds7',False):
        log.warning('DeepSpec Qwen3-14B block7 alignment active, first six proposals')
        model._aligned_ds7=True
    out.hidden_states=align(h)
    return out
