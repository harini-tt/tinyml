"""Nested maximal coupling. Check the inner law, rollbacks and the actual outer law."""
from types import SimpleNamespace

import pytest
import torch

from tinyml_sglang.acl_diagnostics import Extension
from tinyml_sglang.distribution_draft import DraftRows, sampled_block
from tinyml_sglang.sampling import outer_check, relaxed_law


@pytest.mark.parametrize("width", [10, 16])
def test_worker_selects_replica_quantized_head(width):
    from tinyml_sglang.worker import build_worker_class

    class Base:
        def forward_batch_generation(self, batch):
            raise AssertionError()

        def _maybe_build_draft_sampler(self):
            return "stock"

        def _greedy_sample_from_vocab_parallel_head(self, **kwargs):
            return "greedy"

    cls = build_worker_class(Base, "hier")
    w = object.__new__(cls)
    w._acl = SimpleNamespace(full=True)
    w.block_size = width
    z = torch.randn(width-1, 20)
    z[:, -1] = 1e6  # A padded token must never be proposed.
    head = SimpleNamespace(org_vocab_size=19, quant_method=SimpleNamespace(apply=lambda h,x,b: x))
    def draw():
        return w._greedy_sample_from_vocab_parallel_head(hidden_states=z, lm_head=head)
    assert w._maybe_build_draft_sampler() is None
    for i in range(2):
        ids = draw()
        assert torch.equal(w._acl.draft_rows.ids, ids)
        assert (ids < 19).all()
        torch.testing.assert_close(w._acl.draft_rows.prob, z[:, :-1].softmax(-1))
        z[:, :19].neg_()
    w._acl.full = False
    assert w._maybe_build_draft_sampler() == "stock"
    assert draw() == "greedy"


@pytest.mark.parametrize("delta", [0.,1.])
def test_nested_laws(delta):
    # Deliberately distinct q, r and p with a protected stop at index three.
    g=torch.Generator().manual_seed(876)
    q=torch.tensor([[.56,.15,.2,.09]])
    r=torch.tensor([[.20,.20,.30,.30]])
    p=torch.tensor([[.40,.20,.30,.10]])
    z=r.log().repeat(2,1)
    out=torch.zeros(4,4)
    for i in range(4200):
        proposal=torch.multinomial(q,1,generator=g).flatten()
        block,rows=sampled_block(z,proposal,q,0.,(3,),generator=g,return_distribution=True)
        accepted,token=outer_check(p.log(),rows[:1],block[:1],delta,(3,),generator=g)
        assert accepted == int(block[0]==token[0])
        out[int(block[0]),int(token[0])]+=1
    joint=out/out.sum()
    want=relaxed_law(p,r,delta,(3,))
    assert (joint.sum(1)-r).abs().max()<.034
    assert (joint.sum(0)-want).abs().max()<.034
    assert abs(float(joint.trace()-torch.minimum(want,r).sum()))<.032
    assert want[0,3]==p[0,3]
    with pytest.raises(AssertionError):
        sampled_block(z,proposal,q,1.,(3,),generator=g,return_distribution=True)


@pytest.mark.parametrize("k",[10,16])
def test_nested_cache(k,monkeypatch):
    monkeypatch.setenv("STEVE_T1","1")
    monkeypatch.setenv("STEVE_FULL_DRAFT","1")
    monkeypatch.setenv("STEVE_CHECK","1")
    e=Extension("hier",0.,k)
    e.draft_rows=DraftRows(torch.zeros(19,2),k)
    e.stops=(18,)
    e.inner_trace=[]
    g=torch.Generator().manual_seed(129)
    for size in (64,32,13,1):
        expected=[]
        while len(expected)<size:
            d=e.draft_rows.draw(torch.randn(k-1,19,generator=g),g)
            z=torch.randn(k,19,generator=g)
            kw=dict(next_token_logits=z,bs=1,candidates=torch.cat([torch.tensor([7]),d]),
                    sampling_info=SimpleNamespace(is_all_greedy=False))
            e.block(kw)
            emitted=kw["target_predict"].flatten()
            n=int((emitted[:-1]==d).int().cumprod(0).sum())+1
            e.after_block((None, torch.tensor([n]),None,emitted))
            take=min(size-len(expected),n)
            e.append(len(expected),take,64,"cpu")
            expected.extend(z.softmax(-1)[:take])
        assert torch.equal(e.cache[:size],torch.stack(expected))
        assert len(e.inner_trace)>0
        e.inner_trace.clear()
    monkeypatch.setenv("STEVE_REQUEST_BUDGET","2")
    with pytest.raises(AssertionError):
        Extension("hier",0.,k)


@pytest.mark.parametrize("model",["qwen3_8b","llama31_8b"])
def test_inner_configs(model):
    from .inner_suite import parse, plan, STAGES
    from .run_arm import arguments, configure
    for stage in STAGES:
        a=parse([stage,"--model",model,"--root","runs/"+stage,"--dry"])
        for name,argv in plan(a):
            x=arguments(argv)
            cmd,env,role,cfg=configure(x,check=False)
            assert env["STEVE_T1"]=="1"
            assert (env.get("STEVE_ROUTE")=="1")==name.startswith("route")
            if name in ("routeD","routeF"):
                assert role=="target_drafted" and x.arm=="direct_d1" and x.full_draft==(name=="routeF")
                continue
            assert role=="inner"
            assert (env.get("STEVE_FULL_DRAFT")=="1")==name.startswith("inner")
            assert env["TINYML_HIER_BUFFER"]==("32" if name.endswith("0") else "64")
            assert any("drafter-int4" in str(item) for item in cmd)


def test_route_subprocess_plan(monkeypatch,tmp_path):
    # The shared suite must accept each name before launching a GPU process.
    from . import suite,inner_suite
    a=inner_suite.parse(["ismoke","--model","qwen3_8b","--root",str(tmp_path),"--dry"])
    monkeypatch.setattr(suite,"selection",lambda p:([dict(prompt_id="smoke/one")],set(),{}))
    monkeypatch.setattr(suite,"configure",lambda p,check:([],{},"dry",None))
    suite.main(a,planner=inner_suite.plan)


@pytest.mark.parametrize("mode",["hier","relaxed","full"])
def test_hidden_route_resets_and_matches_each_branch(monkeypatch,mode):
    """With common random bits, each chosen branch yields the reference block."""
    monkeypatch.setenv("STEVE_T1","1")
    monkeypatch.setenv("STEVE_ROUTE","1")
    if mode=="full":
        monkeypatch.setenv("STEVE_FULL_DRAFT","1")
    e=Extension("hier" if mode=="hier" else "relaxed", 0. if mode=="hier" else 1.,10)
    if mode=="full":e.draft_rows=DraftRows(torch.zeros(7,2),10)
    params=SimpleNamespace(max_new_tokens=200,temperature=1.,top_p=1.,min_p=0.,
                            top_k=-1,repetition_penalty=1.,frequency_penalty=0.,presence_penalty=0.)
    for i,exact in enumerate([True,False,False,True,False,True,True]):
        rid=str(i)*31+("e" if exact else "f")
        batch=SimpleNamespace(reqs=[SimpleNamespace(rid=rid,sampling_params=params)])
        e.start(batch,{6})
        assert e.exhausted==exact
        if mode=="hier":
            assert e.active_cap(64)==(32 if exact else 64)
        g=torch.Generator().manual_seed(650+i)
        r=torch.randn(10,7,generator=g)
        prop=torch.randn(9,7,generator=g)
        d=prop.argmax(-1) if mode!="full" else e.draft_rows.draw(prop,g)
        kw=dict(next_token_logits=r,bs=1,candidates=torch.cat([torch.tensor([5]),d]),
                sampling_info=SimpleNamespace(is_all_greedy=False))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(300+i)
            e.block(kw)
            result=kw["target_predict"].flatten()
            torch.manual_seed(300+i)
            if mode=="full":
                expect=sampled_block(r,d,e.draft_rows.prob,0. if exact else 1.,(6,))
            else:
                from tinyml_sglang.sampling import block_draw
                expect,_=block_draw(r,d,0. if exact or mode=="hier" else 1.,(6,))
            assert torch.equal(result,expect)
            if mode=="hier":
                z=torch.randn(1,7,generator=g)
                cand=result[:1]
                e.append(0,1,64,"cpu")
                torch.manual_seed(777+i)
                n,y=e.check(z,cand,1.)
                torch.manual_seed(777+i)
                m,w=outer_check(z,r[:1].softmax(-1),cand,0. if exact else 1.,(6,))
                assert n==m and torch.equal(y,w)


def test_route_law_and_sharpness():
    import math
    a=math.exp(-2.)
    p=torch.tensor([.5,.5],dtype=torch.float64)
    s=torch.tensor([.75,.25],dtype=torch.float64)
    overlap=float((p*s).sqrt().sum())
    # Direct enumeration of the hidden branch, including the posterior
    # branch weights after the first and second draw.
    for x in (0,1):
        for y in (0,1):
            z=a*p[x]+(1-a)*s[x]
            w=(1-a)*s[x]/z
            cond=(1-w)*p+w*s
            assert math.isclose(float(z*cond[y]),float(a*p[x]*p[y]+(1-a)*s[x]*s[y]))
            assert abs(float((p[y]/cond[y]).log()))<=1
    for n in (1,6,50,200,400):
        kl=sum(math.comb(n,k)*.5**n*(-math.log(a+(1-a)*1.5**k*.5**(n-k))) for k in range(n+1))
        assert kl<=2+1e-12 and 2-kl <= 2*math.sqrt((1-a)/a)*overlap**n + 1.e-12
    assert kl>1.999
