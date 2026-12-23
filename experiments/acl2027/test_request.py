"""Independent tests of budget causality, coupling, trajectory KL and replay."""
import itertools
import math
import pytest
import torch
from tinyml_sglang.sampling import relaxed_law, direct_law, outer_check, block_draw
from tinyml_sglang.kl_budget import Account, PAD
from tinyml_sglang.acl_diagnostics import score


def kl(p, q):
    return (p * (p.log() - q.log())).sum(-1)


def laws(num, seed, dtype=torch.float64):
    gen = torch.Generator().manual_seed(seed)
    a, b = [torch.randn((num, 17), generator=gen, dtype=dtype) * 2 for _ in range(2)]
    p, r = a.softmax(-1), b.softmax(-1)
    return p, r, relaxed_law(p, r, 1., (1, 4))


@pytest.mark.parametrize("bound", [0., 1e-7, 0.5, 2., 5., 1e3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_prefix(bound, dtype):
    p,r,s = laws(86, 931, dtype)
    s[[2, 3, 8, 38]] = p[[2, 3, 8, 38]]
    full = Account(bound, "cpu", True)
    expected = full.plan(p, s)
    full.commit(86)
    # Process overlapping blocks, keeping the mismatching token and
    # rolling back arbitrary suffixes. Restore only what was used.
    acc = Account(bound, "cpu", True)
    result = []
    start = 0
    for n in (1, 5, 2, 39, 21, 18):
        end = start + 63
        y = acc.plan(p[start:end], s[start:end])
        acc.commit(torch.tensor(n))
        result.append(y[:n])
        start += n
    q = torch.cat(result)
    assert torch.allclose(expected, q, atol=1e-10, rtol=1e-10)
    assert torch.equal(q[:, (1,4)], p[:, (1,4)])
    assert torch.all((p.log()-q.log()).abs() <= 1.00001)
    assert abs(float(acc.balance-full.balance)) < 1.e-10
    assert kl(p.double(),q.double()).sum() <= bound+1e-5
    left = bound
    for a,b,x in zip(p.double(),s.double(),q.double()):
        # Independent, serial conditional law. No shared CUDA operations.
        k = max(0, float(kl(a,b)))
        raw = 0 if torch.equal(a,b) else k+PAD
        alpha = min(1., left/raw) if raw else 1.
        assert torch.allclose(x, (1-alpha)*a+alpha*b, atol=2e-6, rtol=1e-5)
        left = max(0., left-raw)


def test_enumerate():
    # Exhaustive stopped sequences. Probabilities at depth t depend on
    # every previous token. The final symbol ends a sequence immediately.
    ptotal, qtotal, divergence = [], [], []
    for budget in (0., 0.04, 0.13, 2.):
        paths = []
        def visit(path, a, b, bal, accrued):
            if len(path) == 5 or path[-1:] == (2,):
                assert accrued <= budget + 1e-12
                paths.append((a,b))
                return
            g = torch.Generator().manual_seed(1 + sum((x+1)*4**j for j,x in enumerate(path)))
            p,r = torch.randn((2,1,3),dtype=torch.float64,generator=g).softmax(-1)
            s = relaxed_law(p, r, 1., (2,))
            acc = Account(bal,"cpu", True)
            q = acc.plan(p,s)
            acc.commit(1)
            for i in range(3):
                visit(path+(i,),a*float(p[0,i]),b*float(q[0,i]),float(acc.balance),
                      accrued+float(kl(p,q)))
        visit((),1.,1.,budget,0.)
        assert len(paths) == 63
        assert abs(sum(a for a,b in paths)-1.) < 1e-12
        assert abs(sum(b for a,b in paths)-1.) < 1e-12
        assert sum(a*math.log(a/b) for a,b in paths) <= budget + 1e-12


def test_replay():
    p,r,s = laws(37, 410)
    ids = torch.arange(37) % 17
    for direct in (False, True):
        left = {b:b for b in (0.5, 2., 5.)}
        values = dict.fromkeys(left,0.)
        start = 0
        for n in (3,11,1,10,12):
            sl = slice(start,start+n)
            opts = dict(draft=ids[sl]) if direct else dict(replica_logits=r[sl].log())
            data = score(p[sl].log(),ids[sl],(1,4),balances=left,**opts)
            if not direct:
                assert abs(data["llr"] - float((r[sl].log()-p[sl].log()).gather(1,ids[sl,None]).sum())) < 3e-6
            for b in left:
                values[b] += data["sums"][("d" if direct else "s")+f"B{b:g}"][0]
            start += n
        assert all(-1e-10 <= v <= k+1e-9 for k,v in values.items())
        assert list(values.values()) == sorted(values.values())


def test_residual_and_bonus():
    p, r, s = laws(20, 11, torch.float32)
    gen = torch.Generator().manual_seed(87)
    candidates = torch.multinomial(r, 1, generator=gen).flatten()
    account = Account(0.04, "cpu", True)
    n, out = outer_check(p.log(),r,candidates,1.,(1,4),gen,True,account=account)
    assert n < 20 and account.rows == n+1
    assert torch.equal(out[:n],candidates[:n]) and out[n] != candidates[n]
    a = Account(0.02, "cpu", True)
    pred, pp = block_draw(p.log(), candidates[:-1], 1., (1,4), gen, account=a)
    assert len(pred)==len(p)
    a.commit(len(p))
    assert a.rows==len(p) and a.actual <= 0.02


def test_hier_inner_exact_outer_budget(monkeypatch):
    from tinyml_sglang.acl_diagnostics import Extension
    monkeypatch.setenv("STEVE_T1","1")
    monkeypatch.setenv("STEVE_REQUEST_BUDGET","2.0")
    ext = Extension("hier", 0., 4)
    ext.account = Account(2., "cpu", True)
    ext.stops = (1,4)
    p, r, _ = laws(5,41,torch.float32)
    ext.cache = r
    ext.check(p.log(),r.argmax(-1),1.)
    assert float(ext.account.balance) < 2.
