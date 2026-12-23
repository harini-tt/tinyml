import os
from types import SimpleNamespace
import pytest
import torch
from tinyml_sglang.presets import PROFILES, preset_probs, audit_filter
from tinyml_sglang.acl_diagnostics import Extension
from .run_arm import arguments, sampling, configure
from .preset_suite import preset_plan, parse, ARMS
from .test_controls import batch


def oracle(z, model):
    temp, cutoff, k = PROFILES[model]
    v,idx = (z/temp).softmax(-1).topk(k or z.shape[-1])
    kept = v*(v.cumsum(-1)-v<cutoff)
    return torch.zeros_like(z).scatter_(1,idx,kept/kept.sum(-1,keepdim=True))


@pytest.mark.parametrize("model",PROFILES)
def test_preset(model,tmp_path,monkeypatch):
    temp, cutoff, k=PROFILES[model]
    for stage in ("nsmoke","npilot","preset"):
        a=parse([stage,"--root",str(tmp_path/stage),"--seed","43" if stage=="preset" else "17",
                 "--model",model,"--dry"])
        plans=preset_plan(a)
        assert set(arm for arm,_ in plans)==set(ARMS)
        for name,cmd in plans:
            parsed=arguments(cmd)
            assert parsed.temp==temp and parsed.standard_filter and not parsed.teacher
            assert parsed.stock==(name in ("direct0","replica"))
            _,env,*_=configure(parsed,check=False)
            if name!="bf16":assert env["STEVE_STANDARD_PRESET"]==model
            assert "STEVE_QWEN_SAMPLE" not in env
            params=sampling(dict(input_ids=[2,8,3],cap=10),{1},parsed.temp,model)
            assert (params["temperature"],params["top_p"],params["top_k"])==(temp,cutoff,k or -1)
    monkeypatch.setenv("STEVE_T1","1")
    monkeypatch.setenv("STEVE_STANDARD_PRESET",model)
    for mode in ("hier","off"):
        with pytest.raises(ValueError):Extension(mode,1,10).start(batch("wrong",20),{0})
        b=batch("valid",20)
        p=b.reqs[0].sampling_params
        p.temperature,p.top_k,p.top_p=temp,k or -1,cutoff
        Extension(mode,1,10).start(b,{0})
    z=torch.randn(20,321,generator=torch.Generator().manual_seed(903))
    out=oracle(z,model)
    audit_filter(z,out,model)
    with pytest.raises(AssertionError):audit_filter(z,out.roll(7,-1),model)
    with pytest.raises(AssertionError):audit_filter(z,z.softmax(-1),model)


@pytest.mark.parametrize("model",PROFILES)
@pytest.mark.skipif(os.getenv("ACL_TEST_DEVICE")!="cuda",reason="requires pinned SGLang kernels")
def test_device_preset(model):
    from sglang.srt.runtime_context import create_context, use_context
    from sglang.srt.server_args import ServerArgs
    temp,cutoff,k=PROFILES[model]
    params=SimpleNamespace(temperatures=torch.tensor([[temp]],device="cuda"),
        top_ks=torch.tensor([k or 1<<30],device="cuda",dtype=torch.int32),
        top_ps=torch.tensor([cutoff],device="cuda"),need_top_k_sampling=bool(k),
        need_top_p_sampling=True,need_min_p_sampling=False,sampling_seed=None)
    z=torch.randn((26,151936 if k else 128256),generator=torch.Generator(device="cuda").manual_seed(4110),device="cuda")
    z[3:12]*=3
    z[12:]*=8
    server=ServerArgs(model_path="Qwen/Qwen3-8B" if k else "meta-llama/Llama-3.1-8B-Instruct",
                      dtype="bfloat16",skip_tokenizer_init=True,max_running_requests=1)
    with use_context(create_context(server,role="scheduler")):
        out=preset_probs(z,params,model,audit=True)
    truth=oracle(z,model)
    # For broad nuclei float32 cutoff rounding may affect a boundary token.
    assert (out-truth).abs().sum(-1).max()<2.e-4
