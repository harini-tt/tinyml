"""Validate and time Blackwell BF16 and NVFP4 projections at the serving widths."""

import argparse
from itertools import cycle
import json
import os
from pathlib import Path
from statistics import median

import torch
from steve.utils import write_json
from sglang_engine.gemm_bench import SHAPES, timed
from tools.engaging_bench import digest

WIDTHS = (1, 16, 48, 64)


def prepare(packed, scales, alpha, kind):
    from sglang.srt.layers.quantization.utils import swizzle_blockscale

    swizzled = swizzle_blockscale(scales)
    if kind == "w4a16":
        from flashinfer import prepare_bf16_fp4_weights
        return prepare_bf16_fp4_weights(packed, swizzled, alpha, backend="cute-dsl")
    return packed.T, swizzled.T, alpha


def projection(kind, x, weight):
    from flashinfer import mm_bf16_fp4, mm_fp4
    from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

    w, scales, alpha = weight
    if kind == "w4a16":
        return mm_bf16_fp4(x,w,scales,alpha,backend="cute-dsl",out_dtype=x.dtype)
    xq, xs = fp4_quantize(x, alpha)
    return mm_fp4(xq,w,xs,scales,alpha,x.dtype,backend="cute-dsl")


def smoke(kind):
    n, k = 4096, 4096
    packed=torch.randint(0,256,(n,k//2),device="cuda",dtype=torch.uint8)
    scales=(2.**torch.randint(-3,3,(n,k//16),device="cuda")).to(torch.float8_e4m3fn)
    levels=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],device="cuda")
    q=levels[torch.stack((packed&15,packed>>4),dim=-1).flatten(1).long()]
    dense=q*scales.float().repeat_interleave(16,dim=1)
    alpha=torch.ones(1,device="cuda")
    w=prepare(packed,scales,alpha,kind)
    errors={}
    for m in WIDTHS:
        codes=torch.randint(0,16,(m,k//16,16),device="cuda")
        codes[:,:,0]=7
        activation_scale=2.**torch.randint(-2,3,(m,k//16,1),device="cuda")
        x=(levels[codes]*activation_scale).reshape(m,k).bfloat16()
        ref=x.float() @ dense.T
        actual=projection(kind,x,w)
        error=float((actual.float()-ref).norm()/ref.norm())
        if actual.shape!=ref.shape or not error<.014:
            raise ValueError(f"Independent packed-matrix control failed for {kind} at M={m}: {error}")
        errors[m]=error
    return errors


def measure(n,k,schemes):
    dense=[torch.randn(n,k,device="cuda",dtype=torch.bfloat16) for _ in range(8)]
    packed=[torch.randint(0,256,(n,k//2),device="cuda",dtype=torch.uint8) for _ in range(8)]
    scales=[torch.ones((n,k//16),device="cuda").to(torch.float8_e4m3fn) for _ in range(8)]
    alpha=torch.ones(1,device="cuda")
    all_weights={s:[prepare(w,scale,alpha,s) for w,scale in zip(packed,scales)] for s in schemes}
    rows=[]
    for m in WIDTHS:
        x=torch.randn((m,k),device="cuda",dtype=torch.bfloat16)
        dense_cycle=cycle(dense)
        iters={s:cycle(w) for s,w in all_weights.items()}
        keys=["bf16",*schemes]
        samples={s:[] for s in keys}
        def dense_call():
            return torch.nn.functional.linear(x,next(dense_cycle))
        for i in range(6):
            order=keys[i%len(keys):]+keys[:i%len(keys)]
            for key in order if i<3 else order[::-1]:
                call=dense_call if key=="bf16" else lambda: projection(key,x,next(iters[key]))
                samples[key].append(1000*timed(torch,call,iterations=320))
        rows.append(dict(n=n,k=k,m=m,raw_ms=samples,median_ms={s:median(v) for s,v in samples.items()}))
    return rows


def main():
    par=argparse.ArgumentParser(description=__doc__)
    par.add_argument("out",type=Path)
    args=par.parse_args()
    gpu=torch.cuda.get_device_properties(0)
    if torch.cuda.device_count()!=1 or "B200" not in gpu.name or gpu.major!=10:
        raise ValueError(f"Expected one B200, received {gpu.name}")
    torch.manual_seed(42703)
    torch.backends.cuda.matmul.allow_tf32=False
    checks={"w4a16":smoke("w4a16")}
    unavailable={}
    try:
        checks["w4a4"]=smoke("w4a4")
    except (RuntimeError, ValueError, ImportError, NotImplementedError) as exc:
        unavailable["w4a4"]=f"{type(exc).__name__}: {exc}"[:1400]
    rows=[]
    for layer,n,k in SHAPES["qwen3_8b"]:
        rows.extend(dict(layer=layer,**row) for row in measure(n,k,list(checks)))
    summ={w:{s:sum(r["median_ms"][s] for r in rows if r["m"]==w) for s in ["bf16",*checks]} for w in WIDTHS}
    advance="w4a4" in checks and summ[16]["w4a16"]/summ[16]["w4a4"]>=1.15 and all(
        r["median_ms"]["w4a4"]<=r["median_ms"]["w4a16"] for r in rows if r["m"]==16)
    write_json(args.out,dict(job=os.environ["SLURM_JOB_ID"],gpu=gpu.name,uuid=str(gpu.uuid),torch=torch.__version__,
            cuda=torch.version.cuda,checks=checks,unavailable=unavailable,rows=rows,sums_ms=summ,
            advance_w4a4=advance,script_sha256=digest(Path(__file__))))
    print(json.dumps(summ))


if __name__=="__main__":
    main()
