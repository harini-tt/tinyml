import pytest
from . import transfer_suite as suite
from .transfer_panel import normalize, rank, SEED
from .run_arm import arguments
from .request_analysis import compare


@pytest.mark.parametrize("model",["qwen3_8b","llama31_8b"])
@pytest.mark.parametrize("stage",suite.STAGES)
def test_arms(stage,model,tmp_path):
    a=suite.parse([stage,"--root",str(tmp_path/stage),"--model",model,"--dry"])
    jobs=suite.plan(a)
    assert len(jobs)==len(set(name for name,cmd in jobs))
    assert tuple(name for name,_ in jobs)==suite.names(stage)
    for tag,cmd in jobs:
        p=arguments(cmd)
        assert p.model==model and p.seed==SEED and p.panel==suite.panel(stage)
        assert not p.draft4 and not p.long and not p.ids
        if tag in (*suite.REPLAY,"marginal"):
            assert p.teacher.parent.name=="bf16" and p.kl and p.temp==0
            assert p.teacher.parent.parent.name==("hpilot" if stage=="hpilot" else "htime")
        else:
            assert not p.teacher and p.temp==1
        if stage.startswith("h") and stage!="hsmoke":
            assert tag in suite.SUPPORT


def test_exclusion():
    assert normalize("This is a Test.")==normalize("this  IS A test! ")
    assert rank({"prompt_id":"a","answer":"2"})==rank({"prompt_id":"a","answer":"b"})


def test_grading():
    rows=[]
    for task in ("gsm8k","mbpp","alpaca"):
        for method in ("s1","direct1"):
            q=dict(model="qwen",method=method,seed=SEED,prompt_id=task,task=task,
                seconds=1.+(method=="direct1"),tokens=20,checks=3)
            if task!="alpaca":
                q["accuracy"]=1.*(task=="gsm8k")
            rows.append(q)
    sums,pairs=compare(rows,5)
    assert all(q["accuracy"]==.5 and q["prompts"]==2 for q in sums if q["task"]=="graded")
    assert all("accuracy" not in q for q in sums if q["task"] in ("all","alpaca"))
    assert next(q["value"] for q in pairs if q["metric"]=="speed" and q["task"]=="alpaca")==2.
