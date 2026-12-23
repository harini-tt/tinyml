import pytest
from .math_outcomes import outcome, summary


def test_final_contract_even_for_truncated_answers():
    item = {"dataset":"gsm8k","answer":"#### 42","prompt_id":"unit"}
    assert outcome(item,"42",False)=="stop_unparsed"
    assert outcome(item,"#### 42 dollars",True)=="cap_unparsed"
    assert outcome(item,"#### 42\n#### 50",True)=="cap_numeric_error"
    assert outcome(item,"#### $42.",True)=="cap_pass"


def test_failure_slices_keep_the_original_denominator():
    bits = [("cap_pass","stop_unparsed"),("stop_numeric_error","cap_pass"),
            ("stop_numeric_error","stop_pass"),("cap_unparsed","cap_numeric_error")]
    rows=[dict(model="m",seed=i+1,prompt_id="p",method=method,outcome=value)
          for i,pair in enumerate(bits) for method,value in zip(("s1","direct1"),pair,strict=True)]
    out = {r["subset"]:r for r in summary(rows) if r["seed"]=="all"}
    assert out["all"]["n"]==4 and out["all"]["s1_pass"]==1
    assert out["all"]["ref_pass"]==2 and out["all"]["net"]==-1
    assert out["cap_s1"]["net"]==1 and out["cap_ref"]["net"]==-1
    assert out["stop_both"]["denominator"]==4
    with pytest.raises(AssertionError):
        list(summary(rows+rows))
