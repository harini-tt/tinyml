"""Distinguish scheduled direct decode work from returned tokens."""
import pytest

from .validate import check_returned_blocks


def trial():
    row = dict(n=4, cap=10, token_ids=[8, 2, 3, 9], ended=True, checks=2)
    seq = [
        dict(start=1, committed=[2, 3]),
        dict(start=3, committed=[9, 1]),
        dict(start=5, committed=[4, 5]),
    ]
    return row, seq, dict(disable_overlap_schedule=False)


def test_partial_and_implicit_terminal_block():
    row, seq, opts = trial()
    check_returned_blocks(row, seq, opts)
    check_returned_blocks(row, seq[:2], opts)
    row.update(ended=False, cap=4)
    check_returned_blocks(row, seq, opts)
    row.update(n=1, cap=1, token_ids=[8], checks=0)
    check_returned_blocks(row, [], opts)


@pytest.mark.parametrize('fault', ['disabled', 'duplicated', 'early', 'missing', 'wrong', 'gap', 'checks', 'unterminated', 'empty'])
def test_corrupt_returned_blocks(fault):
    row, seq, opts = trial()
    if fault == 'disabled':
        opts['disable_overlap_schedule'] = True
    if fault == 'duplicated':
        seq.append(dict(start=7, committed=[1]))
    if fault == 'early':
        seq[-1]['start'] = 3
    if fault == 'missing':
        seq = seq[:1]
    if fault == 'wrong':
        seq[1]['committed'] = [7, 8]
    if fault == 'gap':
        seq[1]['start'] = 4
    if fault == 'checks':
        row['checks'] = 3
    if fault == 'unterminated':
        row['ended'] = False
    if fault == 'empty':
        seq[-1]['committed'] = []
    with pytest.raises(AssertionError):
        check_returned_blocks(row, seq, opts)


@pytest.mark.parametrize("hier", [True, False])
def test_prefix_guard_end_to_end(tmp_path, hier):
    """Require both the causal audit and the final per-run statistics."""
    import json
    from .panels import digest
    from .validate import validate
    def save(name, x):
        (tmp_path/name).write_text(json.dumps(x)+"\n")
    args=dict(seed=43,model="qwen3_8b",arm="hier_d1" if hier else "direct_d1",
              temp=1,teacher=False,screen=False,native=False,adaptive=hier,
              panel="smoke",prefix_bound=1.0001)
    env={"STEVE_PREFIX_BOUND":"1.0001"}
    if hier:
        env.update(STEVE_ADAPTIVE="1",TINYML_HIER_BUFFER="64")
    save("configuration.json",dict(env=env,args=args,gpu="NVIDIA L40S, GPU-test, 46068, test-driver",git="test",expected=1,
                                   eos=[151643,151645],argv=[]))
    save("resolved.json",dict(disable_overlap_schedule=False,random_seed=43))
    save("records.jsonl",dict(prompt_id="smoke/math",rid="test",arm=args["arm"],
         n=3,token_ids=[5,2,151645],seed=43,temperature=1,cached=0,ended=True,
         cap_hit=False,cap=4,seconds=1.,checks=1))
    meta=dict(gpu="NVIDIA L40S, GPU-test, 46068, test-driver",records_sha256=digest(tmp_path/"records.jsonl"),
              memory=dict(peak_mib=dict(decode=20000),sample_count=2),tokens=3,n=1)
    save("complete.json",meta)
    step=dict(rid="test",start=1,exact=False,log_ratio=[.2,0.],score=.2)
    if hier:
        step.update(accepted=2,drafted=2,emitted=[2,151645],candidate=[2,151645],active_cap=64)
    else:
        step.update(committed=[2,151645])
    save("diagnostics.jsonl",step)
    result=validate(tmp_path)
    assert result["tokens"]==3 and result["records"]==1 and result["sha"]==meta["records_sha256"]
    step["log_ratio"]=[.2,.02]
    step["score"]=.22
    save("diagnostics.jsonl",step)
    with pytest.raises(AssertionError):
        validate(tmp_path)
