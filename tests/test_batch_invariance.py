from tools.engaging.batch_invariance import promote


def test_promotion_requires_sequence_recovery_and_handles_ceiling():
    def decision(before, after):
        def results(matches):
            return {"own-bf16": {"total":32, "identical_sequences":matches}}
        return promote({"ordinary-hier-exact":results(before),"invariant-hier-exact":results(after)})

    assert decision(21, 24)
    assert decision(31, 32)
    assert not decision(21, 23)
    assert not decision(32, 32)
