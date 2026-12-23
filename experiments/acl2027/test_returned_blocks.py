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
