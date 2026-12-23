import pytest
from .task_costs import decompose


@pytest.mark.parametrize("t0,n0,t1,n1,count,rate", [
    (4,8,6,12,2,0), (4,8,3,8,0,-1), (4,8,12,12,3,5),
    (2,2,2,4,1.5,-1.5)
])
def test_decompose(t0,n0,t1,n1,count,rate):
    assert decompose(t0,n0,t1,n1)==pytest.approx((count,rate))
    assert decompose(t1,n1,t0,n0)==pytest.approx((-count,-rate))
