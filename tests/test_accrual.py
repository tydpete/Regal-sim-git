from datetime import datetime
from regal.model.accrual import build_rand_dates_from_milestones

def test_accrual_length():
    N = 10
    milestones = [(datetime(2023,1,1), 1), (datetime(2023,2,1), 10)]
    rd = build_rand_dates_from_milestones(N, milestones)
    assert len(rd) == N
