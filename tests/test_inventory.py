import numpy as np

from stocksense.inventory import policies as P
from stocksense.inventory.simulator import simulate


def _run(demand, S, L=2, R=7, **kw):
    price = np.ones_like(demand)
    return simulate(demand, S, price, L, R, 0.25, 0.3, warmup=0, **kw)


def test_units_are_conserved():
    rng = np.random.default_rng(1)
    demand = rng.poisson(5, size=(4, 70)).astype(float)
    S = np.full((4, 10), 60.0)
    r = _run(demand, S)
    assert np.isclose(r.sold + r.lost, r.demand)
    assert 0 <= r.fill_rate <= 1


def test_oracle_never_stocks_out():
    rng = np.random.default_rng(2)
    demand = rng.poisson(4, size=(5, 84)).astype(float)
    reviews = list(range(0, 84, 7))
    Y = np.concatenate([demand, np.zeros((5, 20))], axis=1)
    S = P.oracle_levels(Y, reviews, W=2 + 7)
    r = _run(demand, S, init=Y[:, :9].sum(axis=1) * 0 + S[:, 0])
    assert r.lost == 0


def test_zero_stock_loses_everything():
    demand = np.ones((1, 14))
    r = _run(demand, np.zeros((1, 2)), init=np.zeros(1))
    assert r.sold == 0 and r.fill_rate == 0


def test_higher_service_target_means_more_stock():
    rng = np.random.default_rng(3)
    Y = rng.poisson(6, size=(20, 200)).astype(float)
    reviews = list(range(100, 190, 7))
    lo = P.naive_levels(Y, reviews, 10, 0.8)
    hi = P.naive_levels(Y, reviews, 10, 0.99)
    assert (hi >= lo).all() and (hi > lo).any()


def test_lead_time_delays_arrival():
    demand = np.zeros((1, 10))
    _, rec = simulate(demand, np.array([[10.0, 10.0]]), np.ones((1, 10)), 3, 7, 0.25, 0.3,
                      init=np.zeros(1), traces=True)
    assert rec["stock"][0, 2] == 0 and rec["stock"][0, 3] == 10
