import networkx as nx
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from pppgraph import fintech, graph


def partition(labels):
    groups = {}
    for node, label in enumerate(labels):
        groups.setdefault(label, set()).add(node)
    return {frozenset(g) for g in groups.values()}


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_union_find_matches_networkx(seed):
    rng = np.random.default_rng(seed)
    n = 300
    u = rng.integers(0, n, 220)
    v = rng.integers(0, n, 220)
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(zip(u.tolist(), v.tolist(), strict=True))
    expected = {frozenset(c) for c in nx.connected_components(g)}
    assert partition(graph.components(n, u, v)) == expected


def test_union_find_long_chain():
    n = 1000
    u = np.arange(n - 1)[::-1]
    labels = graph.components(n, u, u + 1)
    assert len(set(labels.tolist())) == 1


def test_bucket_labels():
    got = graph.bucket(pd.Series([1, 2, 3, 5, 6, 10, 11, 50, 51, 100, 101, 5000]))
    assert got.astype(str).tolist() == [
        "1",
        "2",
        "3-5",
        "3-5",
        "6-10",
        "6-10",
        "11-50",
        "11-50",
        "51-100",
        "51-100",
        "101+",
        "101+",
    ]


def test_absorbed_fixed_effects_match_dummies():
    rng = np.random.default_rng(7)
    n = 3000
    a = rng.integers(0, 25, n)
    b = rng.integers(0, 12, n)
    cluster = rng.integers(0, 40, n)
    x = rng.normal(size=n) + 0.3 * a / 25
    y = 0.5 * x + rng.normal(size=25)[a] + rng.normal(size=12)[b] + rng.normal(size=n)
    groups = [(a, np.bincount(a).astype(float)), (b, np.bincount(b).astype(float))]
    xd = fintech.demean(x, groups, 1e-12, 5000)[:, None]
    yd = fintech.demean(y, groups, 1e-12, 5000)
    absorbed = 25 + 12 - 1
    beta, se, clusters = fintech.ols(yd, xd, cluster, absorbed)
    dummies = pd.get_dummies(pd.DataFrame({"a": a, "b": b}).astype(str), drop_first=True)
    design = sm.add_constant(pd.concat([pd.Series(x, name="x"), dummies.astype(float)], axis=1))
    res = sm.OLS(y, design).fit(cov_type="cluster", cov_kwds={"groups": cluster})
    assert beta[0] == pytest.approx(res.params["x"], rel=1e-8)
    assert se[0] == pytest.approx(res.bse["x"], rel=1e-6)
    assert clusters == 40
