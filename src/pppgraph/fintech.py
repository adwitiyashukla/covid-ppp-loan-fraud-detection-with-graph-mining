import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from pppgraph import data, lenders

OTHERS = ["fintech", "fintech partner bank", "credit union", "community lender", "other non-bank"]
SPECS = {
    "no controls": [],
    "some controls": ["business_type", "sector", "week"],
    "all controls": ["business_type", "sector", "week", "county"],
}
CODED = [
    "lender_type",
    "lender_key",
    "cluster",
    "business_type",
    "sector",
    "week",
    "county",
    "state",
    "month",
]
CHUNK = 1_000_000


def load(con, cfg):
    clean = cfg["dirs"]["clean"]
    outcome = cfg["fintech"]["outcome"]
    con.execute(f"""
        CREATE TABLE base AS
        SELECT l.loan_number, f.any_flag::TINYINT AS any_flag,
               {", ".join(f"f.{c}::TINYINT AS {c}" for c in outcome)},
               t.lender_type, l.lender_key, l.lender_key || '|' || l.lender_state AS cluster,
               ln(greatest(l.amount, 1))::FLOAT AS log_amount,
               (l.draw = 'PPS')::TINYINT AS second_draw,
               coalesce(l.business_type, 'missing') AS business_type,
               coalesce(l.sector, 'missing') AS sector, l.week::VARCHAR AS week,
               coalesce(l.county_fips, 'missing') AS county, coalesce(l.state, 'missing') AS state,
               strftime(l.date_approved, '%Y-%m') AS month
        FROM {lenders.loans_view(cfg)} l
        JOIN read_parquet('{(clean / "flags.parquet").as_posix()}') f USING (loan_number)
        JOIN read_parquet('{(clean / "lenders.parquet").as_posix()}') t
            USING (lender_key, lender_state)
    """)
    labels = {}
    for c in CODED:
        con.execute(
            f"CREATE TABLE {c}_codes AS SELECT {c}, (row_number() OVER (ORDER BY {c}) - 1)"
            f"::INTEGER AS code FROM (SELECT DISTINCT {c} FROM base)"
        )
        labels[c] = con.execute(f"SELECT {c} FROM {c}_codes ORDER BY code").df()[c].tolist()
    picks = ", ".join(f"{c}_codes.code AS {c}" for c in CODED)
    joins = " ".join(f"JOIN {c}_codes USING ({c})" for c in CODED)
    keep = ["any_flag", *outcome, "log_amount", "second_draw"]
    arrays = con.execute(
        f"SELECT {', '.join(keep)}, {picks} FROM base {joins} ORDER BY loan_number"
    ).fetchnumpy()
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    con.execute("DROP TABLE base")
    return arrays, labels


def demean(x, groups, tol, max_iter):
    x = np.array(x, dtype=np.float64)
    for _ in range(max_iter):
        step = 0.0
        for g, count in groups:
            means = np.bincount(g, weights=x, minlength=len(count)) / count
            x -= means[g]
            step = max(step, float(np.abs(means).max()))
        if step < tol:
            break
    return x


def recode(values):
    return np.unique(values, return_inverse=True)[1].astype(np.int32)


def design(arrays, labels, cfg, spec, mask):
    f = cfg["fintech"]
    groups = []
    for name in SPECS[spec] or ["intercept"]:
        g = (
            np.zeros(int(mask.sum()), np.int32)
            if name == "intercept"
            else recode(arrays[name][mask])
        )
        groups.append((g, np.bincount(g).astype(np.float64)))
    kind = arrays["lender_type"][mask]
    names = OTHERS + (["log_amount", "second_draw"] if SPECS[spec] else [])
    x = np.empty((int(mask.sum()), len(names)), dtype=np.float32)
    for j, name in enumerate(names):
        if name in OTHERS:
            column = (kind == labels["lender_type"].index(name)).astype(np.float64)
        else:
            column = arrays[name][mask].astype(np.float64)
        x[:, j] = demean(column, groups, f["tol"], f["max_iter"])
    absorbed = sum(len(c) for _, c in groups) - (len(groups) - 1)
    return {
        "spec": spec,
        "mask": mask,
        "groups": groups,
        "x": x,
        "names": names,
        "cluster": recode(arrays["cluster"][mask]),
        "absorbed": absorbed,
    }


def ols(y, x, cluster, absorbed):
    n, k = x.shape
    xtx, xty = np.zeros((k, k)), np.zeros(k)
    for s in range(0, n, CHUNK):
        xc = x[s : s + CHUNK].astype(np.float64)
        xtx += xc.T @ xc
        xty += xc.T @ y[s : s + CHUNK]
    beta = np.linalg.solve(xtx, xty)
    g = int(cluster.max()) + 1
    scores = np.zeros((g, k))
    for s in range(0, n, CHUNK):
        xc = x[s : s + CHUNK].astype(np.float64)
        e = y[s : s + CHUNK] - xc @ beta
        for j in range(k):
            scores[:, j] += np.bincount(cluster[s : s + CHUNK], weights=xc[:, j] * e, minlength=g)
    bread = np.linalg.inv(xtx)
    scale = g / (g - 1) * (n - 1) / max(n - k - absorbed, 1)
    cov = bread @ (scores.T @ scores) @ bread * scale
    return beta, np.sqrt(np.diag(cov)), g


def fit(arrays, cfg, d, outcome="any_flag"):
    f = cfg["fintech"]
    y = demean(arrays[outcome][d["mask"]].astype(np.float64), d["groups"], f["tol"], f["max_iter"])
    beta, se, clusters = ols(y, d["x"], d["cluster"], d["absorbed"])
    rows = []
    for name, b, s in zip(d["names"], beta, se, strict=True):
        z = b / s
        rows.append(
            {
                "spec": d["spec"],
                "outcome": outcome,
                "term": name,
                "coef": float(b),
                "se": float(s),
                "z": float(z),
                "p": float(2 * norm.sf(abs(z))),
                "loans": int(d["mask"].sum()),
                "clusters": clusters,
            }
        )
    return rows


def logit(arrays, labels, cfg):
    f = cfg["fintech"]
    rng = np.random.default_rng(cfg["run"]["seed"])
    n = len(arrays["any_flag"])
    idx = np.sort(rng.choice(n, size=min(f["logit_rows"], n), replace=False))
    kind = arrays["lender_type"][idx]
    parts = [
        pd.DataFrame({k: (kind == labels["lender_type"].index(k)).astype(float) for k in OTHERS}),
        pd.DataFrame(
            {
                "log_amount": arrays["log_amount"][idx].astype(float),
                "second_draw": arrays["second_draw"][idx].astype(float),
            }
        ),
    ]
    y = arrays["any_flag"][idx].astype(float)
    for name in ["business_type", "sector", "month", "state"]:
        col = pd.Series(np.asarray(labels[name], dtype=object)[arrays[name][idx]])
        stats = pd.DataFrame({"col": col, "y": y}).groupby("col")["y"].agg(["size", "mean"])
        keep = stats[(stats["size"] >= 200) & (stats["mean"] > 0) & (stats["mean"] < 1)].index
        col = col.where(col.isin(keep), "other")
        parts.append(pd.get_dummies(col, prefix=name, drop_first=True, dtype=float))
    x = pd.concat(parts, axis=1)
    x = x.loc[:, x.std() > 0]
    x.insert(0, "const", 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.Logit(y, x).fit(
            disp=False,
            maxiter=100,
            cov_type="cluster",
            cov_kwds={"groups": recode(arrays["cluster"][idx])},
        )
    if not res.mle_retvals["converged"]:
        raise SystemExit("the logit did not converge")
    b, cov = res.params.to_numpy(), res.cov_params().to_numpy()
    rows = []
    for k in OTHERS:
        x0 = x.to_numpy().copy()
        x0[:, [x.columns.get_loc(o) for o in OTHERS]] = 0.0
        x1 = x0.copy()
        x1[:, x.columns.get_loc(k)] = 1.0
        p0, p1 = expit(x0 @ b), expit(x1 @ b)
        grad = ((p1 * (1 - p1))[:, None] * x1 - (p0 * (1 - p0))[:, None] * x0).mean(axis=0)
        rows.append(
            {
                "spec": "logit with state effects",
                "term": k,
                "coef": float(res.params[k]),
                "se": float(res.bse[k]),
                "odds_ratio": float(np.exp(res.params[k])),
                "marginal_effect": float((p1 - p0).mean()),
                "marginal_effect_se": float(np.sqrt(grad @ cov @ grad)),
                "loans": int(len(idx)),
            }
        )
    return rows


def lender_tests(arrays, labels, cfg):
    f = cfg["fintech"]
    key, flag, kind = arrays["lender_key"], arrays["any_flag"], arrays["lender_type"]
    loans = np.bincount(key)
    flagged = np.bincount(key, weights=flag)
    first_kind = np.zeros(len(loans), np.int64)
    first_kind[key] = kind
    keep = loans >= f["lender_min_loans"]
    total, total_flagged = len(flag), flag.sum()
    rest = total - loans[keep]
    rate = flagged[keep] / loans[keep]
    rest_rate = (total_flagged - flagged[keep]) / rest
    pooled = total_flagged / total
    z = (rate - rest_rate) / np.sqrt(pooled * (1 - pooled) * (1 / loans[keep] + 1 / rest))
    p = 2 * norm.sf(np.abs(z))
    reject, q, _, _ = multipletests(p, alpha=f["fdr"], method="fdr_bh")
    out = pd.DataFrame(
        {
            "lender_key": np.asarray(labels["lender_key"], dtype=object)[keep],
            "lender_type": np.asarray(labels["lender_type"], dtype=object)[first_kind[keep]],
            "loans": loans[keep],
            "rate": rate,
            "rest_rate": rest_rate,
            "z": z,
            "p": p,
            "q": q,
            "above": reject & (z > 0),
            "below": reject & (z < 0),
        }
    )
    return out.sort_values("loans", ascending=False)


def run(cfg):
    con = data.connect(cfg)
    results = cfg["dirs"]["results"]
    f = cfg["fintech"]
    arrays, labels = load(con, cfg)
    con.close()
    n = len(arrays["any_flag"])
    print(f"  {n:,} loans loaded", flush=True)
    full = np.ones(n, dtype=bool)
    rows, by_flag = [], []
    for spec in SPECS:
        d = design(arrays, labels, cfg, spec, full)
        rows += fit(arrays, cfg, d)
        coef = next(r for r in rows[::-1] if r["term"] == "fintech")["coef"]
        print(f"  {spec}: fintech {coef:.4f}", flush=True)
    for outcome in f["outcome"]:
        by_flag += [
            r
            for r in fit(arrays, cfg, d, outcome)
            if r["term"] in ("fintech", "fintech partner bank")
        ]
    models = pd.DataFrame(rows)
    models.to_csv(results / "fintech_models.csv", index=False)
    pd.DataFrame(by_flag).to_csv(results / "fintech_by_flag.csv", index=False)
    base = models[(models["spec"] == "all controls") & (models["term"] == "fintech")].iloc[0]

    lender_table = pd.read_parquet(cfg["dirs"]["clean"] / "lenders.parquet")
    display = (
        lender_table.sort_values("loans", ascending=False)
        .drop_duplicates("lender_key")
        .set_index("lender_key")["lender"]
    )
    kind = labels["lender_type"].index("fintech")
    fintech_keys = arrays["lender_key"][arrays["lender_type"] == kind]
    counts = np.bincount(fintech_keys)
    top = list(np.argsort(-counts)[: f["top_fintech"]])
    drops = []
    for name in [*top, "all"]:
        dropped = np.isin(arrays["lender_key"], top if name == "all" else [name])
        d = design(arrays, labels, cfg, "all controls", ~dropped)
        row = next(r for r in fit(arrays, cfg, d) if r["term"] == "fintech")
        label = (
            "all five together"
            if name == "all"
            else display.get(labels["lender_key"][name], labels["lender_key"][name])
        )
        drops.append(
            {
                "dropped": label,
                "loans_dropped": int(dropped.sum()),
                "coef": row["coef"],
                "se": row["se"],
                "share_of_gap_left": row["coef"] / base["coef"],
            }
        )
        print(f"  without {label}: fintech {row['coef']:.4f}", flush=True)
    pd.DataFrame(drops).to_csv(results / "fintech_drop_one.csv", index=False)

    pd.DataFrame(logit(arrays, labels, cfg)).to_csv(results / "fintech_logit.csv", index=False)
    tests = lender_tests(arrays, labels, cfg)
    tests.to_csv(results / "fintech_lenders.csv", index=False)
    kinds = np.asarray(labels["lender_type"], dtype=object)
    rate = {
        k: float(arrays["any_flag"][arrays["lender_type"] == i].mean()) for i, k in enumerate(kinds)
    }
    summary = {
        "loans": n,
        "flag_rate": rate,
        "fintech_all_controls": {"coef": float(base["coef"]), "se": float(base["se"])},
        "lenders_tested": int(len(tests)),
        "lenders_tested_by_type": tests.groupby("lender_type").size().astype(int).to_dict(),
        "lenders_above_after_fdr": tests[tests["above"]]
        .groupby("lender_type")
        .size()
        .astype(int)
        .to_dict(),
    }
    (results / "fintech.json").write_text(json.dumps(summary, indent=2))
