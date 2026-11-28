import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pppgraph import anomaly, data, lenders

CATEGORIES = ["business_type", "business_age", "sector", "naics3", "lender_type", "state"]
NUMBERS = [
    "log_amount",
    "log_jobs",
    "log_per_job",
    "rural",
    "lmi",
    "hubzone",
    "nonprofit",
    "franchise",
    "county_income",
    "county_poverty",
    "county_minority",
]
LEAK_CHECK = ["term", "undisbursed_share", "current_change"]


def base_sql(cfg):
    clean = cfg["dirs"]["clean"]
    return f"""
    SELECT l.loan_number, l.draw, l.date_approved,
           ({anomaly.not_forgiven_sql(cfg)})::INT AS target,
           coalesce(l.business_type, 'missing') AS business_type,
           coalesce(l.business_age, 'missing') AS business_age,
           coalesce(l.sector, 'missing') AS sector, coalesce(left(l.naics, 3), 'missing') AS naics3,
           t.lender_type, coalesce(l.state, 'missing') AS state,
           ln(greatest(l.amount, 1)) AS log_amount, ln(1 + coalesce(l.jobs, 0)) AS log_jobs,
           ln(greatest(l.amount, 1) / greatest(coalesce(l.jobs, 0), 1)) AS log_per_job,
           coalesce(l.rural, false)::INT AS rural, coalesce(l.lmi, false)::INT AS lmi,
           coalesce(l.hubzone, false)::INT AS hubzone, l.nonprofit::INT AS nonprofit,
           l.franchise::INT AS franchise, c.income AS county_income,
           c.poverty AS county_poverty, c.minority_share AS county_minority,
           c.quintile AS income_quintile, l.term AS term,
           coalesce(l.undisbursed, 0) / greatest(l.amount, 1) AS undisbursed_share,
           l.current_amount / greatest(l.amount, 1) - 1 AS current_change
    FROM {lenders.loans_view(cfg)} l
    JOIN read_parquet('{(clean / "lenders.parquet").as_posix()}') t
        USING (lender_key, lender_state)
    LEFT JOIN county_info c ON c.fips = l.county_fips
    WHERE ({anomaly.not_forgiven_sql(cfg)}) IS NOT NULL
    """


def encode(df, levels):
    out = df[NUMBERS].astype(np.float64).copy()
    for c in CATEGORIES:
        out[c] = pd.Categorical(df[c], categories=levels[c]).codes.astype(np.float64)
        out.loc[out[c] < 0, c] = np.nan
    return out[NUMBERS + CATEGORIES]


def metrics(y, p):
    order = np.argsort(-p)
    top = order[: max(1, len(p) // 10)]
    return {
        "loans": int(len(y)),
        "base_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "top_decile_lift": float(y[top].mean() / y.mean()),
    }


def calibration(y, p, bins):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return pd.DataFrame(
        {
            "bin": np.arange(bins),
            "loans": np.bincount(which, minlength=bins),
            "predicted": np.bincount(which, weights=p, minlength=bins)
            / np.maximum(np.bincount(which, minlength=bins), 1),
            "observed": np.bincount(which, weights=y, minlength=bins)
            / np.maximum(np.bincount(which, minlength=bins), 1),
        }
    )


def single_auc(train, valid, column, kind):
    if kind == "category":
        means = train.groupby(column)["target"].mean()
        score = valid[column].map(means).fillna(train["target"].mean())
    else:
        score = valid[column].fillna(valid[column].median())
    auc = roc_auc_score(valid["target"], score)
    return max(auc, 1 - auc)


def run(cfg):
    con = data.connect(cfg)
    clean, results = cfg["dirs"]["clean"], cfg["dirs"]["results"]
    f, seed = cfg["forgive"], cfg["run"]["seed"]
    q = pd.read_parquet(clean / "counties.parquet").dropna(subset=["income"])
    q["quintile"] = pd.qcut(q["income"], f["quantiles"], labels=False) + 1
    con.register("county_info", q)
    valid_start = f["valid_start"]
    con.execute(f"""
        CREATE TABLE splits AS SELECT *, CASE
            WHEN draw = 'PPP' AND date_approved < DATE '{valid_start}' THEN 'train'
            WHEN draw = 'PPP' AND date_approved < DATE '2021-01-01' THEN 'valid'
            WHEN date_approved >= DATE '2021-01-01' THEN 'test' ELSE 'unused' END AS split
        FROM ({base_sql(cfg)})
    """)
    counts = dict(
        con.execute("SELECT split, count(*) FROM splits GROUP BY split ORDER BY split").fetchall()
    )
    print(
        f"  train {counts.get('train', 0):,}, valid {counts.get('valid', 0):,}, "
        f"test {counts.get('test', 0):,}",
        flush=True,
    )
    train = con.execute(
        f"SELECT * FROM splits WHERE split = 'train' "
        f"ORDER BY hash(loan_number, {seed}) LIMIT {f['train_rows']}"
    ).df()
    valid = con.execute("SELECT * FROM splits WHERE split = 'valid' ORDER BY loan_number").df()
    levels = {c: sorted(train[c].dropna().unique().tolist()) for c in CATEGORIES}
    leak = [
        {
            "feature": c,
            "kind": "category",
            "used": True,
            "valid_auc": single_auc(train, valid, c, "category"),
        }
        for c in CATEGORIES
    ]
    leak += [
        {
            "feature": c,
            "kind": "number",
            "used": True,
            "valid_auc": single_auc(train, valid, c, "number"),
        }
        for c in NUMBERS
    ]
    leak += [
        {
            "feature": c,
            "kind": "number",
            "used": False,
            "valid_auc": single_auc(train, valid, c, "number"),
        }
        for c in LEAK_CHECK
    ]
    pd.DataFrame(leak).to_csv(results / "forgive_leakage.csv", index=False)
    suspicious = [r["feature"] for r in leak if r["used"] and r["valid_auc"] > 0.9]
    if suspicious:
        raise SystemExit(f"features look leaky on the validation slice: {suspicious}")

    xt, xv = encode(train, levels), encode(valid, levels)
    yt, yv = train["target"].to_numpy(), valid["target"].to_numpy()
    params = {
        "objective": "binary",
        "learning_rate": f["learning_rate"],
        "num_leaves": f["num_leaves"],
        "min_data_in_leaf": f["min_data_in_leaf"],
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "seed": seed,
        "num_threads": cfg["run"]["threads"],
        "verbose": -1,
        "deterministic": True,
        "force_row_wise": True,
    }
    dtrain = lgb.Dataset(xt, yt, categorical_feature=CATEGORIES, free_raw_data=True)
    dvalid = lgb.Dataset(xv, yv, reference=dtrain, categorical_feature=CATEGORIES)
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=f["rounds"],
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(f["early_stopping"], verbose=False)],
    )
    print(f"  lightgbm stopped at {booster.best_iteration} rounds", flush=True)

    small = train.sample(n=min(f["logit_rows"], len(train)), random_state=seed)
    xs = encode(small, levels)
    xs[CATEGORIES] = xs[CATEGORIES].fillna(-1)
    pre = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMBERS),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CATEGORIES),
        ]
    )
    logit = make_pipeline(pre, LogisticRegression(max_iter=2000, C=1.0))
    logit.fit(xs, small["target"].to_numpy())
    del train, xt, dtrain

    def logit_predict(x):
        x = x.copy()
        x[CATEGORIES] = x[CATEGORIES].fillna(-1)
        return logit.predict_proba(x)[:, 1]

    report = {
        "split_loans": {k: int(v) for k, v in counts.items()},
        "lightgbm_rounds": int(booster.best_iteration),
        "valid": {
            "lightgbm": metrics(yv, booster.predict(xv, num_iteration=booster.best_iteration)),
            "logistic": metrics(yv, logit_predict(xv)),
        },
    }
    parts = {"y": [], "lgb": [], "log": [], "draw": [], "quintile": []}
    contrib = None
    sql = "SELECT * FROM splits WHERE split = 'test' ORDER BY loan_number"
    for batch in con.sql(sql).to_arrow_reader(500_000):
        df = batch.to_pandas()
        x = encode(df, levels)
        parts["y"].append(df["target"].to_numpy())
        parts["lgb"].append(booster.predict(x, num_iteration=booster.best_iteration))
        parts["log"].append(logit_predict(x))
        parts["draw"].append(df["draw"].to_numpy())
        parts["quintile"].append(df["income_quintile"].fillna(0).to_numpy())
        if contrib is None:
            rows = x.sample(n=min(f["contrib_rows"], len(x)), random_state=seed)
            contrib = booster.predict(rows, num_iteration=booster.best_iteration, pred_contrib=True)
    y = np.concatenate(parts["y"])
    p = np.concatenate(parts["lgb"])
    p_log = np.concatenate(parts["log"])
    draw = np.concatenate(parts["draw"])
    quint = np.concatenate(parts["quintile"])
    report["test"] = {"lightgbm": metrics(y, p), "logistic": metrics(y, p_log)}
    for d in ["PPP", "PPS"]:
        m = draw == d
        report["test"][f"lightgbm_{d}"] = metrics(y[m], p[m])
    calibration(y, p, f["bins"]).to_csv(results / "forgive_calibration.csv", index=False)
    fair = []
    for k in range(1, f["quantiles"] + 1):
        m = quint == k
        cal = calibration(y[m], p[m], f["bins"])
        ece = float((cal["loans"] * (cal["predicted"] - cal["observed"]).abs()).sum() / m.sum())
        fair.append(
            {
                "income_quintile": k,
                **metrics(y[m], p[m]),
                "mean_predicted": float(p[m].mean()),
                "calibration_error": ece,
            }
        )
    pd.DataFrame(fair).to_csv(results / "forgive_fairness.csv", index=False)
    names = NUMBERS + CATEGORIES
    pd.DataFrame(
        {"feature": names, "mean_abs_contribution": np.abs(contrib[:, :-1]).mean(axis=0)}
    ).sort_values("mean_abs_contribution", ascending=False).to_csv(
        results / "forgive_contrib.csv", index=False
    )
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(y), size=min(200_000, len(y)), replace=False)
    pd.DataFrame({"y": y[pick], "lightgbm": p[pick], "logistic": p_log[pick]}).to_parquet(
        clean / "forgive_scores.parquet", index=False
    )
    (results / "forgive.json").write_text(json.dumps(report, indent=2))
    t = report["test"]["lightgbm"]
    print(
        f"  test roc auc {t['roc_auc']:.3f}, pr auc {t['pr_auc']:.3f}, "
        f"top decile lift {t['top_decile_lift']:.2f}",
        flush=True,
    )
