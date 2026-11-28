import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest

from pppgraph import data, lenders

CATEGORIES = ["business_type", "business_age", "sector", "lender_type"]
NUMBERS = [
    "log_amount",
    "log_jobs",
    "log_per_job",
    "payroll_share",
    "day",
    "rural",
    "lmi",
    "hubzone",
    "nonprofit",
    "franchise",
    "has_unit",
]


def not_forgiven_sql(cfg):
    f = cfg["forgive"]
    status = ", ".join(f"'{s}'" for s in f["final_status"])
    return (
        f"CASE WHEN status IN ({status}) THEN "
        f"coalesce(forgiven, 0) < {f['full_ratio']} * current_amount END"
    )


def feature_sql(cfg, draw):
    start = cfg["program"]["round1"][0]
    codes = ", ".join(f"{c}_codes.code AS {c}" for c in CATEGORIES)
    joins = " ".join(f"LEFT JOIN {c}_codes USING ({c})" for c in CATEGORIES)
    return f"""
    SELECT loan_number,
           ln(greatest(amount, 1)) AS log_amount,
           ln(1 + coalesce(jobs, 0)) AS log_jobs,
           ln(greatest(amount, 1) / greatest(coalesce(jobs, 0), 1)) AS log_per_job,
           coalesce(least(payroll_proceed / nullif(amount, 0), 1.5), -1) AS payroll_share,
           datediff('day', DATE '{start}', date_approved) AS day,
           coalesce(rural, false)::INT AS rural, coalesce(lmi, false)::INT AS lmi,
           coalesce(hubzone, false)::INT AS hubzone, nonprofit::INT AS nonprofit,
           franchise::INT AS franchise, (unit <> '')::INT AS has_unit,
           {codes}
    FROM typed {joins}
    WHERE draw = '{draw}'
    """


def top_overlap(a, b, share, rng):
    n = max(1, int(len(a) * share))
    ja = np.argsort(-(a + rng.random(len(a)) * 1e-9))[:n]
    jb = np.argsort(-(b + rng.random(len(b)) * 1e-6))[:n]
    both = len(np.intersect1d(ja, jb))
    return {"share": share, "loans": n, "overlap": both / n, "jaccard": both / (2 * n - both)}


def lift(score, target, share, rng):
    ok = ~np.isnan(target)
    s, t = score[ok], target[ok]
    n = max(1, int(len(s) * share))
    top = np.argsort(-(s + rng.random(len(s)) * 1e-6))[:n]
    base = t.mean()
    return {
        "share": share,
        "rate": float(t[top].mean()),
        "base": float(base),
        "lift": float(t[top].mean() / base) if base > 0 else None,
    }


def run(cfg):
    con = data.connect(cfg)
    clean, results = cfg["dirs"]["clean"], cfg["dirs"]["results"]
    a = cfg["anomaly"]
    seed = cfg["run"]["seed"]
    con.execute(f"CREATE VIEW loans AS SELECT * FROM {lenders.loans_view(cfg)}")
    lender_file = (clean / "lenders.parquet").as_posix()
    con.execute(f"""
        CREATE VIEW typed AS SELECT l.*, t.lender_type FROM loans l
        JOIN read_parquet('{lender_file}') t USING (lender_key, lender_state)
    """)
    for c in CATEGORIES:
        con.execute(f"""
            CREATE TABLE {c}_codes AS SELECT {c}, row_number() OVER (ORDER BY {c}) AS code
            FROM (SELECT DISTINCT {c} FROM typed WHERE {c} IS NOT NULL)
        """)
    cols = NUMBERS + CATEGORIES
    writer = None
    out = clean / "anomaly.parquet"
    for draw in ["PPP", "PPS"]:
        sql = feature_sql(cfg, draw)
        fit = con.execute(
            f"SELECT * FROM ({sql}) ORDER BY hash(loan_number, {seed}) LIMIT {a['sample_rows']}"
        ).df()
        x = fit[cols].fillna(0).to_numpy(np.float32)
        model = IsolationForest(
            n_estimators=a["trees"], random_state=seed, n_jobs=cfg["run"]["threads"]
        )
        model.fit(x)
        scored = 0
        for batch in con.sql(sql).to_arrow_reader(a["chunk_rows"]):
            df = batch.to_pandas()
            score = -model.score_samples(df[cols].fillna(0).to_numpy(np.float32))
            table = pa.table(
                {"loan_number": df["loan_number"].to_numpy(), "iforest": score.astype(np.float64)}
            )
            if writer is None:
                writer = pq.ParquetWriter(out, table.schema)
            writer.write_table(table)
            scored += len(df)
        print(f"  {draw}: fit on {len(fit):,} loans, scored {scored:,}", flush=True)
    writer.close()
    flag_file = (clean / "flags.parquet").as_posix()
    df = con.execute(f"""
        SELECT a.iforest, f.weighted, ({not_forgiven_sql(cfg)})::DOUBLE AS not_forgiven,
               (l.status = 'Charged Off')::DOUBLE AS charged_off
        FROM read_parquet('{out.as_posix()}') a
        JOIN read_parquet('{flag_file}') f USING (loan_number)
        JOIN loans l USING (loan_number)
        ORDER BY a.loan_number
    """).df()
    rng = np.random.default_rng(seed)
    iforest = df["iforest"].to_numpy()
    weighted = df["weighted"].to_numpy(np.float64)
    rho = spearmanr(iforest, weighted).statistic
    summary = {
        "loans": int(len(df)),
        "spearman": float(rho),
        "top_overlap": [top_overlap(iforest, weighted, s, rng) for s in a["top_shares"]],
        "lift": {},
    }
    for name, score in [("iforest", iforest), ("weighted_flags", weighted)]:
        summary["lift"][name] = {
            target: [lift(score, df[target].to_numpy(), s, rng) for s in a["top_shares"]]
            for target in ["not_forgiven", "charged_off"]
        }
    (results / "anomaly.json").write_text(json.dumps(summary, indent=2))
    top = summary["top_overlap"][0]
    print(f"  spearman {rho:.3f}, top {top['share']:.0%} overlap {top['overlap']:.3f}", flush=True)
    pd.DataFrame(
        [
            {"score": n, "target": t, **row}
            for n, d in summary["lift"].items()
            for t, rows in d.items()
            for row in rows
        ]
    ).to_csv(results / "anomaly_lift.csv", index=False)
