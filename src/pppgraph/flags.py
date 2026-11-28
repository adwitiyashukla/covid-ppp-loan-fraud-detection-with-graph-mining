import json

import numpy as np
import pandas as pd

from pppgraph import data, lenders

NAMES = [
    "pay_per_job",
    "one_person_max",
    "shared_address",
    "duplicate_borrower",
    "too_new",
    "county_excess",
    "cap_hugging",
]


def quoted(items):
    return ", ".join("'" + item.replace("'", "''") + "'" for item in items)


def per_job_cap(cfg):
    p = cfg["program"]
    return p["annual_pay_cap"] / 12 * p["multiple"], p["annual_pay_cap"] / 12 * p[
        "multiple_naics72_second"
    ]


def cell_threshold(con, cfg):
    f = cfg["flags"]
    con.execute(f"""
        CREATE OR REPLACE TABLE cells AS
        SELECT c.county_fips, c.sector, c.loans, s.establishments + s.nonemployers AS firms,
               c.loans / (s.establishments + s.nonemployers) AS ratio
        FROM (SELECT county_fips, sector, count(*) AS loans FROM loans
              WHERE draw = 'PPP' AND county_fips IS NOT NULL AND sector IS NOT NULL
              GROUP BY county_fips, sector) c
        JOIN sectors s ON s.fips = c.county_fips AND s.sector = c.sector
        WHERE c.sector NOT IN ({quoted(f["county_skip_sectors"]) or "''"})
          AND c.loans >= {f["county_excess_min_loans"]}
          AND s.establishments + s.nonemployers > 0
    """)
    q = f["county_excess_quantile"]
    return con.execute(f"SELECT quantile_cont(ratio, {q}) FROM cells").fetchone()[0]


def flag_sql(cfg, threshold):
    f, p = cfg["flags"], cfg["program"]
    cap, cap72 = per_job_cap(cfg)
    tol = f["cap_tolerance"]
    job_cap = (
        f"CASE WHEN draw = 'PPS' AND naics LIKE '72%' THEN {cap72}::DOUBLE ELSE {cap}::DOUBLE END"
    )
    net = "(amount - coalesce(refinance_proceed, 0))"
    weights = " + ".join(f"{w} * {n}::INT" for n, w in f["weights"].items())
    return (
        f"""
    SELECT loan_number,
        coalesce(jobs >= 1 AND {net} / jobs > ({job_cap}) * {1 + f["pay_cap_slack"]}, false)
            AS pay_per_job,
        coalesce(business_type IN ({quoted(f["one_person_types"])})
            AND abs(amount - {f["one_person_max"]}) <= {f["one_person_tolerance"]}, false)
            AS one_person_max,
        coalesce(unit = '' AND a.borrowers >= {f["shared_address_min"]}, false) AS shared_address,
        coalesce(draw = 'PPP' AND d.first_draws > 1, false) AS duplicate_borrower,
        coalesce(business_age IN ({quoted(f["too_new_ages"])})
            AND amount >= {f["too_new_min_amount"]}, false) AS too_new,
        coalesce(draw = 'PPP' AND c.ratio > {threshold}, false) AS county_excess,
        coalesce((jobs >= 2 AND abs({net} - jobs * ({job_cap})) <= {tol})
            OR (draw = 'PPP' AND amount = {p["max_first"]})
            OR (draw = 'PPS' AND amount = {p["max_second"]}), false) AS cap_hugging,
        coalesce(jobs, 0) = 0 AS jobs_missing
    FROM loans l
    LEFT JOIN (SELECT addr_key, count(DISTINCT name_key) AS borrowers FROM loans
               WHERE unit = '' AND addr_key IS NOT NULL GROUP BY addr_key) a USING (addr_key)
    LEFT JOIN (SELECT name_key, count(*) AS first_draws FROM loans
               WHERE draw = 'PPP' AND name_key IS NOT NULL GROUP BY name_key) d USING (name_key)
    LEFT JOIN cells c ON c.county_fips = l.county_fips AND c.sector = l.sector
    """,
        weights,
    )


def pandas_check(con, cfg, threshold):
    f, p = cfg["flags"], cfg["program"]
    cap, cap72 = per_job_cap(cfg)
    df = con.execute("""
        SELECT l.*, f.* EXCLUDE (loan_number) FROM loans l JOIN flags f USING (loan_number)
        WHERE l.zip5 LIKE '05%' OR l.county_fips LIKE '50%'
    """).df()
    z = df[df["zip5"].fillna("").str.startswith("05")].copy()
    net = z["amount"] - z["refinance_proceed"].fillna(0)
    job_cap = np.where(
        (z["draw"] == "PPS") & z["naics"].fillna("").str.startswith("72"), cap72, cap
    )
    jobs = z["jobs"].fillna(0)
    mine = pd.DataFrame(index=z.index)
    mine["pay_per_job"] = (jobs >= 1) & (
        net / jobs.where(jobs >= 1) > job_cap * (1 + f["pay_cap_slack"])
    )
    mine["one_person_max"] = z["business_type"].isin(f["one_person_types"]) & (
        (z["amount"] - f["one_person_max"]).abs() <= f["one_person_tolerance"]
    )
    no_unit = z[(z["unit"] == "") & z["addr_key"].notna()]
    borrowers = no_unit.groupby("addr_key")["name_key"].nunique()
    mine["shared_address"] = (z["unit"] == "") & (
        z["addr_key"].map(borrowers).fillna(0) >= f["shared_address_min"]
    )
    firsts = z[(z["draw"] == "PPP") & z["name_key"].notna()].groupby("name_key").size()
    mine["duplicate_borrower"] = (z["draw"] == "PPP") & (z["name_key"].map(firsts).fillna(0) > 1)
    mine["too_new"] = z["business_age"].isin(f["too_new_ages"]) & (
        z["amount"] >= f["too_new_min_amount"]
    )
    mine["cap_hugging"] = (
        ((jobs >= 2) & ((net - jobs * job_cap).abs() <= f["cap_tolerance"]))
        | ((z["draw"] == "PPP") & (z["amount"] == p["max_first"]))
        | ((z["draw"] == "PPS") & (z["amount"] == p["max_second"]))
    )
    out = {name: int((mine[name].fillna(False) != z[name]).sum()) for name in mine.columns}
    c = df[df["county_fips"].fillna("").str.startswith("50")].copy()
    sectors = pd.read_parquet(cfg["dirs"]["clean"] / "county_sectors.parquet")
    firms = sectors.assign(firms=sectors["establishments"] + sectors["nonemployers"])
    firms = firms.set_index(["fips", "sector"])["firms"]
    cells = c[(c["draw"] == "PPP") & c["sector"].notna()].groupby(["county_fips", "sector"]).size()
    cells = cells[cells >= f["county_excess_min_loans"]]
    cells = cells[~cells.index.get_level_values(1).isin(f["county_skip_sectors"])]
    known = firms.reindex(cells.index).fillna(0).to_numpy()
    ratio = (cells / np.where(known > 0, known, np.nan)).dropna()
    hot = set(ratio[ratio > threshold].index)
    mine6 = [
        (d == "PPP") and ((k, s) in hot)
        for d, k, s in zip(c["draw"], c["county_fips"], c["sector"], strict=True)
    ]
    out["county_excess"] = int((np.array(mine6) != c["county_excess"].to_numpy()).sum())
    return {"loans_checked": int(len(z)), "county_loans_checked": int(len(c)), "mismatches": out}


def rates(con, by, min_group, where=""):
    cols = ", ".join(f"avg({n}::INT) AS {n}" for n in [*NAMES, "any_flag"])
    return con.execute(f"""
        SELECT {by}, count(*) AS loans, sum(amount) AS dollars, {cols}, avg(weighted) AS weighted
        FROM scored {where} GROUP BY {by} HAVING count(*) >= {min_group} ORDER BY loans DESC
    """).df()


def run(cfg):
    con = data.connect(cfg)
    clean, results = cfg["dirs"]["clean"], cfg["dirs"]["results"]
    con.execute(f"CREATE VIEW loans AS SELECT * FROM {lenders.loans_view(cfg)}")
    con.execute(
        f"CREATE VIEW sectors AS SELECT * FROM "
        f"read_parquet('{(clean / 'county_sectors.parquet').as_posix()}')"
    )
    threshold = cell_threshold(con, cfg)
    sql, weights = flag_sql(cfg, threshold)
    outcome = " OR ".join(cfg["fintech"]["outcome"])
    con.execute(
        f"CREATE TABLE flags AS SELECT *, {weights} AS weighted, ({outcome}) AS any_flag "
        f"FROM ({sql})"
    )
    con.execute(f"COPY flags TO '{(clean / 'flags.parquet').as_posix()}' (FORMAT parquet)")
    check = pandas_check(con, cfg, threshold)
    lender_file = (clean / "lenders.parquet").as_posix()
    con.execute(f"""
        CREATE TABLE scored AS
        SELECT l.loan_number, l.amount, l.draw, l.week, l.state, l.sector, l.round,
               l.lender_key, t.lender_type, t.lender, f.* EXCLUDE (loan_number)
        FROM loans l JOIN flags f USING (loan_number)
        JOIN read_parquet('{lender_file}') t USING (lender_key, lender_state)
    """)
    g = cfg["flags"]["min_group"]
    rates(con, "lender_type", g).to_csv(results / "flags_by_type.csv", index=False)
    rates(con, "lender_type, round", g).to_csv(results / "flags_by_type_round.csv", index=False)
    by_lender = rates(con, "lender_key", max(g, cfg["fintech"]["lender_min_loans"]))
    names = con.execute(
        "SELECT lender_key, mode(lender) AS lender, mode(lender_type) AS lender_type "
        "FROM scored GROUP BY lender_key"
    ).df()
    by_lender = names.merge(by_lender, on="lender_key")
    by_lender.sort_values("loans", ascending=False).to_csv(
        results / "flags_by_lender.csv", index=False
    )
    rates(con, "sector", g).to_csv(results / "flags_by_sector.csv", index=False)
    rates(con, "state", g).to_csv(results / "flags_by_state.csv", index=False)
    rates(con, "week", g).sort_values("week").to_csv(results / "flags_by_week.csv", index=False)
    totals = (
        con.execute(f"""
        SELECT count(*) AS loans, {", ".join(f"sum({n}::INT) AS {n}" for n in NAMES)},
               sum(any_flag::INT) AS any_flag, sum(jobs_missing::INT) AS jobs_missing,
               sum(amount) FILTER (WHERE any_flag) AS any_flag_dollars, sum(amount) AS dollars
        FROM scored
    """)
        .df()
        .iloc[0]
    )
    summary = {
        "county_excess_threshold": threshold,
        "totals": {k: float(v) for k, v in totals.items()},
        "pandas_check": check,
    }
    (results / "flags.json").write_text(json.dumps(summary, indent=2))
    bad = sum(check["mismatches"].values())
    print(
        f"  {int(totals['any_flag']):,} of {int(totals['loans']):,} loans carry a red flag, "
        f"pandas check mismatches: {bad}",
        flush=True,
    )
    if bad:
        raise SystemExit("pandas recheck of the flags does not match DuckDB")
