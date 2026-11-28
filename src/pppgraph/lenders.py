import json
import zipfile

import pandas as pd
import pyarrow as pa

from pppgraph import data

TYPES = [
    "fintech",
    "fintech partner bank",
    "bank",
    "credit union",
    "community lender",
    "other non-bank",
]
ONE_PERSON = "one_person"


def loans_view(cfg):
    path = (cfg["dirs"]["clean"] / "loans" / "*" / "*.parquet").as_posix()
    return f"read_parquet('{path}', hive_partitioning = true)"


def share(expr):
    return f"avg(coalesce(({expr})::INT, 0))"


def word_rule(words):
    return r"\b(?:" + "|".join(words) + r")\b"


def curated(entries):
    keys = data.lender_key(pa.array([e["name"] for e in entries])).to_pylist()
    return {(k, e.get("state")): e["note"] for k, e in zip(keys, entries, strict=True)}


def fdic_names(cfg):
    df = pd.read_csv(cfg["dirs"]["raw"] / "fdic_institutions.csv", dtype=str)
    df["key"] = data.lender_key(pa.array(df["NAME"].fillna(""))).to_pylist()
    pairs = set(zip(df["key"], df["STALP"], strict=True))
    states = df.groupby("key")["STALP"].nunique()
    return pairs, set(states[states == 1].index)


def ncua_names(cfg):
    path = cfg["dirs"]["raw"] / cfg["sources"]["ncua"].rsplit("/", 1)[1]
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.upper() == "FOICU.TXT")
        df = pd.read_csv(z.open(name), dtype=str, encoding="latin-1")
    return set(zip(strip_cu(df["CU_NAME"].fillna("")), df["STATE"], strict=True))


def strip_cu(names):
    keys = pd.Series(data.lender_key(pa.array(list(names))).to_pylist())
    keys = keys.str.replace(
        r"\b(FEDERAL CREDIT UNION|CREDIT UNION|FEDERAL CU|FCU|CU|INC)\b", " ", regex=True
    )
    return keys.str.replace(r"\s+", " ", regex=True).str.strip()


def classify(table, cfg):
    rules = cfg["lenders"]
    fintech = curated(rules["fintech"])
    partner = curated(rules["partner_bank"])
    pairs, unique = fdic_names(cfg)
    cu = table["lender_key"].str.contains(word_rule(rules["credit_union_words"]), regex=True)
    community = table["lender_key"].str.contains(word_rule(rules["community_words"]), regex=True)
    bankish = table["lender_key"].str.contains(word_rule(rules["bank_words"]), regex=True)
    types, methods = [], []
    rows = zip(table["lender_key"], table["lender_state"], cu, community, bankish, strict=True)
    for key, state, is_cu, is_community, is_bank in rows:
        if (key, state) in fintech or (key, None) in fintech:
            kind, how = "fintech", "curated list"
        elif (key, state) in partner or (key, None) in partner:
            kind, how = "fintech partner bank", "curated list"
        elif is_cu:
            kind, how = "credit union", "name rule"
        elif (key, state) in pairs:
            kind, how = "bank", "FDIC name and state"
        elif key in unique:
            kind, how = "bank", "FDIC name"
        elif is_community:
            kind, how = "community lender", "name rule"
        elif is_bank:
            kind, how = "bank", "name rule"
        else:
            kind, how = "other non-bank", "no rule matched"
        types.append(kind)
        methods.append(how)
    out = table.copy()
    out["lender_type"] = types
    out["method"] = methods
    return out


def reach(con, cfg):
    q = pd.read_parquet(cfg["dirs"]["clean"] / "counties.parquet")
    q = q.dropna(subset=["income"])
    q["income_quintile"] = pd.qcut(q["income"], cfg["forgive"]["quantiles"], labels=False) + 1
    con.register("county_info", q)
    types = ", ".join(f"'{t}'" for t in cfg["flags"]["one_person_types"])
    return con.execute(f"""
        SELECT lender_type,
               count(*) AS loans,
               sum(amount) AS dollars,
               median(amount) AS median_amount,
               {share("amount < 20834")} AS share_under_20833,
               {share(f"business_type IN ({types})")} AS share_one_person,
               {share("business_age = 'New Business or 2 years or less'")} AS share_new_business,
               {share("rural")} AS share_rural,
               {share("lmi")} AS share_lmi,
               {share("nonprofit")} AS share_nonprofit,
               avg(c.income) AS mean_county_income,
               avg(c.minority_share) AS mean_county_minority_share,
               avg(c.black_share) AS mean_county_black_share,
               avg((c.income_quintile = 1)::INT) AS share_poorest_quintile,
               {share("draw = 'PPS'")} AS share_second_draw
        FROM loans l JOIN lender_types t USING (lender_key, lender_state)
        LEFT JOIN county_info c ON l.county_fips = c.fips
        GROUP BY lender_type ORDER BY loans DESC
    """).df()


def run(cfg):
    con = data.connect(cfg)
    con.execute(f"CREATE VIEW loans AS SELECT * FROM {loans_view(cfg)}")
    table = con.execute("""
        SELECT lender_key, lender_state, mode(lender) AS lender, count(*) AS loans,
               sum(amount) AS dollars
        FROM loans GROUP BY lender_key, lender_state
    """).df()
    table = classify(table, cfg)
    clean, results = cfg["dirs"]["clean"], cfg["dirs"]["results"]
    table.to_parquet(clean / "lenders.parquet", index=False)
    con.register("lender_types", table[["lender_key", "lender_state", "lender_type"]])

    ncua = ncua_names(cfg)
    cus = table[table["lender_type"] == "credit union"]
    hit = [
        (k, s) in ncua
        for k, s in zip(strip_cu(cus["lender_key"]), cus["lender_state"], strict=True)
    ]
    total_loans, total_dollars = table["loans"].sum(), table["dollars"].sum()
    by_method = table.groupby("method")[["loans", "dollars"]].sum()
    coverage = {
        "lenders": int(len(table)),
        "loans": int(total_loans),
        "dollars": float(total_dollars),
        "share_loans_by_rule": float(1 - by_method.loc["no rule matched", "loans"] / total_loans)
        if "no rule matched" in by_method.index
        else 1.0,
        "share_dollars_by_rule": float(
            1 - by_method.loc["no rule matched", "dollars"] / total_dollars
        )
        if "no rule matched" in by_method.index
        else 1.0,
        "by_method": {
            m: {"loans": int(r["loans"]), "dollars": float(r["dollars"])}
            for m, r in by_method.iterrows()
        },
        "credit_unions_in_ncua_list": float(sum(hit) / len(hit)) if hit else None,
    }
    (results / "lender_coverage.json").write_text(json.dumps(coverage, indent=2))

    top = (
        table.groupby("lender_key")
        .agg(
            lender=("lender", "first"),
            loans=("loans", "sum"),
            dollars=("dollars", "sum"),
            lender_type=("lender_type", lambda s: "/".join(sorted(set(s)))),
            method=("method", lambda s: "/".join(sorted(set(s)))),
            states=("lender_state", "nunique"),
        )
        .sort_values("loans", ascending=False)
        .reset_index()
    )
    top.insert(0, "rank", range(1, len(top) + 1))
    top.head(cfg["lenders"]["top_check"] * 2).to_csv(results / "top_lenders.csv", index=False)

    types = table.groupby("lender_type")[["loans", "dollars"]].sum()
    types["loan_share"] = types["loans"] / total_loans
    types["dollar_share"] = types["dollars"] / total_dollars
    types.reindex(TYPES).to_csv(results / "lender_types.csv")

    reach(con, cfg).to_csv(results / "reach.csv", index=False)
    con.execute("""
        CREATE TABLE typed AS
        SELECT l.date_approved, l.week, l.round, l.draw, l.amount, l.sector, t.lender_type
        FROM loans l JOIN lender_types t USING (lender_key, lender_state)
    """)
    con.execute("""
        SELECT date_approved, lender_type, count(*) AS loans, sum(amount) AS dollars
        FROM typed GROUP BY date_approved, lender_type ORDER BY date_approved, lender_type
    """).df().to_csv(results / "daily.csv", index=False)
    con.execute("""
        SELECT round, lender_type, count(*) AS loans, sum(amount) AS dollars,
               count(*) / sum(count(*)) OVER (PARTITION BY round) AS loan_share,
               sum(amount) / sum(sum(amount)) OVER (PARTITION BY round) AS dollar_share
        FROM typed GROUP BY round, lender_type ORDER BY round, lender_type
    """).df().to_csv(results / "rounds.csv", index=False)
    con.execute(f"""
        SELECT week, count(*) AS loans,
               {share("lender_type IN ('fintech', 'fintech partner bank')")} AS fintech_share,
               {share("lender_type = 'fintech'")} AS fintech_only_share
        FROM typed GROUP BY week ORDER BY week
    """).df().to_csv(results / "weekly_share.csv", index=False)
    con.execute("""
        SELECT sector, lender_type, count(*) AS loans,
               count(*) / sum(count(*)) OVER (PARTITION BY lender_type) AS share
        FROM typed GROUP BY sector, lender_type ORDER BY lender_type, sector
    """).df().to_csv(results / "reach_sectors.csv", index=False)
    print(
        f"  {len(table):,} lender and state pairs, "
        f"{coverage['share_loans_by_rule']:.4f} of loans matched a rule",
        flush=True,
    )
    for kind, row in types.reindex(TYPES).iterrows():
        print(
            f"  {kind}: {row['loan_share']:.3f} of loans, {row['dollar_share']:.3f} of dollars",
            flush=True,
        )
