import json

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow as pa

from pppgraph import data, lenders

BUCKETS = [1, 2, 3, 6, 11, 51, 101]
LABELS = ["1", "2", "3-5", "6-10", "11-50", "51-100", "101+"]


def components(n, u, v):
    parent = np.arange(n, dtype=np.int64)
    u = np.asarray(u, dtype=np.int64)
    v = np.asarray(v, dtype=np.int64)
    while True:
        pu, pv = parent[u], parent[v]
        keep = pu != pv
        if not keep.any():
            return parent
        lo, hi = np.minimum(pu[keep], pv[keep]), np.maximum(pu[keep], pv[keep])
        np.minimum.at(parent, hi, lo)
        while True:
            jumped = parent[parent]
            if np.array_equal(jumped, parent):
                break
            parent = jumped


def star_edges(con, key):
    edges = con.execute(f"""
        SELECT rid, min(rid) OVER (PARTITION BY {key}) AS root FROM nodes
        WHERE {key} IS NOT NULL QUALIFY rid <> root
    """).fetchnumpy()
    return edges["rid"], edges["root"]


def bucket_sql(column):
    edges = [*BUCKETS[1:], None]
    parts = [
        f"WHEN {column} < {e} THEN '{label}'"
        for e, label in zip(edges, LABELS, strict=True)
        if e is not None
    ]
    return f"CASE {' '.join(parts)} ELSE '{LABELS[-1]}' END"


def bucket(sizes):
    return pd.cut(sizes, bins=[*BUCKETS, np.inf], right=False, labels=LABELS)


def component_graph(rows):
    g = nx.Graph()
    for rid, name, place in rows:
        g.add_edge(("loan", rid), ("name", name))
        if place is not None:
            g.add_edge(("loan", rid), ("place", place))
    return g


def run(cfg):
    con = data.connect(cfg)
    clean, results = cfg["dirs"]["clean"], cfg["dirs"]["results"]
    big = cfg["graph"]["big_component"]
    min_group = cfg["flags"]["min_group"]
    con.execute(f"CREATE VIEW loans AS SELECT * FROM {lenders.loans_view(cfg)}")
    con.execute("""
        CREATE TABLE nodes AS
        SELECT row_number() OVER (ORDER BY loan_number) - 1 AS rid, loan_number, lender_key,
               lender_state,
               hash(name_key) AS name_id, hash(place_key) AS place_id
        FROM loans
    """)
    n = con.execute("SELECT count(*) FROM nodes").fetchone()[0]
    u1, v1 = star_edges(con, "name_id")
    u2, v2 = star_edges(con, "place_id")
    comp = components(n, np.concatenate([u1, u2]), np.concatenate([v1, v2]))
    con.register("comp", pa.table({"rid": np.arange(n, dtype=np.int64), "component": comp}))
    flag_file = (clean / "flags.parquet").as_posix()
    lender_file = (clean / "lenders.parquet").as_posix()
    con.execute(f"""
        CREATE TABLE members AS
        SELECT n.rid, n.loan_number, n.name_id, n.place_id, c.component, t.lender_type, t.lender,
               n.lender_key, f.any_flag, f.weighted, f.pay_per_job, f.one_person_max,
               f.county_excess, f.too_new, f.cap_hugging
        FROM nodes n JOIN comp c USING (rid)
        JOIN read_parquet('{flag_file}') f USING (loan_number)
        JOIN read_parquet('{lender_file}') t USING (lender_key, lender_state)
    """)
    con.execute("""
        CREATE TABLE sizes AS
        SELECT component, count(*) AS loans, count(DISTINCT name_id) AS borrowers,
               count(DISTINCT place_id) AS places
        FROM members GROUP BY component
    """)
    con.execute(
        "CREATE TABLE tagged AS SELECT m.*, s.borrowers, s.loans AS comp_loans "
        "FROM members m JOIN sizes s USING (component)"
    )
    con.execute(
        f"COPY (SELECT loan_number, component, borrowers FROM tagged) TO "
        f"'{(clean / 'components.parquet').as_posix()}' (FORMAT parquet)"
    )

    case = bucket_sql("borrowers")
    dist = con.execute(f"""
        SELECT {case} AS bucket, count(*) AS components, sum(loans)::BIGINT AS loans
        FROM sizes GROUP BY bucket
    """).df()
    dist = dist.set_index("bucket").reindex(LABELS, fill_value=0).reset_index()
    dist["loan_share"] = dist["loans"] / dist["loans"].sum()
    dist.to_csv(results / "graph_sizes.csv", index=False)

    by_type = con.execute(f"""
        SELECT lender_type, count(*) AS loans,
               avg((borrowers >= {big})::INT) AS share_in_big,
               avg((borrowers >= 2)::INT) AS share_linked
        FROM tagged GROUP BY lender_type ORDER BY loans DESC
    """).df()
    by_type.to_csv(results / "graph_by_type.csv", index=False)

    density = con.execute(f"""
        SELECT {case} AS bucket, count(*) AS loans, avg(any_flag::INT) AS any_flag,
               avg(weighted) AS weighted,
               avg((pay_per_job OR county_excess OR too_new OR cap_hugging)::INT) AS other_flags,
               avg(one_person_max::INT) AS one_person_max
        FROM tagged GROUP BY bucket
    """).df()
    density = density.set_index("bucket").reindex(LABELS).reset_index()
    density.to_csv(results / "graph_flag_density.csv", index=False)

    lenders_big = con.execute(f"""
        SELECT lender_key, mode(lender) AS lender, mode(lender_type) AS lender_type,
               count(*) AS loans, sum((borrowers >= {big})::INT) AS loans_in_big,
               avg((borrowers >= {big})::INT) AS share_in_big
        FROM tagged GROUP BY lender_key HAVING count(*) >= {cfg["fintech"]["lender_min_loans"]}
        ORDER BY loans_in_big DESC, lender_key LIMIT 25
    """).df()
    lenders_big.to_csv(results / "graph_lenders.csv", index=False)

    top = con.execute(f"""
        SELECT component, borrowers, loans, places FROM sizes
        WHERE borrowers >= {max(big, min_group)}
        ORDER BY borrowers DESC, loans DESC, component LIMIT {cfg["graph"]["networkx_top"]}
    """).df()
    rows = []
    for rank, comp_row in enumerate(top.itertuples(), start=1):
        part = con.execute(f"""
            SELECT rid, name_id, place_id, lender, lender_type, any_flag::INT AS flag
            FROM tagged WHERE component = {comp_row.component}
        """).df()
        g = component_graph(part[["rid", "name_id", "place_id"]].itertuples(index=False))
        places = [d for node, d in g.degree() if node[0] == "place"]
        names = [d for node, d in g.degree() if node[0] == "name"]
        lead = part["lender"].value_counts()
        rows.append(
            {
                "rank": rank,
                "borrowers": int(comp_row.borrowers),
                "loans": int(comp_row.loans),
                "addresses": int(comp_row.places),
                "nodes": g.number_of_nodes(),
                "edges": g.number_of_edges(),
                "max_loans_at_one_address": int(max(places)) if places else 0,
                "max_loans_per_name": int(max(names)) if names else 0,
                "diameter_lower_bound": int(nx.approximation.diameter(g)),
                "flag_share": float(part["flag"].mean()),
                "top_lender": lead.index[0],
                "top_lender_share": float(lead.iloc[0] / len(part)),
                "top_lender_type": part.loc[part["lender"] == lead.index[0], "lender_type"].iloc[0],
                "fintech_share": float(
                    part["lender_type"].isin(["fintech", "fintech partner bank"]).mean()
                ),
            }
        )
    pd.DataFrame(rows).to_csv(results / "graph_top_components.csv", index=False)
    totals = con.execute(f"""
        SELECT count(*), sum(loans) FILTER (WHERE borrowers >= {big}),
               count(*) FILTER (WHERE borrowers >= {big}), max(borrowers)
        FROM sizes
    """).fetchone()
    summary = {
        "loans": int(n),
        "components": int(totals[0]),
        "name_edges": int(len(u1)),
        "address_edges": int(len(u2)),
        "loans_in_big": int(totals[1] or 0),
        "big_components": int(totals[2]),
        "largest_borrowers": int(totals[3]),
    }
    (results / "graph.json").write_text(json.dumps(summary, indent=2))
    print(
        f"  {summary['components']:,} components, {summary['big_components']:,} with "
        f"{big}+ borrowers, largest {summary['largest_borrowers']:,}",
        flush=True,
    )
