import tomllib
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pytest

from pppgraph import config, data, flags, lenders

ROOT = Path(__file__).resolve().parents[1]


def settings(tmp_path):
    with open(ROOT / "config.toml", "rb") as f:
        cfg = tomllib.load(f)
    cfg["flags"]["county_excess_min_loans"] = 1
    cfg["flags"]["county_excess_quantile"] = 0.5
    config.validate(cfg)
    cfg["dirs"] = {"raw": tmp_path, "clean": tmp_path, "results": tmp_path, "temp": tmp_path}
    return cfg


def loan(n, **kw):
    row = {
        "loan_number": n,
        "draw": "PPP",
        "amount": 10000.0,
        "jobs": 2,
        "naics": "541110",
        "sector": "54",
        "business_type": "Corporation",
        "business_age": "Existing or more than 2 years old",
        "refinance_proceed": 0.0,
        "name_key": f"NAME {n}|45220",
        "addr_key": f"{n} MAIN ST|45220",
        "unit": "",
        "county_fips": None,
    }
    row.update(kw)
    return row


ROWS = [
    loan(1, amount=100000.0),
    loan(2, amount=40000.0),
    loan(3, amount=100000.0, refinance_proceed=50000.0),
    loan(4, amount=40000.0, jobs=1, naics="722511", draw="PPS"),
    loan(5, amount=40000.0, jobs=1, naics="722511"),
    loan(6, jobs=0),
    loan(7, business_type="Sole Proprietorship", amount=20832.0, jobs=1),
    loan(8, business_type="Corporation", amount=20833.0, jobs=1),
    loan(9, business_type="Sole Proprietorship", amount=15000.0, jobs=1),
    *[loan(10 + i, addr_key="9 ELM ST|45220") for i in range(5)],
    *[loan(20 + i, addr_key="8 ELM ST|45220", unit=str(i)) for i in range(5)],
    *[loan(30 + i, addr_key="7 ELM ST|45220") for i in range(4)],
    loan(40, name_key="SAME NAME|45220"),
    loan(41, name_key="SAME NAME|45220"),
    loan(42, name_key="TWO DRAWS|45220"),
    loan(43, name_key="TWO DRAWS|45220", draw="PPS"),
    loan(50, business_age="Startup, Loan Funds will Open Business", amount=200000.0, jobs=20),
    loan(51, business_age="Startup, Loan Funds will Open Business", amount=50000.0, jobs=5),
    loan(52, amount=500000.0, jobs=40),
    *[loan(60 + i, county_fips="39061", sector="23") for i in range(3)],
    loan(63, county_fips="39061", sector="23", draw="PPS"),
    loan(64, county_fips="39017", sector="23"),
    *[loan(70 + i, county_fips="39017", sector="11") for i in range(5)],
    *[loan(75 + i, county_fips="72001", sector="44") for i in range(5)],
    loan(80, amount=62500.0, jobs=3),
    loan(81, amount=10000000.0, jobs=500),
]

SECTORS = pd.DataFrame(
    {
        "fips": ["39061", "39017", "39017", "72001"],
        "sector": ["23", "23", "11", "44"],
        "establishments": [1.0, 6.0, 0.0, 0.0],
        "nonemployers": [0.0, 4.0, 0.0, 0.0],
    }
)


@pytest.fixture
def flagged(tmp_path):
    cfg = settings(tmp_path)
    con = duckdb.connect()
    con.register("loans_df", pd.DataFrame(ROWS))
    con.execute("CREATE TABLE loans AS SELECT * FROM loans_df")
    con.register("sectors", SECTORS)
    threshold = flags.cell_threshold(con, cfg)
    sql, _ = flags.flag_sql(cfg, threshold)
    out = con.execute(sql).df().set_index("loan_number")
    return out, threshold


def test_pay_per_job(flagged):
    out, _ = flagged
    assert out.loc[1, "pay_per_job"]
    assert not out.loc[2, "pay_per_job"]
    assert not out.loc[3, "pay_per_job"]
    assert not out.loc[4, "pay_per_job"]
    assert out.loc[5, "pay_per_job"]
    assert not out.loc[6, "pay_per_job"]
    assert out.loc[6, "jobs_missing"]


def test_one_person_max(flagged):
    out, _ = flagged
    assert out.loc[7, "one_person_max"]
    assert not out.loc[8, "one_person_max"]
    assert not out.loc[9, "one_person_max"]


def test_shared_address(flagged):
    out, _ = flagged
    assert out.loc[10:14, "shared_address"].all()
    assert not out.loc[20:24, "shared_address"].any()
    assert not out.loc[30:33, "shared_address"].any()


def test_duplicate_borrower(flagged):
    out, _ = flagged
    assert out.loc[40, "duplicate_borrower"] and out.loc[41, "duplicate_borrower"]
    assert not out.loc[42, "duplicate_borrower"]
    assert not out.loc[43, "duplicate_borrower"]


def test_too_new(flagged):
    out, _ = flagged
    assert out.loc[50, "too_new"]
    assert not out.loc[51, "too_new"]
    assert not out.loc[52, "too_new"]


def test_county_excess(flagged):
    out, threshold = flagged
    assert threshold == pytest.approx((3.0 + 0.1) / 2)
    assert out.loc[60:62, "county_excess"].all()
    assert not out.loc[63, "county_excess"]
    assert not out.loc[64, "county_excess"]
    assert not out.loc[70:74, "county_excess"].any()
    assert not out.loc[75:79, "county_excess"].any()


def test_cap_hugging(flagged):
    out, _ = flagged
    assert out.loc[80, "cap_hugging"]
    assert out.loc[81, "cap_hugging"]
    assert not out.loc[2, "cap_hugging"]


def test_lender_types(tmp_path):
    cfg = settings(tmp_path)
    pd.DataFrame(
        {
            "CERT": ["1", "2"],
            "NAME": ["First Example Bank", "Unique Bank of Somewhere"],
            "STALP": ["OH", "TX"],
            "CITY": ["Cincinnati", "Austin"],
            "ACTIVE": ["1", "1"],
        }
    ).to_csv(tmp_path / "fdic_institutions.csv", index=False)
    names = [
        ("Kabbage, Inc.", "GA", "fintech", "curated list"),
        ("Cross River Bank", "NJ", "fintech partner bank", "curated list"),
        ("Legacy Bank", "OK", "fintech partner bank", "curated list"),
        ("Legacy Bank", "KS", "bank", "name rule"),
        ("Navy FCU", "VA", "credit union", "name rule"),
        ("First Example Bank", "OH", "bank", "FDIC name and state"),
        ("Unique Bank of Somewhere", "CA", "bank", "FDIC name"),
        ("Economic and Community Development Institute", "OH", "community lender", "name rule"),
        ("A10Capital, LLC", "ID", "other non-bank", "no rule matched"),
    ]
    table = pd.DataFrame(
        {
            "lender_key": data.lender_key(pa.array([n[0] for n in names])).to_pylist(),
            "lender_state": [n[1] for n in names],
        }
    )
    out = lenders.classify(table, cfg)
    assert out["lender_type"].tolist() == [n[2] for n in names]
    assert out["method"].tolist() == [n[3] for n in names]
