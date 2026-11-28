import json
import time
import zipfile

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import xlrd

COLUMNS = [
    "LoanNumber",
    "DateApproved",
    "SBAOfficeCode",
    "ProcessingMethod",
    "BorrowerName",
    "BorrowerAddress",
    "BorrowerCity",
    "BorrowerState",
    "BorrowerZip",
    "LoanStatusDate",
    "LoanStatus",
    "Term",
    "SBAGuarantyPercentage",
    "InitialApprovalAmount",
    "CurrentApprovalAmount",
    "UndisbursedAmount",
    "FranchiseName",
    "ServicingLenderLocationID",
    "ServicingLenderName",
    "ServicingLenderAddress",
    "ServicingLenderCity",
    "ServicingLenderState",
    "ServicingLenderZip",
    "RuralUrbanIndicator",
    "HubzoneIndicator",
    "LMIIndicator",
    "BusinessAgeDescription",
    "ProjectCity",
    "ProjectCountyName",
    "ProjectState",
    "ProjectZip",
    "CD",
    "JobsReported",
    "NAICSCode",
    "Race",
    "Ethnicity",
    "UTILITIES_PROCEED",
    "PAYROLL_PROCEED",
    "MORTGAGE_INTEREST_PROCEED",
    "RENT_PROCEED",
    "REFINANCE_EIDL_PROCEED",
    "HEALTH_CARE_PROCEED",
    "DEBT_INTEREST_PROCEED",
    "BusinessType",
    "OriginatingLenderLocationID",
    "OriginatingLender",
    "OriginatingLenderCity",
    "OriginatingLenderState",
    "Gender",
    "Veteran",
    "NonProfit",
    "ForgivenessAmount",
    "ForgivenessDate",
]

SECTORS = {"32": "31", "33": "31", "45": "44", "49": "48"}


def connect(cfg):
    temp = cfg["dirs"]["temp"]
    temp.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{cfg['run']['memory_limit']}'")
    con.execute(f"SET threads = {cfg['run']['threads']}")
    con.execute(f"SET temp_directory = '{temp.as_posix()}'")
    con.execute("SET preserve_insertion_order = false")
    con.execute("SET enable_progress_bar = false")
    return con


def clean_text(arr, keep_hash=False):
    arr = pc.utf8_normalize(arr, form="NFKD")
    arr = pc.replace_substring_regex(arr, r"\p{Mn}", "")
    arr = pc.utf8_upper(arr)
    arr = pc.replace_substring(arr, "&", " AND ")
    arr = pc.replace_substring_regex(arr, r"['.]", "")
    arr = pc.replace_substring_regex(arr, r"[^A-Z0-9# ]+" if keep_hash else r"[^A-Z0-9 ]+", " ")
    arr = pc.replace_substring_regex(arr, r"\s+", " ")
    return pc.utf8_trim_whitespace(arr)


def address_parts(arr, suffixes, units):
    arr = clean_text(arr, keep_hash=True)
    arr = pc.replace_substring_regex(arr, r"\b(P ?O|POST OFFICE) BOX\b", "PO BOX")
    arr = pc.replace_substring_regex(arr, r"\b(" + "|".join(units) + r")\b", "#")
    for word, short in suffixes.items():
        arr = pc.replace_substring_regex(arr, rf"\b{word}\b", short)
    parts = pc.split_pattern(arr, "#", max_splits=1)
    street = pc.utf8_trim_whitespace(pc.list_element(pc.fill_null(parts, [""]), 0))
    unit = pc.if_else(pc.greater(pc.list_value_length(parts), 1), pc.list_slice(parts, 1, 2), None)
    unit = pc.list_element(pc.fill_null(unit, [""]), 0)
    unit = pc.utf8_trim_whitespace(pc.replace_substring_regex(unit, r"[#\s]+", " "))
    empty = pc.equal(street, "")
    street, unit = pc.if_else(empty, unit, street), pc.if_else(empty, "", unit)
    null = pc.is_null(arr)
    return pc.if_else(null, None, street), pc.if_else(null, None, unit)


def lender_key(arr):
    arr = clean_text(arr)
    arr = pc.replace_substring_regex(arr, r"^THE ", "")
    arr = pc.replace_substring_regex(arr, r"\bNATIONAL ASSOCIATION\b|\bN A\b", "NA")
    return arr


def county_key(arr, drop):
    arr = clean_text(arr)
    arr = pc.replace_substring_regex(arr, r"\bSAINT\b", "ST")
    arr = pc.replace_substring_regex(arr, r"\bSAINTE\b", "STE")
    for word in sorted(drop, key=len, reverse=True):
        arr = pc.replace_substring_regex(arr, rf"\b{word}$", "")
    return pc.replace_substring_regex(arr, r"\s+", "")


def sector(naics):
    two = pc.utf8_slice_codeunits(naics, 0, 2)
    for old, new in SECTORS.items():
        two = pc.if_else(pc.equal(two, old), new, two)
    return two


def files(cfg):
    paths = [cfg["dirs"]["raw"] / name for name in cfg["sources"]["ppp_files"]]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing raw files, run fetch first: {', '.join(missing)}")
    for p in paths:
        with open(p, encoding="latin-1") as f:
            header = f.readline().strip().split(",")
        if header != COLUMNS:
            raise SystemExit(f"{p.name} has unexpected columns")
    return paths


def read_sql(paths):
    names = ", ".join(f"'{p.as_posix()}'" for p in paths)
    cols = ", ".join(f"'{c}': 'VARCHAR'" for c in COLUMNS)
    return (
        f"read_csv([{names}], header = true, delim = ',', quote = '\"', escape = '\"', "
        f"encoding = 'latin-1', filename = true, columns = {{{cols}}})"
    )


def select_sql(paths, cfg):
    p = cfg["program"]
    r2, r3 = p["round2"][0], p["round3"][0]
    return f"""
    SELECT
        filename AS source_file,
        TRY_CAST(LoanNumber AS BIGINT) AS loan_number,
        ProcessingMethod AS draw,
        TRY_STRPTIME(DateApproved, '%m/%d/%Y')::DATE AS date_approved,
        CASE WHEN date_approved < DATE '{r2}' THEN 1
             WHEN date_approved < DATE '{r3}' THEN 2 ELSE 3 END::TINYINT AS round,
        date_trunc('week', date_approved)::DATE AS week,
        TRY_CAST(InitialApprovalAmount AS DOUBLE) AS amount,
        TRY_CAST(CurrentApprovalAmount AS DOUBLE) AS current_amount,
        TRY_CAST(UndisbursedAmount AS DOUBLE) AS undisbursed,
        TRY_CAST(ForgivenessAmount AS DOUBLE) AS forgiven,
        TRY_STRPTIME(ForgivenessDate, '%m/%d/%Y')::DATE AS forgiven_date,
        LoanStatus AS status,
        TRY_STRPTIME(LoanStatusDate, '%m/%d/%Y')::DATE AS status_date,
        TRY_CAST(Term AS INTEGER) AS term,
        TRY_CAST(TRY_CAST(JobsReported AS DOUBLE) AS INTEGER) AS jobs,
        NAICSCode AS naics,
        trim(regexp_replace(regexp_replace(BusinessType, '[^ -~]', '-', 'g'), '\\s+', ' ', 'g'))
            AS business_type,
        BusinessAgeDescription AS business_age,
        RuralUrbanIndicator = 'R' AS rural,
        HubzoneIndicator = 'Y' AS hubzone,
        LMIIndicator = 'Y' AS lmi,
        coalesce(NonProfit = 'Y', false) AS nonprofit,
        FranchiseName IS NOT NULL AS franchise,
        TRY_CAST(PAYROLL_PROCEED AS DOUBLE) AS payroll_proceed,
        coalesce(TRY_CAST(REFINANCE_EIDL_PROCEED AS DOUBLE), 0) AS refinance_proceed,
        OriginatingLender AS lender,
        OriginatingLenderState AS lender_state,
        OriginatingLenderLocationID AS lender_location,
        coalesce(ProjectState, BorrowerState) AS state,
        ProjectCountyName AS county_name,
        CASE WHEN regexp_matches(BorrowerZip, '^[0-9]{{5}}') THEN left(BorrowerZip, 5) END AS zip5,
        BorrowerName AS borrower_name,
        BorrowerAddress AS borrower_address
    FROM {read_sql(paths)}
    """


def county_table(cfg):
    path = cfg["dirs"]["raw"] / cfg["sources"]["counties"].rsplit("/", 1)[1]
    df = pd.read_csv(path, sep="|", dtype=str, encoding="utf-8")
    df["fips"] = df["STATEFP"] + df["COUNTYFP"]
    df["key"] = (
        df["STATE"]
        + "|"
        + pd.Series(
            county_key(pa.array(df["COUNTYNAME"]), cfg["normalize"]["county_drop"]).to_pylist()
        )
    )
    df = df.drop_duplicates("key", keep=False)
    return pa.array(df["key"].tolist()), pa.array(df["fips"].tolist())


def transform(batch, cfg, keys, fips):
    norm = cfg["normalize"]
    name = clean_text(batch.column("borrower_name"))
    street, unit = address_parts(batch.column("borrower_address"), norm["suffixes"], norm["units"])
    zip5 = batch.column("zip5")
    ckey = pc.binary_join_element_wise(
        batch.column("state"), county_key(batch.column("county_name"), norm["county_drop"]), "|"
    )
    idx = pc.index_in(ckey, value_set=keys)
    idx = pc.coalesce(
        idx, pc.index_in(pc.binary_join_element_wise(ckey, "CITY", ""), value_set=keys)
    )
    out = batch.drop_columns(["borrower_name", "borrower_address", "source_file"])
    out = out.append_column("sector", sector(batch.column("naics")))
    out = out.append_column("lender_key", lender_key(batch.column("lender")))
    out = out.append_column("county_fips", pc.take(fips, idx))
    out = out.append_column("name_norm", name)
    out = out.append_column("street", street)
    out = out.append_column("unit", unit)
    out = out.append_column("name_key", pc.binary_join_element_wise(name, zip5, "|"))
    out = out.append_column("addr_key", pc.binary_join_element_wise(street, zip5, "|"))
    place = pc.binary_join_element_wise(street, unit, zip5, "|")
    return out.append_column("place_key", place)


def line_count(path):
    n = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            n += chunk.count(b"\n")
    return n - 1


def quality(con, paths, cfg):
    src = read_sql(paths)
    per_file = con.execute(
        f"SELECT filename, count(*) FROM {src} GROUP BY filename ORDER BY filename"
    ).fetchall()
    rows = {}
    for path, n in per_file:
        name = path.replace("\\", "/").rsplit("/", 1)[1]
        rows[name] = {"duckdb_rows": n}
    for p in paths:
        rows[p.name]["line_count_rows"] = line_count(p)
    nulls = ", ".join(f"count(*) - count({c}) AS {c}" for c in COLUMNS)
    null_row = con.execute(f"SELECT {nulls} FROM {src}").fetchone()
    first, last = cfg["program"]["round1"][0], cfg["program"]["last_date"]
    checks = (
        con.execute(f"""
        SELECT
            count(*) AS rows,
            count(DISTINCT LoanNumber) AS distinct_loan_numbers,
            count(*) FILTER (WHERE TRY_CAST(LoanNumber AS BIGINT) IS NULL) AS bad_loan_numbers,
            count(*) FILTER (WHERE TRY_STRPTIME(DateApproved, '%m/%d/%Y') IS NULL) AS bad_dates,
            count(*) FILTER (WHERE TRY_STRPTIME(DateApproved, '%m/%d/%Y')::DATE
                NOT BETWEEN DATE '{first}' AND DATE '{last}') AS dates_outside_program,
            count(*) FILTER (WHERE TRY_CAST(InitialApprovalAmount AS DOUBLE) IS NULL)
                AS bad_amounts,
            count(*) FILTER (WHERE TRY_CAST(InitialApprovalAmount AS DOUBLE) <= 0)
                AS zero_or_negative_amounts,
            count(*) FILTER (WHERE NOT regexp_matches(coalesce(BorrowerZip, ''),
                '^[0-9]{{5}}(-[0-9]{{4}})?$')) AS bad_zips,
            count(*) FILTER (WHERE ProcessingMethod NOT IN ('PPP', 'PPS')
                OR ProcessingMethod IS NULL) AS bad_draws,
            count(*) FILTER (WHERE TRY_CAST(JobsReported AS DOUBLE) IS NULL) AS missing_jobs,
            count(*) FILTER (WHERE TRY_CAST(JobsReported AS DOUBLE) = 0) AS zero_jobs,
            count(*) FILTER (WHERE ProcessingMethod = 'PPS'
                AND TRY_STRPTIME(DateApproved, '%m/%d/%Y') < DATE '{cfg["program"]["round3"][0]}')
                AS second_draw_before_round3
        FROM {src}
    """)
        .fetchdf()
        .iloc[0]
        .to_dict()
    )
    report = {
        "files": rows,
        "checks": {k: int(v) for k, v in checks.items()},
        "nulls": dict(zip(COLUMNS, [int(v) for v in null_row], strict=True)),
    }
    report["checks"]["row_count_mismatch_files"] = sum(
        1 for r in rows.values() if r["duckdb_rows"] != r["line_count_rows"]
    )
    return report


def zip_member(path, suffix):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith(suffix)]
        if len(names) != 1:
            raise SystemExit(f"{path.name} should hold one {suffix} file, found {names}")
        return z.open(names[0])


def context(cfg):
    raw = cfg["dirs"]["raw"]
    src = cfg["sources"]
    with zip_member(raw / src["cbp"].rsplit("/", 1)[1], ".txt") as f:
        cbp = pd.read_csv(f, dtype=str, encoding="latin-1")
    cbp.columns = [c.lower() for c in cbp.columns]
    cbp = cbp[cbp["naics"].str.match(r"^\d\d----$")]
    cbp = pd.DataFrame(
        {
            "fips": cbp["fipstate"].str.zfill(2) + cbp["fipscty"].str.zfill(3),
            "sector": cbp["naics"].str[:2],
            "establishments": pd.to_numeric(cbp["est"]),
        }
    )
    with zip_member(raw / src["nonemployer"].rsplit("/", 1)[1], ".txt") as f:
        nes = pd.read_csv(f, dtype=str, encoding="latin-1")
    nes.columns = [c.lower() for c in nes.columns]
    nes = nes[nes["naics"].str.match(r"^\d\d(-\d\d)?$") & (nes["naics"] != "00")]
    nes = pd.DataFrame(
        {
            "fips": nes["st"].str.zfill(2) + nes["cty"].str.zfill(3),
            "sector": nes["naics"].str[:2],
            "nonemployers": pd.to_numeric(nes["estab"]),
        }
    )
    sectors = cbp.merge(nes, on=["fips", "sector"], how="outer").fillna(0)
    sheet = xlrd.open_workbook(raw / src["saipe"].rsplit("/", 1)[1]).sheet_by_index(0)
    head = [str(v).strip() for v in sheet.row_values(3)]
    saipe = pd.DataFrame([sheet.row_values(i) for i in range(4, sheet.nrows)], columns=head)
    saipe = saipe.astype(str)
    saipe = saipe[saipe["County FIPS Code"] != "000"]
    income = pd.DataFrame(
        {
            "fips": saipe["State FIPS Code"].str.zfill(2) + saipe["County FIPS Code"].str.zfill(3),
            "income": pd.to_numeric(saipe["Median Household Income"], errors="coerce"),
            "poverty": pd.to_numeric(saipe["Poverty Percent, All Ages"], errors="coerce") / 100,
        }
    )
    pop = pd.read_csv(
        raw / src["population"].rsplit("/", 1)[1],
        dtype=str,
        encoding="latin-1",
        usecols=[
            "STATE",
            "COUNTY",
            "YEAR",
            "AGEGRP",
            "TOT_POP",
            "NHWA_MALE",
            "NHWA_FEMALE",
            "BA_MALE",
            "BA_FEMALE",
            "H_MALE",
            "H_FEMALE",
        ],
    )
    pop = pop[(pop["YEAR"] == "12") & (pop["AGEGRP"] == "0")]
    num = pop[
        ["TOT_POP", "NHWA_MALE", "NHWA_FEMALE", "BA_MALE", "BA_FEMALE", "H_MALE", "H_FEMALE"]
    ].apply(pd.to_numeric)
    race = pd.DataFrame(
        {
            "fips": pop["STATE"].str.zfill(2) + pop["COUNTY"].str.zfill(3),
            "population": num["TOT_POP"],
            "minority_share": 1 - (num["NHWA_MALE"] + num["NHWA_FEMALE"]) / num["TOT_POP"],
            "black_share": (num["BA_MALE"] + num["BA_FEMALE"]) / num["TOT_POP"],
            "hispanic_share": (num["H_MALE"] + num["H_FEMALE"]) / num["TOT_POP"],
        }
    )
    counties = income.merge(race, on="fips", how="outer")
    return sectors, counties


def run(cfg):
    clean = cfg["dirs"]["clean"]
    results = cfg["dirs"]["results"]
    clean.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    paths = files(cfg)
    con = connect(cfg)
    keys, fips = county_table(cfg)
    t = time.time()
    writers = {}
    reader = con.sql(select_sql(paths, cfg)).to_arrow_reader(200_000)
    total = 0
    for i, batch in enumerate(reader):
        out = pa.Table.from_batches([batch])
        out = transform(out, cfg, keys, fips)
        for draw in ["PPP", "PPS"]:
            part = out.filter(pc.equal(out.column("draw"), draw))
            if part.num_rows == 0:
                continue
            if draw not in writers:
                folder = clean / "loans" / f"draw={draw}"
                folder.mkdir(parents=True, exist_ok=True)
                writers[draw] = pq.ParquetWriter(folder / "part-0.parquet", part.schema)
            writers[draw].write_table(part)
        total += out.num_rows
        if i % 10 == 9:
            print(f"  {total:,} rows in {time.time() - t:.0f} s", flush=True)
    for w in writers.values():
        w.close()
    print(f"  wrote {total:,} loans in {time.time() - t:.0f} s", flush=True)
    sectors, counties = context(cfg)
    sectors.to_parquet(clean / "county_sectors.parquet", index=False)
    counties.to_parquet(clean / "counties.parquet", index=False)
    report = quality(con, paths, cfg)
    loans = f"read_parquet('{(clean / 'loans' / '*' / '*.parquet').as_posix()}')"
    matched = con.execute(f"""
        SELECT count(*) FILTER (WHERE county_fips IS NOT NULL) / count(*),
               sum(amount) FILTER (WHERE county_fips IS NOT NULL) / sum(amount),
               count(*) FILTER (WHERE draw NOT IN ('PPP', 'PPS') OR draw IS NULL)
        FROM {loans}
    """).fetchone()
    report["county_match"] = {
        "loan_share": round(matched[0], 6),
        "dollar_share": round(matched[1], 6),
    }
    report["checks"]["rows_written"] = total
    report["checks"]["rows_dropped_bad_draw"] = int(matched[2])
    (results / "quality.json").write_text(json.dumps(report, indent=2))
    c = report["checks"]
    print(
        f"  {c['rows']:,} rows, {c['distinct_loan_numbers']:,} distinct loan numbers, "
        f"county match {report['county_match']['loan_share']:.4f}",
        flush=True,
    )
    if c["rows"] != c["distinct_loan_numbers"]:
        print("  warning: LoanNumber is not unique", flush=True)
