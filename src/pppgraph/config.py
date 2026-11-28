import datetime as dt
import tomllib
from pathlib import Path


class ConfigError(ValueError):
    pass


def get(cfg, section, key, kind):
    node = cfg
    for part in section.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"missing section [{section}]")
        node = node[part]
    if key not in node:
        raise ConfigError(f"missing key '{key}' in [{section}]")
    value = node[key]
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
        node[key] = value
    if isinstance(value, bool) and kind is not bool:
        raise ConfigError(f"[{section}] {key} must be {kind.__name__}, got bool")
    if not isinstance(value, kind):
        raise ConfigError(f"[{section}] {key} must be {kind.__name__}, got {type(value).__name__}")
    return value


def in_range(cfg, section, key, kind, low=None, high=None):
    value = get(cfg, section, key, kind)
    if low is not None and value < low:
        raise ConfigError(f"[{section}] {key} must be at least {low}, got {value}")
    if high is not None and value > high:
        raise ConfigError(f"[{section}] {key} must be at most {high}, got {value}")
    return value


def text_list(cfg, section, key, allow_empty=False):
    value = get(cfg, section, key, list)
    if not value and not allow_empty:
        raise ConfigError(f"[{section}] {key} must not be empty")
    for item in value:
        if not isinstance(item, str) or not item:
            raise ConfigError(f"[{section}] {key} must hold non-empty strings")
    return value


def date_pair(cfg, section, key):
    value = get(cfg, section, key, list)
    if len(value) != 2 or not all(isinstance(d, dt.date) for d in value):
        raise ConfigError(f"[{section}] {key} must be two dates")
    if value[0] > value[1]:
        raise ConfigError(f"[{section}] {key} starts after it ends")
    return value


def lender_list(cfg, key):
    value = get(cfg, "lenders", key, list)
    for item in value:
        if not isinstance(item, dict) or not {"name", "note"} <= set(item) <= {
            "name",
            "note",
            "state",
        }:
            raise ConfigError(f"[lenders] {key} entries need a name, a note and maybe a state")
        if not all(isinstance(v, str) and v for v in item.values()):
            raise ConfigError(f"[lenders] {key} entries need non-empty text values")
        if "state" in item and len(item["state"]) != 2:
            raise ConfigError(f"[lenders] {key} state must be a two letter code")
    return value


def validate(cfg):
    for key in ["raw", "clean", "results", "charts", "temp"]:
        get(cfg, "paths", key, str)
    in_range(cfg, "run", "seed", int, 0)
    in_range(cfg, "run", "threads", int, 1, 64)
    memory = get(cfg, "run", "memory_limit", str)
    if not memory.upper().endswith(("MB", "GB")) or not memory[:-2].strip().isdigit():
        raise ConfigError(f"[run] memory_limit must look like 1500MB or 2GB, got {memory}")

    for key in [
        "ppp_base",
        "cbp",
        "nonemployer",
        "saipe",
        "population",
        "counties",
        "ncua",
        "fdic",
    ]:
        url = get(cfg, "sources", key, str)
        if not url.startswith("https://"):
            raise ConfigError(f"[sources] {key} must be an https URL")
    files = text_list(cfg, "sources", "ppp_files")
    if len(set(files)) != len(files) or not all(f.endswith(".csv") for f in files):
        raise ConfigError("[sources] ppp_files must be unique .csv names")
    get(cfg, "sources", "dictionary", str)
    in_range(cfg, "sources", "fdic_page", int, 100, 10000)
    in_range(cfg, "sources", "retries", int, 1, 20)
    in_range(cfg, "sources", "timeout", int, 5, 600)

    rounds = [date_pair(cfg, "program", f"round{i}") for i in (1, 2, 3)]
    for a, b in zip(rounds, rounds[1:], strict=False):
        if a[1] >= b[0]:
            raise ConfigError("[program] rounds must be in date order without overlap")
    last = get(cfg, "program", "last_date", dt.date)
    if last < rounds[2][1]:
        raise ConfigError("[program] last_date must be on or after the end of round3")
    if get(cfg, "program", "eligible_by", dt.date) >= rounds[0][0]:
        raise ConfigError("[program] eligible_by must be before round1")
    in_range(cfg, "program", "annual_pay_cap", float, 1)
    in_range(cfg, "program", "multiple", float, 0.5, 10)
    in_range(cfg, "program", "multiple_naics72_second", float, 0.5, 10)
    in_range(cfg, "program", "max_first", float, 1)
    in_range(cfg, "program", "max_second", float, 1)

    suffixes = get(cfg, "normalize", "suffixes", dict)
    if not suffixes or not all(isinstance(v, str) and v for v in suffixes.values()):
        raise ConfigError("[normalize] suffixes must map words to short forms")
    text_list(cfg, "normalize", "units")
    text_list(cfg, "normalize", "county_drop")

    lender_list(cfg, "fintech")
    lender_list(cfg, "partner_bank")
    text_list(cfg, "lenders", "credit_union_words")
    text_list(cfg, "lenders", "community_words")
    text_list(cfg, "lenders", "bank_words")
    in_range(cfg, "lenders", "top_check", int, 1, 1000)

    text_list(cfg, "flags", "one_person_types")
    in_range(cfg, "flags", "one_person_max", float, 1)
    in_range(cfg, "flags", "one_person_tolerance", float, 0)
    in_range(cfg, "flags", "pay_cap_slack", float, 0, 10)
    in_range(cfg, "flags", "shared_address_min", int, 2)
    text_list(cfg, "flags", "too_new_ages")
    in_range(cfg, "flags", "too_new_min_amount", float, 0)
    in_range(cfg, "flags", "county_excess_quantile", float, 0.5, 0.9999)
    in_range(cfg, "flags", "county_excess_min_loans", int, 1)
    text_list(cfg, "flags", "county_skip_sectors", allow_empty=True)
    in_range(cfg, "flags", "cap_tolerance", float, 0)
    in_range(cfg, "flags", "min_group", int, 1)
    weights = get(cfg, "flags", "weights", dict)
    names = [
        "pay_per_job",
        "one_person_max",
        "shared_address",
        "duplicate_borrower",
        "too_new",
        "county_excess",
        "cap_hugging",
    ]
    if sorted(weights) != sorted(names):
        raise ConfigError(f"[flags.weights] needs exactly these keys: {', '.join(names)}")
    for name in names:
        in_range(cfg, "flags.weights", name, float, 0, 100)

    in_range(cfg, "anomaly", "sample_rows", int, 1000)
    in_range(cfg, "anomaly", "trees", int, 10, 2000)
    in_range(cfg, "anomaly", "chunk_rows", int, 1000)
    tops = get(cfg, "anomaly", "top_shares", list)
    if not tops or not all(isinstance(t, float) and 0 < t < 1 for t in tops):
        raise ConfigError("[anomaly] top_shares must be fractions between 0 and 1")

    in_range(cfg, "graph", "big_component", int, 2)
    in_range(cfg, "graph", "networkx_top", int, 1, 500)

    outcome = text_list(cfg, "fintech", "outcome")
    if not set(outcome) <= set(names):
        raise ConfigError("[fintech] outcome must list flag names from [flags.weights]")
    in_range(cfg, "fintech", "logit_rows", int, 1000)
    in_range(cfg, "fintech", "top_fintech", int, 1, 20)
    in_range(cfg, "fintech", "lender_min_loans", int, 10)
    in_range(cfg, "fintech", "fdr", float, 0.0001, 0.5)
    in_range(cfg, "fintech", "tol", float, 1e-14, 1e-2)
    in_range(cfg, "fintech", "max_iter", int, 1, 10000)

    in_range(cfg, "forgive", "full_ratio", float, 0.5, 1.0)
    text_list(cfg, "forgive", "final_status")
    valid_start = get(cfg, "forgive", "valid_start", dt.date)
    if not rounds[0][0] < valid_start <= rounds[1][1]:
        raise ConfigError("[forgive] valid_start must fall inside the 2020 rounds")
    for key in ["train_rows", "logit_rows", "contrib_rows"]:
        in_range(cfg, "forgive", key, int, 1000)
    in_range(cfg, "forgive", "learning_rate", float, 0.001, 1.0)
    in_range(cfg, "forgive", "num_leaves", int, 2, 4096)
    in_range(cfg, "forgive", "min_data_in_leaf", int, 1)
    in_range(cfg, "forgive", "rounds", int, 10, 100000)
    in_range(cfg, "forgive", "early_stopping", int, 1, 10000)
    in_range(cfg, "forgive", "quantiles", int, 2, 20)
    in_range(cfg, "forgive", "bins", int, 2, 100)


def load(path="config.toml"):
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    try:
        with open(path, "rb") as f:
            cfg = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path} is not valid TOML: {e}") from e
    validate(cfg)
    root = path.resolve().parent
    cfg["dirs"] = {key: root / value for key, value in cfg["paths"].items()}
    return cfg
