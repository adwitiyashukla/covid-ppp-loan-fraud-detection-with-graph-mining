import http.server
import threading
import tomllib
from pathlib import Path

import pyarrow as pa
import pytest

from pppgraph import config, data, fetch

ROOT = Path(__file__).resolve().parents[1]


def raw_config():
    with open(ROOT / "config.toml", "rb") as f:
        return tomllib.load(f)


def test_config_loads():
    cfg = config.load(ROOT / "config.toml")
    assert cfg["dirs"]["raw"] == ROOT / "data" / "raw"
    assert len(cfg["sources"]["ppp_files"]) == 13


def drop_raw(cfg):
    del cfg["paths"]["raw"]


def text_threads(cfg):
    cfg["run"]["threads"] = "4"


def swap_rounds(cfg):
    cfg["program"]["round2"], cfg["program"]["round3"] = (
        cfg["program"]["round3"],
        cfg["program"]["round2"],
    )


def no_files(cfg):
    cfg["sources"]["ppp_files"] = []


def lose_weight(cfg):
    del cfg["flags"]["weights"]["too_new"]


def plain_http(cfg):
    cfg["sources"]["fdic"] = "http://api.fdic.gov/banks/institutions"


def late_valid(cfg):
    cfg["forgive"]["valid_start"] = cfg["program"]["round3"][0]


def bad_memory(cfg):
    cfg["run"]["memory_limit"] = "lots"


def no_note(cfg):
    cfg["lenders"]["fintech"].append({"name": "Some Lender"})


@pytest.mark.parametrize(
    "change, message",
    [
        (drop_raw, "missing key 'raw'"),
        (text_threads, "threads must be int"),
        (swap_rounds, "date order"),
        (no_files, "must not be empty"),
        (lose_weight, "needs exactly these keys"),
        (plain_http, "https"),
        (late_valid, "valid_start"),
        (bad_memory, "memory_limit"),
        (no_note, "need a name, a note"),
    ],
)
def test_bad_config_stops(change, message):
    cfg = raw_config()
    change(cfg)
    with pytest.raises(config.ConfigError, match=message):
        config.validate(cfg)


def test_missing_config_file(tmp_path):
    with pytest.raises(config.ConfigError, match="not found"):
        config.load(tmp_path / "nope.toml")


def parts(addresses):
    cfg = raw_config()
    street, unit = data.address_parts(
        pa.array(addresses, type=pa.string()),
        cfg["normalize"]["suffixes"],
        cfg["normalize"]["units"],
    )
    return list(zip(street.to_pylist(), unit.to_pylist(), strict=True))


def test_address_suffixes_and_units():
    got = parts(
        [
            "123 Main Street, Suite #200",
            "4 N. Elm Avenue Apt 5B",
            "P.O. Box 12",
            "12 Oak Road Unit 3",
            "77 West Lake Drive",
        ]
    )
    assert got == [
        ("123 MAIN ST", "200"),
        ("4 N ELM AVE", "5B"),
        ("PO BOX 12", ""),
        ("12 OAK RD", "3"),
        ("77 W LAKE DR", ""),
    ]


def test_address_same_place_written_two_ways():
    a, b = parts(["500 North Broadway Ste. 10", "500 N BROADWAY SUITE 10"])
    assert a == b == ("500 N BROADWAY", "10")


def test_address_nulls_stay_null():
    assert parts([None]) == [(None, None)]


def test_clean_text():
    accented = "Caf" + chr(233) + " " + chr(209)
    got = data.clean_text(pa.array(["Jose's  Cafe, LLC", "A&B Corp.", accented]))
    assert got.to_pylist() == ["JOSES CAFE LLC", "A AND B CORP", "CAFE N"]


def test_lender_key():
    got = data.lender_key(
        pa.array(["JPMorgan Chase Bank, National Association", "The Huntington National Bank"])
    )
    assert got.to_pylist() == ["JPMORGAN CHASE BANK NA", "HUNTINGTON NATIONAL BANK"]


def test_county_key():
    drop = raw_config()["normalize"]["county_drop"]
    got = data.county_key(
        pa.array(["St. Louis County", "SAINT LOUIS", "Richmond city", "Juneau City and Borough"]),
        drop,
    )
    assert got.to_pylist() == ["STLOUIS", "STLOUIS", "RICHMONDCITY", "JUNEAU"]


def test_sector():
    got = data.sector(pa.array(["325510", "445110", "493110", "722511", None]))
    assert got.to_pylist() == ["31", "44", "48", "72", None]


BODY = bytes(range(256)) * 40


class Handler(http.server.BaseHTTPRequestHandler):
    size = len(BODY)

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", str(self.size))
        self.end_headers()

    def do_GET(self):
        start = 0
        if self.headers.get("Range"):
            start = int(self.headers["Range"].split("=")[1].split("-")[0])
        chunk = BODY[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/file.csv"
    httpd.shutdown()


def test_download_then_skip(server, tmp_path):
    dest = tmp_path / "file.csv"
    assert fetch.download(server, dest, retries=1, timeout=5) == "downloaded"
    assert dest.read_bytes() == BODY
    assert fetch.download(server, dest, retries=1, timeout=5) == "skipped"


def test_download_resumes_part_file(server, tmp_path):
    dest = tmp_path / "file.csv"
    (tmp_path / "file.csv.part").write_bytes(BODY[:3000])
    assert fetch.download(server, dest, retries=1, timeout=5) == "downloaded"
    assert dest.read_bytes() == BODY
    assert not (tmp_path / "file.csv.part").exists()


def test_download_size_mismatch_fails(server, tmp_path, monkeypatch):
    monkeypatch.setattr(Handler, "size", len(BODY) + 10)
    with pytest.raises(RuntimeError, match="could not download"):
        fetch.download(server, tmp_path / "file.csv", retries=2, timeout=5, wait=0)
