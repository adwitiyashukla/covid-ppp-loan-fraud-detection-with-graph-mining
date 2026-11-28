import csv
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

AGENT = {"User-Agent": "pppgraph/0.1"}


def remote_size(url, timeout):
    req = urllib.request.Request(url, method="HEAD", headers=AGENT)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        size = r.headers.get("Content-Length")
    return int(size) if size else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest, retries=5, timeout=60, wait=2.0):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = remote_size(url, timeout)
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return "skipped"
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = dict(AGENT)
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                mode = "ab" if have and r.status == 206 else "wb"
                with open(part, mode) as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
            got = part.stat().st_size
            if size is not None and got != size:
                raise OSError(f"got {got} bytes, expected {size}")
            part.replace(dest)
            return "downloaded"
        except (OSError, urllib.error.URLError) as e:
            print(f"  try {attempt} of {retries} failed for {dest.name}: {e}", flush=True)
            if attempt < retries:
                time.sleep(wait * attempt)
    raise RuntimeError(f"could not download {url} after {retries} tries")


def fdic_institutions(base, page, dest, timeout):
    fields = ["CERT", "NAME", "STALP", "CITY", "ACTIVE"]
    rows, offset, total = [], 0, None
    while total is None or offset < total:
        url = f"{base}?fields={','.join(fields)}&limit={page}&offset={offset}&sort_by=CERT"
        req = urllib.request.Request(url, headers=AGENT)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.load(r)
        total = body["meta"]["total"]
        batch = [item["data"] for item in body["data"]]
        if not batch:
            break
        rows.extend(batch)
        offset += page
    if len(rows) != total:
        raise RuntimeError(f"FDIC gave {len(rows)} institutions, expected {total}")
    tmp = dest.with_name(dest.name + ".part")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest)
    return len(rows)


def targets(cfg):
    src = cfg["sources"]
    items = [(src["ppp_base"] + name, name) for name in [src["dictionary"], *src["ppp_files"]]]
    for key in ["cbp", "nonemployer", "saipe", "population", "counties", "ncua"]:
        items.append((src[key], src[key].rsplit("/", 1)[1]))
    return items


def run(cfg):
    src = cfg["sources"]
    raw = cfg["dirs"]["raw"]
    raw.mkdir(parents=True, exist_ok=True)
    log = []
    for url, name in targets(cfg):
        t = time.time()
        status = download(url, raw / name, src["retries"], src["timeout"])
        path = raw / name
        entry = {
            "file": name,
            "status": status,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        log.append(entry)
        print(f"  {name}: {status}, {entry['bytes']} bytes, {time.time() - t:.0f} s", flush=True)
    fdic = raw / "fdic_institutions.csv"
    if fdic.exists():
        status = "skipped"
    else:
        fdic_institutions(src["fdic"], src["fdic_page"], fdic, src["timeout"])
        status = "downloaded"
    log.append(
        {"file": fdic.name, "status": status, "bytes": fdic.stat().st_size, "sha256": sha256(fdic)}
    )
    print(f"  {fdic.name}: {status}", flush=True)
    results = cfg["dirs"]["results"]
    results.mkdir(parents=True, exist_ok=True)
    (results / "fetch_log.json").write_text(json.dumps(log, indent=2))
    total = sum(e["bytes"] for e in log)
    print(f"  {len(log)} files, {total / 1e9:.2f} GB", flush=True)
