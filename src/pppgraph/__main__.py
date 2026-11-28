import argparse
import json
import time

from pppgraph import (
    anomaly,
    charts,
    config,
    data,
    fetch,
    fintech,
    flags,
    forgive,
    graph,
    lenders,
)

STEPS = {
    "fetch": fetch.run,
    "build": data.run,
    "lenders": lenders.run,
    "flags": flags.run,
    "anomaly": anomaly.run,
    "graph": graph.run,
    "fintech": fintech.run,
    "forgive": forgive.run,
    "charts": charts.run,
}


def main():
    parser = argparse.ArgumentParser(prog="pppgraph")
    parser.add_argument("step", choices=[*STEPS, "all"])
    parser.add_argument("--config", default="config.toml")
    args = parser.parse_args()
    try:
        cfg = config.load(args.config)
    except config.ConfigError as e:
        raise SystemExit(f"config error: {e}") from None
    names = [s for s in STEPS if s != "fetch"] if args.step == "all" else [args.step]
    times = {}
    start = time.time()
    for name in names:
        t = time.time()
        print(f"== {name}", flush=True)
        STEPS[name](cfg)
        times[name] = round(time.time() - t, 1)
        print(f"== {name} done in {times[name]} s", flush=True)
    if args.step == "all":
        times["total_minutes"] = round((time.time() - start) / 60, 1)
        out = cfg["dirs"]["results"] / "runtime.json"
        out.write_text(json.dumps(times, indent=2))
        print(f"== all done in {times['total_minutes']} min", flush=True)


if __name__ == "__main__":
    main()
