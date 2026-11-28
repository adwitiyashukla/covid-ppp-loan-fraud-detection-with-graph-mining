import json

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import dates as mdates
from matplotlib import ticker as mticker
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle

TYPES = [
    "bank",
    "fintech",
    "fintech partner bank",
    "credit union",
    "community lender",
    "other non-bank",
]
COLORS = dict(
    zip(TYPES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"], strict=True)
)
INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
FLAGS = {
    "pay_per_job": "Pay per job too high",
    "one_person_max": "One-person max (weak)",
    "shared_address": "Shared address",
    "duplicate_borrower": "Duplicate borrower",
    "too_new": "Too new for a large loan",
    "county_excess": "Too many loans for the county",
    "cap_hugging": "Exactly at the cap",
    "any_flag": "Any red flag",
}
FEATURES = {
    "lender_type": "lender type",
    "log_per_job": "loan per job",
    "naics3": "industry",
    "business_type": "business type",
    "business_age": "business age",
    "rural": "rural",
    "county_minority": "county minority share",
    "lmi": "LMI area",
    "state": "state",
    "county_income": "county income",
    "log_jobs": "jobs",
    "log_amount": "loan size",
    "sector": "sector",
    "county_poverty": "county poverty",
    "hubzone": "HUBZone",
    "franchise": "franchise",
    "nonprofit": "nonprofit",
}
SECTORS = {
    "11": "Agriculture",
    "21": "Mining",
    "22": "Utilities",
    "23": "Construction",
    "31": "Manufacturing",
    "42": "Wholesale trade",
    "44": "Retail trade",
    "48": "Transportation",
    "51": "Information",
    "52": "Finance and insurance",
    "53": "Real estate",
    "54": "Professional services",
    "55": "Management of companies",
    "56": "Administrative services",
    "61": "Education",
    "62": "Health care",
    "71": "Arts and recreation",
    "72": "Food and lodging",
    "81": "Other services",
    "92": "Public administration",
    "99": "Unclassified",
}
TILES = {
    "AK": (0, 0),
    "ME": (0, 10),
    "WI": (1, 5),
    "VT": (1, 9),
    "NH": (1, 10),
    "WA": (2, 0),
    "ID": (2, 1),
    "MT": (2, 2),
    "ND": (2, 3),
    "MN": (2, 4),
    "IL": (2, 5),
    "MI": (2, 6),
    "NY": (2, 8),
    "MA": (2, 9),
    "OR": (3, 0),
    "NV": (3, 1),
    "WY": (3, 2),
    "SD": (3, 3),
    "IA": (3, 4),
    "IN": (3, 5),
    "OH": (3, 6),
    "PA": (3, 7),
    "NJ": (3, 8),
    "CT": (3, 9),
    "RI": (3, 10),
    "CA": (4, 0),
    "UT": (4, 1),
    "CO": (4, 2),
    "NE": (4, 3),
    "MO": (4, 4),
    "KY": (4, 5),
    "WV": (4, 6),
    "VA": (4, 7),
    "MD": (4, 8),
    "DE": (4, 9),
    "AZ": (5, 1),
    "NM": (5, 2),
    "KS": (5, 3),
    "AR": (5, 4),
    "TN": (5, 5),
    "NC": (5, 6),
    "SC": (5, 7),
    "DC": (5, 8),
    "OK": (6, 3),
    "LA": (6, 4),
    "MS": (6, 5),
    "AL": (6, 6),
    "GA": (6, 7),
    "HI": (7, 0),
    "TX": (7, 3),
    "FL": (7, 8),
    "PR": (7, 10),
}


def setup():
    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.color": INK,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": SOFT,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 10,
            "axes.titlelocation": "left",
            "axes.titlecolor": INK,
            "xtick.color": SOFT,
            "ytick.color": SOFT,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def title(fig, text, sub=None):
    fig.text(0.012, 0.975, text, fontsize=12.5, color=INK, ha="left", va="top", fontweight="bold")
    if sub:
        fig.text(0.012, 0.925, sub, fontsize=9, color=SOFT, ha="left", va="top")


def save(fig, path):
    fig.savefig(path, dpi=150, facecolor="white", metadata={"Software": None})


def hbars(ax, labels, values, colors, fmt):
    y = np.arange(len(labels))[::-1]
    top = max(values) if len(values) else 1
    ax.set_xlim(0, top * 1.3)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    fig = ax.figure
    box = ax.get_position()
    x_per_in = top * 1.3 / (box.width * fig.get_figwidth())
    y_per_in = (len(labels) + 0.4) / (box.height * fig.get_figheight())
    height = min(0.6, 22 / 150 * y_per_in)
    radius = 4 / 150 * x_per_in
    for yi, v, c in zip(y, values, colors, strict=True):
        r = min(radius, v / 2)
        if v > 0:
            ax.add_patch(
                FancyBboxPatch(
                    (0, yi - height / 2),
                    v,
                    height,
                    lw=0,
                    color=c,
                    boxstyle=f"round,pad=0,rounding_size={r}",
                    mutation_aspect=y_per_in / x_per_in,
                )
            )
            ax.add_patch(Rectangle((0, yi - height / 2), min(v, 2 * r), height, lw=0, color=c))
        ax.text(
            v + top * 0.02,
            yi,
            fmt(v),
            va="center",
            ha="left",
            fontsize=8,
            color=INK,
            bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none"},
        )
    ax.set_yticks(y, labels)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def pct(v):
    return f"{v * 100:.1f}%"


def type_order(df):
    return [t for t in TYPES if t in set(df["lender_type"])]


def round_panels(fig, cfg, gs_top=0.82):
    p = cfg["program"]
    axes = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=0.07, right=0.985, top=gs_top, bottom=0.14, wspace=0.05)
    spans = [
        (
            pd.Timestamp(p["round1"][0]) - pd.Timedelta(days=4),
            pd.Timestamp(p["round2"][1]) + pd.Timedelta(days=4),
        ),
        (pd.Timestamp(p["round3"][0]) - pd.Timedelta(days=4), pd.Timestamp(p["last_date"])),
    ]
    for ax, (a, b) in zip(axes, spans, strict=True):
        ax.set_xlim(a, b)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    axes[1].spines["left"].set_visible(False)
    axes[1].tick_params(axis="y", length=0)
    for name, ax in [("round1", axes[0]), ("round2", axes[0]), ("round3", axes[1])]:
        start = pd.Timestamp(p[name][0])
        ax.axvline(start, color=AXIS, lw=0.6, zorder=0)
        ax.text(
            start + pd.Timedelta(days=1),
            1.0,
            f"round {name[-1]}",
            transform=ax.get_xaxis_transform(),
            fontsize=8,
            color=SOFT,
            va="bottom",
        )
    return axes


def hero(res, out, cfg):
    daily = pd.read_csv(res / "daily.csv", parse_dates=["date_approved"])
    daily["week"] = daily["date_approved"] - pd.to_timedelta(daily["date_approved"].dt.weekday, "D")
    weekly = daily.pivot_table(
        index="week", columns="lender_type", values="loans", aggfunc="sum"
    ).fillna(0)
    order = [t for t in TYPES if t in weekly.columns]
    fig = Figure(figsize=(9, 4.6))
    title(
        fig,
        "PPP loans approved each week, by lender type",
        "Banks made most 2020 loans. From April 2021, fintech lenders made most new loans.",
    )
    axes = round_panels(fig, cfg, gs_top=0.76)
    for ax, part in [
        (axes[0], weekly[weekly.index.year == 2020]),
        (axes[1], weekly[weekly.index.year == 2021]),
    ]:
        bottom = np.zeros(len(part))
        x = part.index + pd.Timedelta(days=3)
        for t in order:
            ax.bar(
                x,
                part[t] / 1000,
                width=5.2,
                bottom=bottom,
                color=COLORS[t],
                lw=0.8,
                edgecolor="white",
                label=t,
            )
            bottom += part[t].to_numpy() / 1000
        ax.tick_params(axis="x", labelsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    axes[0].set_ylabel("loans per week, thousands")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.06, 0.885),
        ncol=6,
        handlelength=1,
        handleheight=0.8,
        columnspacing=1.2,
    )
    save(fig, out / "hero.png")


def reach(res, out):
    df = pd.read_csv(res / "reach.csv")
    order = type_order(df)
    df = df.set_index("lender_type").loc[order]
    panels = [
        ("median_amount", "Median loan", lambda v: f"${v:,.0f}"),
        ("share_one_person", "One-person businesses", pct),
        ("share_lmi", "Loans in LMI areas", pct),
        ("mean_county_minority_share", "County minority share", pct),
    ]
    fig = Figure(figsize=(10, 3.6))
    axes = fig.subplots(1, 4, sharey=True)
    fig.subplots_adjust(left=0.15, right=0.975, top=0.74, bottom=0.08, wspace=0.25)
    title(
        fig,
        "Who each lender type lent to",
        "Fintech loans were smaller and went more often to one-person businesses "
        "and to poorer, more diverse places.",
    )
    for ax, (col, name, fmt) in zip(axes, panels, strict=True):
        hbars(ax, order, df[col].to_numpy(), [COLORS[t] for t in order], fmt)
        ax.set_title(name, fontsize=9)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    save(fig, out / "reach.png")


def timing(res, out, cfg):
    rounds = pd.read_csv(res / "rounds.csv")
    daily = pd.read_csv(res / "daily.csv", parse_dates=["date_approved"])
    daily["week"] = daily["date_approved"] - pd.to_timedelta(daily["date_approved"].dt.weekday, "D")
    w = daily.pivot_table(
        index="week", columns="lender_type", values="loans", aggfunc="sum"
    ).fillna(0)
    share = w.div(w.sum(axis=1), axis=0)
    share = share[w.sum(axis=1) >= 1000]
    fig = Figure(figsize=(9, 4.4))
    r = rounds.pivot_table(index="round", columns="lender_type", values="loan_share")
    fin = r.get("fintech", 0) + r.get("fintech partner bank", 0)
    title(
        fig,
        "Share of each week's loans made by each lender type",
        "Fintech lenders and their partner banks made "
        + ", ".join(f"{v * 100:.0f}%" for v in fin.to_numpy())
        + " of loans in rounds 1, 2 and 3.",
    )
    axes = round_panels(fig, cfg, gs_top=0.76)
    for t in ["bank", "fintech", "fintech partner bank"]:
        if t not in share.columns:
            continue
        for ax, part in [
            (axes[0], share[share.index.year == 2020]),
            (axes[1], share[share.index.year == 2021]),
        ]:
            ax.plot(
                part.index + pd.Timedelta(days=3),
                part[t],
                color=COLORS[t],
                lw=1.6,
                solid_capstyle="round",
                label=t if ax is axes[0] else None,
            )
    axes[0].set_ylim(0, 1.02)
    axes[0].yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        ax.tick_params(axis="x", labelsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.06, 0.885), ncol=3)
    save(fig, out / "timing.png")


def flags_by_type(res, out):
    df = pd.read_csv(res / "flags_by_type.csv")
    order = type_order(df)
    df = df.set_index("lender_type").loc[order]
    names = [
        "any_flag",
        "shared_address",
        "duplicate_borrower",
        "county_excess",
        "pay_per_job",
        "too_new",
        "cap_hugging",
        "one_person_max",
    ]
    fig = Figure(figsize=(10, 5.4))
    axes = fig.subplots(2, 4, sharey=True)
    fig.subplots_adjust(left=0.15, right=0.975, top=0.83, bottom=0.04, wspace=0.28, hspace=0.35)
    title(
        fig,
        "Red flag rates by lender type",
        "Share of each type's loans that carry the flag. A red flag is a pattern worth a "
        "closer look, not proof of fraud.",
    )
    for ax, name in zip(axes.flat, names, strict=True):
        hbars(ax, order, df[name].to_numpy(), [COLORS[t] for t in order], pct)
        ax.set_title(FLAGS[name], fontsize=9)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    save(fig, out / "flags.png")


def states(res, out):
    df = pd.read_csv(res / "flags_by_state.csv").set_index("state")
    rate = df["any_flag"]
    known = rate[rate.index.isin(TILES)]
    edges = np.quantile(known, np.linspace(0, 1, 6))
    steps = [BLUES[0], BLUES[2], BLUES[3], BLUES[5], BLUES[6]]
    fig = Figure(figsize=(8, 5.2))
    ax = fig.subplots()
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.12)
    title(
        fig,
        "Share of loans with any red flag, by state",
        "Each tile is a state, placed roughly where it sits on the map.",
    )
    for st, (row, col) in TILES.items():
        if st not in known.index:
            ax.add_patch(
                FancyBboxPatch(
                    (col, -row),
                    0.9,
                    0.9,
                    boxstyle="round,pad=0,rounding_size=0.08",
                    color=GRID,
                    lw=0,
                )
            )
            ax.text(col + 0.45, -row + 0.45, st, ha="center", va="center", fontsize=8, color=SOFT)
            continue
        k = min(int(np.searchsorted(edges, known[st], side="right")) - 1, 4)
        color = steps[max(k, 0)]
        ax.add_patch(
            FancyBboxPatch(
                (col, -row), 0.9, 0.9, boxstyle="round,pad=0,rounding_size=0.08", color=color, lw=0
            )
        )
        ink = "white" if k >= 2 else INK
        ax.text(
            col + 0.45,
            -row + 0.56,
            st,
            ha="center",
            va="center",
            fontsize=8.5,
            color=ink,
            fontweight="bold",
        )
        ax.text(
            col + 0.45,
            -row + 0.27,
            f"{known[st] * 100:.1f}",
            ha="center",
            va="center",
            fontsize=7,
            color=ink,
        )
    ax.set_xlim(-0.2, 11.2)
    ax.set_ylim(-7.2, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    for i in range(5):
        x = 2.2 + i * 1.5
        ax.add_patch(Rectangle((x, -8.0), 1.4, 0.28, color=steps[i], lw=0, clip_on=False))
        ax.text(
            x + 0.7,
            -8.2,
            f"{edges[i] * 100:.1f} to {edges[i + 1] * 100:.1f}%",
            ha="center",
            va="top",
            fontsize=7.5,
            color=SOFT,
        )
    save(fig, out / "states.png")


def sectors(res, out, min_loans):
    df = pd.read_csv(res / "flags_by_sector.csv", dtype={"sector": str})
    df = df[df["sector"].astype(str).isin(SECTORS) & (df["loans"] >= min_loans)]
    df = df.sort_values("any_flag", ascending=False).head(14)
    labels = [SECTORS[str(s)] for s in df["sector"]]
    fig = Figure(figsize=(7.5, 4.6))
    ax = fig.subplots()
    fig.subplots_adjust(left=0.27, right=0.97, top=0.84, bottom=0.04)
    title(
        fig,
        "Share of loans with any red flag, by industry",
        "The 14 industries with the highest rate, two digit NAICS sectors.",
    )
    hbars(ax, labels, df["any_flag"].to_numpy(), [COLORS["bank"]] * len(df), pct)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    save(fig, out / "sectors.png")


def clusters(res, out):
    sizes = pd.read_csv(res / "graph_sizes.csv")
    by_type = pd.read_csv(res / "graph_by_type.csv")
    order = type_order(by_type)
    by_type = by_type.set_index("lender_type").loc[order]
    fig = Figure(figsize=(10, 3.8))
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(left=0.07, right=0.985, top=0.76, bottom=0.14, wspace=0.42)
    title(
        fig,
        "Loans linked by a shared address or a shared name",
        "Clusters are connected loans. Size counts distinct borrowers in a cluster.",
    )
    x = np.arange(len(sizes))
    axes[0].bar(x, sizes["loans"], width=0.3, color=COLORS["bank"], lw=0)
    axes[0].set_yscale("log")
    axes[0].set_xticks(x, sizes["bucket"])
    axes[0].set_xlabel("borrowers in the cluster")
    axes[0].set_ylabel("loans, log scale")
    axes[0].yaxis.grid(True)
    axes[0].set_axisbelow(True)
    axes[0].set_title("Loans by cluster size", fontsize=9)
    hbars(axes[1], order, by_type["share_in_big"].to_numpy(), [COLORS[t] for t in order], pct)
    axes[1].set_title("Share of loans in clusters of 10 or more borrowers", fontsize=9)
    axes[1].set_xticks([])
    axes[1].spines["bottom"].set_visible(False)
    save(fig, out / "clusters.png")


def fintech_test(res, out):
    models = pd.read_csv(res / "fintech_models.csv")
    logit = pd.read_csv(res / "fintech_logit.csv")
    drops = pd.read_csv(res / "fintech_drop_one.csv")
    specs = ["no controls", "some controls", "all controls"]
    fig = Figure(figsize=(10, 4.2))
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1]})
    fig.subplots_adjust(left=0.07, right=0.985, top=0.7, bottom=0.17, wspace=0.85)
    title(
        fig,
        "Are fintech loans more likely to carry a red flag than bank loans?",
        "Difference in the chance of any red flag versus banks, in percentage points, "
        "with 95% intervals.",
    )
    ax = axes[0]
    labels = [*specs, "logit"]
    for j, (term, color) in enumerate(
        [("fintech", COLORS["fintech"]), ("fintech partner bank", COLORS["fintech partner bank"])]
    ):
        rows = [models[(models["spec"] == s) & (models["term"] == term)].iloc[0] for s in specs]
        lg = logit[logit["term"] == term].iloc[0]
        coef = [r["coef"] for r in rows] + [lg["marginal_effect"]]
        se = [r["se"] for r in rows] + [lg["marginal_effect_se"]]
        x = np.arange(len(labels)) + (j - 0.5) * 0.22
        ax.errorbar(
            x,
            np.array(coef) * 100,
            yerr=1.96 * np.array(se) * 100,
            fmt="o",
            ms=5,
            color=color,
            ecolor=color,
            elinewidth=1.4,
            capsize=0,
            label=term,
            markeredgecolor="white",
            markeredgewidth=1,
        )
    ax.axhline(0, color=AXIS, lw=0.6)
    ax.set_xticks(np.arange(len(labels)), ["none", "some", "all", "logit"])
    ax.set_xlabel("controls")
    ax.set_ylabel("percentage points")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.06, 0.875), ncol=2)
    ax.set_title("Fintech gap with more and more controls", fontsize=9)
    names = [d if len(d) <= 36 else d[:35].rstrip(" ,.") + "..." for d in drops["dropped"]]
    hbars(
        axes[1],
        names,
        drops["coef"].to_numpy() * 100,
        [COLORS["fintech"]] * len(drops),
        lambda v: f"{v:.2f}",
    )
    full = models[(models["spec"] == "all controls") & (models["term"] == "fintech")]["coef"].iloc[
        0
    ]
    axes[1].axvline(full * 100, color=SOFT, lw=0.8)
    axes[1].set_title("Gap after dropping each big fintech lender", fontsize=9)
    axes[1].set_xlabel("percentage points, gray line is the gap with everyone")
    save(fig, out / "fintech_test.png")


def forgiveness(res, out):
    cal = pd.read_csv(res / "forgive_calibration.csv")
    fair = pd.read_csv(res / "forgive_fairness.csv")
    contrib = pd.read_csv(res / "forgive_contrib.csv").head(8)
    report = json.loads((res / "forgive.json").read_text())
    t = report["test"]["lightgbm"]
    fig = Figure(figsize=(11, 3.9))
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 1.15]})
    fig.subplots_adjust(left=0.06, right=0.985, top=0.74, bottom=0.17, wspace=0.55)
    title(
        fig,
        "Predicting at approval which loans would not be fully forgiven",
        f"Trained on 2020 loans, tested on 2021 loans. Test ROC AUC {t['roc_auc']:.3f}, "
        f"PR AUC {t['pr_auc']:.3f}, base rate {t['base_rate'] * 100:.1f}%.",
    )
    ax = axes[0]
    top = max(cal["predicted"].max(), cal["observed"].max()) * 1.08
    ax.plot([0, top], [0, top], color=AXIS, lw=0.8)
    ax.plot(
        cal["predicted"],
        cal["observed"],
        color=COLORS["bank"],
        lw=1.6,
        marker="o",
        ms=5,
        markeredgecolor="white",
    )
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("predicted rate in each tenth")
    ax.set_ylabel("observed rate")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.set_title("Calibration on 2021 loans", fontsize=9)
    ax = axes[1]
    ys = np.arange(len(fair))[::-1]
    ax.scatter(fair["roc_auc"], ys, s=40, color=COLORS["bank"], edgecolor="white", lw=1, zorder=3)
    for y, v in zip(ys, fair["roc_auc"], strict=True):
        ax.text(v, y + 0.28, f"{v:.3f}", ha="center", fontsize=8, color=INK)
    lo, hi = fair["roc_auc"].min(), fair["roc_auc"].max()
    ax.set_xlim(lo - 0.04, hi + 0.04)
    ax.set_ylim(-0.6, len(fair) - 0.2)
    ax.set_yticks(ys, [f"Q{int(q)}" for q in fair["income_quintile"]])
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("ROC AUC on 2021 loans")
    ax.set_title("By county income, Q1 poorest", fontsize=9)
    hbars(
        axes[2],
        [FEATURES.get(f, f) for f in contrib["feature"]],
        contrib["mean_abs_contribution"].to_numpy(),
        [COLORS["bank"]] * len(contrib),
        lambda v: f"{v:.2f}",
    )
    axes[2].set_title("Average size of each feature's push", fontsize=9)
    axes[2].set_xticks([])
    axes[2].spines["bottom"].set_visible(False)
    save(fig, out / "forgiveness.png")


def anomaly(res, out):
    lift = pd.read_csv(res / "anomaly_lift.csv")
    lift = lift[lift["target"] == "not_forgiven"]
    fig = Figure(figsize=(7, 3.8))
    ax = fig.subplots()
    fig.subplots_adjust(left=0.1, right=0.97, top=0.7, bottom=0.12)
    title(
        fig,
        "Do the top scored loans end up not fully forgiven more often?",
        "Lift is the rate in the top slice divided by the overall rate. 1 means no better "
        "than random.",
    )
    shares = sorted(lift["share"].unique())
    x = np.arange(len(shares))
    for j, (name, label, color) in enumerate(
        [
            ("iforest", "Isolation Forest", COLORS["bank"]),
            ("weighted_flags", "weighted red flags", COLORS["fintech"]),
        ]
    ):
        part = lift[lift["score"] == name].set_index("share").loc[shares]
        bars = ax.bar(
            x + (j - 0.5) * 0.11, part["lift"], width=0.09, color=color, lw=0, label=label
        )
        for b, v in zip(bars, part["lift"], strict=True):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 0.04,
                f"{v:.2f}",
                ha="center",
                fontsize=8,
                color=INK,
            )
    ax.axhline(1, color=SOFT, lw=0.8)
    ax.set_xticks(x, [f"top {s * 100:.0f}%" for s in shares])
    ax.set_ylabel("lift")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2)
    save(fig, out / "anomaly.png")


def run(cfg):
    setup()
    res, out = cfg["dirs"]["results"], cfg["dirs"]["charts"]
    out.mkdir(parents=True, exist_ok=True)
    hero(res, out, cfg)
    reach(res, out)
    timing(res, out, cfg)
    flags_by_type(res, out)
    states(res, out)
    sectors(res, out, cfg["fintech"]["lender_min_loans"])
    clusters(res, out)
    fintech_test(res, out)
    forgiveness(res, out)
    anomaly(res, out)
    print(f"  wrote {len(list(out.glob('*.png')))} charts to {out.name}", flush=True)
