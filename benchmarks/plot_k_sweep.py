"""Plot the LiveJournal hop-limit sweep as light and dark SVGs for the docs.

One column per anchor set. The top panel is query time on a log scale, as the
median over many warm runs: spiderpandas ``has_within`` with its interquartile
range as a band, and the faster of igraph's two routes and scipy's
depth-limited Dijkstra with theirs as bars. A route that passed the run's
cutoff ends in a hollow marker at the cutoff. Each column's label is the ratio
of medians at the deepest k where a competitor finished, with the range the
quartiles allow. The bottom panel is the number of the 1,000 candidates with
an anchor within k hops.

Reads ``benchmarks/results/k_sweep_livejournal_competitors_all_k.csv`` (from
``bench_k_sweep.py --libraries igraph scipy``); writes
``docs/img/k_sweep_livejournal.svg`` and ``docs/img/k_sweep_livejournal_dark.svg``.
Standard library only.

Usage::

    python benchmarks/plot_k_sweep.py
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "benchmarks/results/k_sweep_livejournal_competitors_all_k.csv"
OUT = ROOT / "docs/img"

ANCHOR_SETS = {
    "uniform 0.1%": "4,847 anchors, uniform",
    "clustered 0.1%": "4,847 anchors, clustered",
    "10 users": "10 anchors",
}
LIBRARIES = ["spiderpandas", "igraph", "scipy"]
LIBRARY_LABELS = {
    "spiderpandas": "spiderpandas has_within",
    "igraph": "igraph, faster of per-candidate and per-anchor",
    "scipy": "scipy depth-limited Dijkstra",
}
THEMES = {
    "light": {
        "surface": "#fcfcfb",
        "primary": "#0b0b0b",
        "secondary": "#52514e",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "axis": "#c3c2b7",
        "series": ["#2a78d6", "#eb6834", "#1baf7a"],
    },
    "dark": {
        "surface": "#1a1a19",
        "primary": "#f0efec",
        "secondary": "#c3c2b7",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "axis": "#383835",
        "series": ["#3987e5", "#d95926", "#199e70"],
    },
}

WIDTH, HEIGHT = 960, 620
MARGIN = 24
COL_LEFT, COL_WIDTH, COL_GAP = 84, 254, 36
TIME_TOP, TIME_BOTTOM = 168, 408
EXP_TOP, EXP_BOTTOM = 468, 548
KS = range(1, 9)
LOG_MIN, LOG_MAX = 0, 5  # 1 ms to 100 s
TICKS = ["1 ms", "10 ms", "100 ms", "1 s", "10 s", "100 s"]


def load():
    """Per anchor set and library, a map from k to the best measurement or a timeout."""
    points: dict[str, dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    exposed: dict[str, dict[int, int]] = defaultdict(dict)
    with open(DATA) as f:
        for row in csv.DictReader(f):
            if row["route"] == "spiderpandas prepared":
                continue
            anchors, k = row["anchors"], int(row["k"])
            library = row["route"].split()[0]
            exposed[anchors][k] = int(row["exposed"])
            if row["timed_out"] == "True":
                point = {"timed_out": True, "median": float(row["seconds"]), "route": row["route"]}
            else:
                point = {
                    "timed_out": False,
                    "median": float(row["seconds"]),
                    "p25": float(row["p25_s"]),
                    "p75": float(row["p75_s"]),
                    "runs": int(row["runs"]),
                    "route": row["route"],
                }
            # igraph has two routes: keep the faster finished one, else the timeout.
            current = points[anchors][library].get(k)
            if (
                current is None
                or (current["timed_out"] and not point["timed_out"])
                or (
                    not point["timed_out"]
                    and not current["timed_out"]
                    and point["median"] < current["median"]
                )
            ):
                points[anchors][library][k] = point
    return points, exposed


def text(x0, y0, s, fill, size=12, anchor="start", weight=400):
    return (
        f'<text x="{x0:.1f}" y="{y0:.1f}" fill="{fill}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>'
    )


def hline(x0, x1, y0, stroke):
    return (
        f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y0:.1f}" '
        f'stroke="{stroke}" stroke-width="1"/>'
    )


def dot(px, py, color, surface, tip, hollow=False):
    # A hollow dot is ringed in its color; a filled one in the surface color.
    fill, ring = (surface, color) if hollow else (color, surface)
    return (
        f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{fill}" stroke="{ring}" '
        f'stroke-width="2"><title>{escape(tip)}</title></circle>'
    )


def polyline(points, color):
    path = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
    return (
        f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )


def y_time(seconds: float) -> float:
    frac = (math.log10(seconds * 1e3) - LOG_MIN) / (LOG_MAX - LOG_MIN)
    return TIME_BOTTOM - frac * (TIME_BOTTOM - TIME_TOP)


def y_exposed(n: int) -> float:
    return EXP_BOTTOM - n / 1000 * (EXP_BOTTOM - EXP_TOP)


def ms(seconds: float) -> str:
    return f"{seconds * 1e3:,.1f} ms" if seconds < 1 else f"{seconds:,.2f} s"


def render(t: dict, points, exposed) -> str:
    title = "LiveJournal: spiderpandas stays flat in k while the alternatives climb"
    subtitle = (
        "1,000 random candidates; 4.8M users, 68.5M edges; single-threaded; "
        "median of repeated runs, with the interquartile range"
    )
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
        f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="system-ui, -apple-system, '
        '&quot;Segoe UI&quot;, sans-serif" role="img" '
        'aria-label="LiveJournal: query time and exposure by hop limit k, three anchor sets">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" rx="8" fill="{t["surface"]}"/>',
        text(MARGIN, 36, title, t["primary"], 17, weight=600),
        text(MARGIN, 58, subtitle, t["secondary"], 13),
    ]
    lx = MARGIN
    for i, library in enumerate(LIBRARIES):
        color = t["series"][i]
        out.append(
            f'<line x1="{lx}" y1="84" x2="{lx + 18}" y2="84" stroke="{color}" '
            'stroke-width="2" stroke-linecap="round"/>'
        )
        out.append(f'<circle cx="{lx + 9}" cy="84" r="3.5" fill="{color}"/>')
        out.append(text(lx + 24, 88, LIBRARY_LABELS[library], t["secondary"], 12))
        lx += 44 + 6.6 * len(LIBRARY_LABELS[library])

    for c, (anchors, heading) in enumerate(ANCHOR_SETS.items()):
        left = COL_LEFT + c * (COL_WIDTH + COL_GAP)
        right = left + COL_WIDTH

        def x(k: float, left=left) -> float:
            return left + (k - 1) / 7 * COL_WIDTH

        out.append(text(left, 128, heading, t["primary"], 13, weight=600))
        if c == 0:
            out.append(text(MARGIN, TIME_TOP - 18, "Query time (log scale)", t["secondary"], 12))
            label = "Candidates with an anchor within k hops"
            out.append(text(MARGIN, EXP_TOP - 14, label, t["secondary"], 12))
        for p, tick in zip(range(LOG_MIN, LOG_MAX + 1), TICKS, strict=True):
            yy = y_time(10**p / 1e3)
            out.append(hline(left, right, yy, t["grid"] if p else t["axis"]))
            if c == 0:
                out.append(text(left - 8, yy + 4, tick, t["muted"], 11, "end"))
        for n in (0, 500, 1000):
            out.append(hline(left, right, y_exposed(n), t["grid"] if n else t["axis"]))
            if c == 0:
                out.append(text(left - 8, y_exposed(n) + 4, f"{n:,}", t["muted"], 11, "end"))
        for k in KS:
            out.append(text(x(k), TIME_BOTTOM + 16, str(k), t["muted"], 11, "middle"))
            out.append(text(x(k), EXP_BOTTOM + 16, str(k), t["muted"], 11, "middle"))
        mid = (left + right) / 2
        out.append(text(mid, EXP_BOTTOM + 36, "Hop limit k", t["secondary"], 12, "middle"))

        ours = points[anchors]["spiderpandas"]
        # spiderpandas' interquartile band, a wash under its line.
        upper = [(x(k), y_time(ours[k]["p75"])) for k in KS]
        lower = [(x(k), y_time(ours[k]["p25"])) for k in reversed(KS)]
        band = " ".join(f"{px:.1f},{py:.1f}" for px, py in upper + lower)
        out.append(f'<polygon points="{band}" fill="{t["series"][0]}" fill-opacity="0.14"/>')

        # Competitors: finished medians joined by a line, quartile bars, timeouts hollow.
        for i, library in ((1, "igraph"), (2, "scipy")):
            color = t["series"][i]
            pts = points[anchors][library]
            line = [(x(k), y_time(pts[k]["median"])) for k in sorted(pts)]
            out.append(polyline(line, color))
            for k in sorted(pts):
                p = pts[k]
                if p["timed_out"]:
                    out.append(
                        dot(
                            x(k),
                            y_time(p["median"]),
                            color,
                            t["surface"],
                            f"{p['route']}, k = {k}: passed {p['median']:.0f} s",
                            hollow=True,
                        )
                    )
                    out.append(
                        text(
                            x(k),
                            y_time(p["median"]) - 10,
                            f"> {p['median']:.0f} s",
                            t["secondary"],
                            11,
                            "middle",
                        )
                    )
                    continue
                y25, y75 = y_time(p["p25"]), y_time(p["p75"])
                out.append(
                    f'<line x1="{x(k):.1f}" y1="{y25:.1f}" x2="{x(k):.1f}" y2="{y75:.1f}" '
                    f'stroke="{color}" stroke-width="1.5"/>'
                )
                tip = (
                    f"{p['route']}, k = {k}: median {ms(p['median'])} "
                    f"(IQR {ms(p['p25'])} to {ms(p['p75'])}, {p['runs']} runs)"
                )
                out.append(dot(x(k), y_time(p["median"]), color, t["surface"], tip))

        out.append(polyline([(x(k), y_time(ours[k]["median"])) for k in KS], t["series"][0]))
        for k in KS:
            p = ours[k]
            tip = (
                f"spiderpandas, k = {k}: median {ms(p['median'])} "
                f"(IQR {ms(p['p25'])} to {ms(p['p75'])}, {p['runs']} runs)"
            )
            out.append(dot(x(k), y_time(p["median"]), t["series"][0], t["surface"], tip))
        out.append(polyline([(x(k), y_exposed(exposed[anchors][k])) for k in KS], t["series"][0]))
        for k in KS:
            out.append(
                dot(
                    x(k),
                    y_exposed(exposed[anchors][k]),
                    t["series"][0],
                    t["surface"],
                    f"k = {k}: {exposed[anchors][k]} of 1,000 exposed",
                )
            )

        # One label per column: the ratio at the deepest k with a finished competitor.
        finished = [
            (k, points[anchors][lib][k])
            for lib in ("igraph", "scipy")
            for k in points[anchors][lib]
            if not points[anchors][lib][k]["timed_out"]
        ]
        deepest = max(k for k, _ in finished)
        k_label, rival = min(
            ((k, p) for k, p in finished if k == deepest), key=lambda kp: kp[1]["median"]
        )
        ratio = rival["median"] / ours[k_label]["median"]
        low = rival["p25"] / ours[k_label]["p75"]
        high = rival["p75"] / ours[k_label]["p25"]
        # In the empty band between spiderpandas and the rival, at their geometric midpoint.
        mid_y = (y_time(rival["median"]) + y_time(ours[k_label]["median"])) / 2
        right_x = x(k_label)
        out.append(
            text(
                right_x,
                mid_y - 2,
                f"{ratio:,.0f}× faster at k = {k_label}",
                t["primary"],
                12,
                "end",
                weight=600,
            )
        )
        out.append(
            text(
                right_x,
                mid_y + 14,
                f"quartile range {low:,.0f}–{high:,.0f}×",
                t["secondary"],
                11,
                "end",
            )
        )

    note = (
        "Ratios compare medians from the same run; the range pairs the quartiles. "
        "Data: benchmarks/results/k_sweep_livejournal_competitors_all_k.csv"
    )
    out.append(text(MARGIN, HEIGHT - 16, note, t["muted"], 11))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    points, exposed = load()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        suffix = "" if name == "light" else "_dark"
        path = OUT / f"k_sweep_livejournal{suffix}.svg"
        path.write_text(render(theme, points, exposed))
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
