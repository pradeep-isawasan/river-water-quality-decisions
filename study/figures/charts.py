"""Figures 2 to 6. Draw the publication charts from the full study results."""

from datetime import date
import io
import csv
import json
from collections import defaultdict
from xml.sax.saxutils import escape
from xml.etree import ElementTree as ET
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from lettering import typeface
from reportlab.lib.colors import HexColor
import pypdfium2 as pdfium

methods = ["history", "concentration", "priority", "equal", "fixed"]
setters = methods[:2]
titles = [
    None,  # Figure 1 has a separate workflow diagram.
    "Recurrence by basin",
    "Review allocation and ranking",
    "Daily and weekly decisions",
    "Transitions by sampling date",
    "Timing of reviews",
]
descriptions = [
    None,
    "Of visits following a sample within limits, 49 of 170 with a recent high and 16 of 295 after six samples within limits were transitions.",
    "With 120 reviews across two years, concentration forecasts flagged 37 transitions and recent history 34. When group counts were matched, both methods flagged 34 under the history allocation and 37 under the forecast allocation. Logistic regression flagged 33 and 36.",
    "Weekly forecast concordance exceeded history on the primary network. Under matched allocations, forecasts flagged between one fewer and two more transitions. History led on concordance for the additional rivers.",
    None,  # Figure 5 uses the date of the five-station cluster.
    "To reach the annual total, the rules had to select every remaining record for 3 of 28 reviews under recent history, 27 under forecasts and 28 under waiting. Forecasts and waiting used 24 reviews in the last round.",
]
WID = 432
heights = [None, 189, 312, 252, 171, 159]


def aggregate(results):
    """Read the source tables independently of the decision-level figure checks."""

    def load(key):
        with (results / key).open(encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))

    src = json.loads(
        (results / "capacity/checks/source_verification.json").read_text(encoding="utf-8")
    )
    assert src["passed"]
    summary = src["raw_summary"]
    net = ["primary", "transfer"]
    design = {k: sum(int(summary[n][k]) for n in net) for k in ["visits", "stations"]}
    for n in net:
        visits = load(n + "/tables/decisions.csv")
        years = set(v["year"] for v in visits)
        design[n] = [
            int(summary[n]["stations"]),
            len(visits) // len(years),
            sum(int(v["history"]) for v in visits) // len(years),
        ]
    # The returned dictionary uses figure numbers as keys. Each chart
    # receives only the values for that figure.
    rates = defaultdict(dict)
    for r in load("primary/recurrence/history_counts.csv"):
        if r["stratum"] in ("pooled", "basin") and r["history"] in ("recent", "six_within"):
            key = "Overall" if r["stratum"] == "pooled" else r["level"].title()
            rates[key][r["history"]] = [int(r["high"]), int(r["eligible"])]
    independent = {}
    for r in load("primary/tables/policy_summary.csv"):
        if r["period"] == "both" and r["scenario"] == "main" and r["policy"] in methods:
            independent[r["policy"]] = [
                int(r[k]) for k in ["transitions", "other_high", "all_high"]
            ]
    matched = defaultdict(dict)
    for r in load("primary/tables/matched.csv"):
        if r["scenario"] == "main" and r["period"] == "both" and r["schedule"] in setters:
            matched[r["schedule"]][r["ranking"]] = int(r["transitions"])
    calendar = defaultdict(dict)
    for r in load("calendar/tables/decision_calendar.csv"):
        calendar[r["network"]][r["calendar"]] = [
            round(100 * float(r["gap"]), 1),
            int(r["history_slots_delta"]),
            int(r["concentration_slots_delta"]),
        ]
    dates = defaultdict(dict)
    for r in load("transfer/tables/decisions.csv"):
        if r["new"] == "1":
            key = r["river"]
            vals = dates[key].setdefault(r["target_date"], [0] * 4)
            # Index the four outcomes as both, history only, forecast only or neither.
            vals[3 - 2 * int(r["history"]) - int(r["concentration"])] += 1
    timing = {k: [[0, 0] for i in range(6)] for k in setters + ["waiting"]}
    for r in load("capacity/tables/annual_by_round.csv"):
        if r["network"] == "transfer" and r["policy"] in timing:
            pair = timing[r["policy"]][int(r["round"]) - 1]
            pair[0] += int(r["reviews"])
            pair[1] += int(r["compulsory"])
    return {
        "1": design,
        "2": dict(rates),
        "3": {"independent": independent, "matched": dict(matched)},
        "4": dict(calendar),
        "5": dict(dates),
        "6": timing,
    }


def W(s, size, bold=False):
    """Measure the printed width of a label in points using the selected font."""
    return pdfmetrics.stringWidth(str(s), typeface(bold), size)


ink = "#17232B"
black = "#121D24"
mute = "#41535E"
axis = "#79858D"
rule = "#BDCAD0"
blue = "#0072B2"
orange = "#D55E00"
green = "#009E73"
grey = "#848484"
pal = dict(zip(methods, [blue, orange, green, green, grey]))
pal.update(
    {
        "waiting": "#595959",
        "both": ink,
        "neither": "#5C6670",
        "recent": "#604B8C",
        "six_within": "#364954",
    }
)


def num(v):
    """Keep up to four decimal places in an SVG drawing coordinate."""
    return str(round(v, 4))


class Art:
    """Send each primitive to the print canvas and its matching editable SVG."""

    def __init__(self, c, orgx, orgy, n):
        self.c = c
        self.x = orgx
        self.y = orgy
        self.boxes = []
        self.h = heights[n - 1]
        self.stuff = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WID}pt" height="{self.h}pt" viewBox="0 0 {WID} {self.h}">',
            f"<title>{escape(titles[n-1])}</title>",
            f"<desc>{escape(descriptions[n-1])}</desc>",
            f'<rect width="{WID}" height="{self.h}" fill="#ffffff"/>',
        ]

    @staticmethod
    def col(k):
        return HexColor(k)

    def text(self, x, y, s, z=9.3, bold=False, align="left", color=ink):
        s = str(s)
        c = self.c
        f = typeface(bold)
        w = W(s, z, bold)
        l = x - {"left": 0, "center": w / 2, "right": w}[align]
        self.box(l, y - 0.74 * z, l + w, y + 0.21 * z, s)
        c.setFillColor(self.col(color))
        c.setFont(f, z)
        c.drawString(self.x + l, self.y - y, s)
        self.stuff.append(
            f'<text x="{num(l)}" y="{num(y)}" font-size="{z}" font-family="Arial, Helvetica, sans-serif" font-weight="{700 if bold else 400}" fill="{color}">{escape(s)}</text>'
        )

    def box(self, x, y, u, v, s):
        assert x >= 0 and y >= 0 and u <= WID and v <= self.h, (s, x, y, u, v)
        for l, t, r, b, label in self.boxes:
            if min(r, u) - max(x, l) > 0 and min(b, v) - max(y, t) > 0:
                raise ValueError((label, s))
        self.boxes.append((x, y, u, v, s))

    def line(self, x, y, x1, y1, color=axis, wt=0.67):
        self.c.setStrokeColor(self.col(color))
        self.c.setLineWidth(wt)
        self.c.line(self.x + x, self.y - y, self.x + x1, self.y - y1)
        self.stuff.append(
            f'<line x1="{num(x)}" y1="{num(y)}" x2="{num(x1)}" y2="{num(y1)}" stroke="{color}" stroke-width="{wt}"/>'
        )

    def mark(self, k, x, y, r=3.15):
        c = self.c
        edge = pal[k]
        fill = edge if k not in ("equal", "six_within") else "#ffffff"
        sw = 1.17 if k in ("equal", "six_within") else 0.5
        c.setFillColor(self.col(fill))
        c.setStrokeColor(self.col(edge))
        c.setLineWidth(sw)
        c.setLineJoin(1)
        fmt = f'fill="{fill}" stroke="{edge}" stroke-width="{sw}" stroke-linejoin="round"'
        self.box(x - r, y - r, x + r, y + r, "marker " + k)
        if k in ("waiting", "neither"):
            if k == "waiting":
                self.line(x - r, y, x + r, y, edge, 1.6)
                self.line(x, y - r, x, y + r, edge, 1.6)
            else:
                self.line(x - r, y - r, x + r, y + r, edge, 1.2)
                self.line(x - r, y + r, x + r, y - r, edge, 1.2)
            return
        if k in ("history", "recent"):
            c.circle(self.x + x, self.y - y, r, stroke=1, fill=1)
            self.stuff.append(f'<circle cx="{num(x)}" cy="{num(y)}" r="{r}" {fmt}/>')
            return
        elif k in ("concentration", "six_within"):
            rel = [(-0.91, -0.91), (0.91, -0.91), (0.91, 0.91), (-0.91, 0.91)]
        elif k in ("fixed", "both"):
            rel = [(0, -1.19), (1.19, 0), (0, 1.19), (-1.19, 0)]
        else:
            rel = [(0, -1.25), (1.17, 0.94), (-1.17, 0.94)]
        pts = [(x + r * dx, y + r * dy) for dx, dy in rel]
        p = c.beginPath()
        for n, (u, v) in enumerate(pts):
            (p.moveTo if n == 0 else p.lineTo)(self.x + u, self.y - v)
        p.close()
        c.drawPath(p, stroke=1, fill=1)
        self.stuff.append(
            '<polygon points="'
            + " ".join(f"{num(x1)},{num(y1)}" for x1, y1 in pts)
            + '" '
            + fmt
            + "/>"
        )

    def start(self, name):
        self.stuff.append('<g id="' + name + '">')

    def end(self):
        self.stuff.append("</g>")

    def rect(self, x, y, w, h, fill, edge=None, sw=0.6):
        c = self.c
        c.setFillColor(self.col(fill))
        if edge:
            c.setStrokeColor(self.col(edge))
            c.setLineWidth(sw)
        c.rect(self.x + x, self.y - y - h, w, h, stroke=int(bool(edge)), fill=1)
        self.stuff.append(
            f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" fill="{fill}" stroke="{edge or "none"}" stroke-width="{sw}"/>'
        )

    def save(self, file):
        file.write_text("\n".join(self.stuff + ["</svg>"]) + "\n", encoding="utf8")

    def ticks(self, lo, hi, y, vals, z=8.25):
        self.line(lo, y, hi, y, mute, 0.65)
        for i, v in enumerate(vals):
            x = lo + (hi - lo) * i / (len(vals) - 1)
            self.line(x, y, x, y + 3, mute, 0.6)
            self.text(x, y + 12, v, z, False, "center", mute)


def recurrence(d, data):
    """Figure 2 compares transition rates for two types of preceding history."""
    t, l = d.text, d.line
    x0, x1 = 73, 239
    t(3, 14, "Basin", 9.2, True)
    t((x0 + x1) / 2, 14, "Transition rate (%)", 9.2, True, "center")
    for x, k, s in [(262, "recent", "Recent high"), (346, "six_within", "All within limits")]:
        d.mark(k, x, 10.8)
        t(x + 8, 14, s, 9.0, True)
    l(3, 22, 429, 22, rule)
    groups = ["Johor", "Langat", "Muar", "Selangor", "Skudai", "Overall"]
    for i, basin in enumerate(groups):
        d.start(basin)
        row = data[basin]
        last = i == 5
        y = 36 + 22 * i + 5 * last
        if last:
            l(3, y - 14, 429, y - 14, rule)
        t(3, y + 3, basin, 9.45, last)
        rates = [100 * row[k][0] / row[k][1] for k in ["recent", "six_within"]]
        xs = [x0 + r * (x1 - x0) / 80 for r in rates]
        l(xs[0], y, xs[1], y, "#97A3AD", 1.25)
        for j, k in enumerate(["recent", "six_within"]):
            n, v = row[k]
            d.mark(k, xs[j], y, 3.45)
            t([328, 428][j], y + 3, f"{n}/{v}  ({rates[j]:.1f}%)", 9.05, last, "right")
        d.end()
    d.ticks(x0, x1, 166, [0, 20, 40, 60, 80], 8.6)


def allocation(d, data):
    """Figure 3 compares independent shortlists with rankings under fixed review counts."""
    a = data["independent"]
    b = data["matched"]
    t = d.text
    l = d.line
    m = d.mark

    def head(y, n, h):
        t(3, y, n, 12.3, True, color=black)
        t(21, y, h, 11.15, True, color=black)

    def ticks(x1, x2, y, vals):
        l(x1, y, x2, y, mute, 0.65)
        for i, v in enumerate(vals):
            x = x1 + (x2 - x1) * i / (len(vals) - 1)
            l(x, y, x, y + 3, mute, 0.6)
            t(x, y + 12, v, 8.25, False, "center", mute)

    def label(x, y, s, align="center"):
        t(x, y, s, 9.05, True, align, ink)

    def names(y, s):
        t(3, y + 3.12, s, 9.25)

    d.start("independent")
    head(12, "A", "Independent allocation")
    t(429, 12, "120 reviews per rule", 9.25, False, "right", mute)
    label(3, 33, "Review rule", "left")
    cols = [(129, 241), (275, 387)]
    label(185, 33, "Transitions (65)")
    label(331, 33, "Repeat highs (69)")
    label(428, 33, "Total", "right")
    for row, (k, name) in enumerate(
        zip(
            methods,
            [
                "Recent history, 3×",
                "Concentration forecast, 3×",
                "Logistic regression, 3×",
                "Logistic regression, 1×",
                "Annual watchlist",
            ],
        )
    ):
        d.start("independent-" + k)
        yy = 49 + 20.5 * row
        names(yy, name)
        for j, (lo, hi) in enumerate(cols):
            val = a[k][j]
            u = lo + (hi - lo) * val / 60
            l(lo, yy, u - 2, yy, pal[k], 1.05)
            m(k, u, yy)
            t(u + 6.6, yy + 3.1, val, 9.15, True)
        t(427, yy + 3.1, a[k][2], 9.3, True, "right")
        d.end()
    for lo, hi in cols:
        ticks(lo, hi, 143, [0, 20, 40, 60])
    d.end()
    l(3, 168, 429, 168, rule, 0.75)
    d.start("matched")
    head(188, "B", "Matched allocation")
    t(429, 188, "Transitions flagged (out of 65)", 9.25, False, "right", mute)
    label(3, 209, "Ranking method", "left")
    cols2 = [(140, 256), (302, 418)]
    label(198, 209, "History sets counts")
    label(360, 209, "Forecast sets counts")
    for row, (k, name) in enumerate(
        zip(methods[:3], ["Recent history", "Concentration forecast", "Logistic regression"])
    ):
        d.start("matched-" + k)
        yy = 227 + 25 * row
        names(yy, name)
        for i, ((lo, hi), setter) in enumerate(zip(cols2, setters)):
            val = b[setter][k]
            u = lo + (hi - lo) * (val - 32) / 6
            if row == 0:
                l(u, yy, u, yy + 64, rule, 0.7)
            m(k, u, yy, 3.45)
            t(
                u - 7.2 if row == 2 else u + 7.2,
                yy + 3.28,
                val,
                9.65,
                True,
                "right" if row == 2 else "left",
            )
        d.end()
    for lo, hi in cols2:
        ticks(lo, hi, 291, [32, 33, 34, 35, 36, 37, 38])
    d.end()


def signed(x, decimals=0):
    """Format a difference with a sign to show which method led."""
    return (f"{x:+.{decimals}f}" if x else f"{0:.{decimals}f}").replace("-", "−")


def days(d, data):
    """The left panel shows the signed difference in concordance."""
    t, l = d.text, d.line
    xs = [(62, 193), (235, 313), (346, 424)]
    t(3, 11, "A", 12.3, True)
    t(21, 11, "Change in concordance", 11.15, True)
    t(224, 11, "B", 12.3, True)
    t(242, 11, "Change in transitions flagged", 11.15, True)
    t(3, 26, "Review", 8.75, True)
    t(127.5, 26, "Difference (percentage points)", 8.65, True, "center")
    t(274, 26, "History allocation", 8.7, True, "center")
    t(385, 26, "Forecast allocation", 8.7, True, "center")
    for h, (network, title) in enumerate(
        [("primary", "Primary stations"), ("transfer", "Additional rivers")]
    ):
        d.start(network)
        y0 = 37 + 102 * h
        d.rect(1, y0 + 5, 430, 11.1, "#EFF3F5")
        t(3, y0 + 2.2, title, 8.5, True, "left", mute)
        l(83, y0 - 0.85, 429, y0 - 0.85, rule, 0.55)
        for j, (x1, x2) in enumerate(xs):
            x = (x1 + x2) / 2
            l(x, y0 + 5, x, y0 + 94, axis, 0.7)
        for i, day in enumerate(
            [
                "daily",
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ]
        ):
            d.start(network + "-" + day)
            y = y0 + 10.7 + 11.14 * i
            t(4, y + 2.85, "Daily" if not i else day[:3], 8.42, i == 0)
            vals = data[network][day]
            for j, v in enumerate(vals):
                lo, hi = xs[j]
                zero = (lo + hi) / 2
                x = zero + v * (hi - lo) / (20 if j == 0 else 8)
                if j == 0:
                    if v:
                        d.rect(
                            min(x, zero),
                            y - 2.85,
                            abs(x - zero),
                            5.7,
                            blue if v < 0 else orange,
                        )
                    else:
                        l(x - 1, y, x + 1, y, ink, 1.5)
                else:
                    k = setters[j - 1]
                    if v:
                        l(zero, y, x, y, pal[k], 0.95)
                    d.mark(k, x, y, 2.68)
                sign = -1 if v < 0 else 1
                t(
                    x + sign * (3 if not j else 5),
                    y + 2.78,
                    signed(v, int(j == 0)),
                    8.25,
                    False,
                    "right" if sign < 0 else "left",
                )
            d.end()
        d.end()
    for j, (lo, hi) in enumerate(xs):
        d.ticks(
            lo,
            hi,
            235,
            [signed(v) for v in ([-10, -5, 0, 5, 10] if not j else [-4, -2, 0, 2, 4])],
            8.15,
        )


def date_plot(d, data):
    """Figure 5 groups transitions by sampling date on the two additional rivers."""
    t, l = d.text, d.line
    names = ["both", "history", "concentration", "neither"]
    totals = [
        sum(row[i] for river in data.values() for row in river.values()) for i in range(4)
    ]
    for i, (x, s) in enumerate(
        zip([7, 91, 210, 342], ["Both", "History only", "Forecast only", "Neither"])
    ):
        d.mark(names[i], x, 7.2, 3.4)
        t(x + 8.5, 10.5, f"{s} ({totals[i]})", 9.25)
    for river, x0, x1, name in [
        ("KULIM", 3, 105, "Sungai Kulim"),
        ("KELANTAN", 122, 429, "Sungai Kelantan"),
    ]:
        d.start(river)
        count = sum(sum(a) for a in data[river].values())
        t(x0, 31, f"{name} ({count})", 10, True)
        l(x0, 37, x1, 37, rule)
        slots = sorted(data[river])
        w = (x1 - x0) / len(slots)
        for i, key in enumerate(slots):
            event = date.fromisoformat(key)
            x = x0 + (i + 0.5) * w
            focus = river == "KULIM" and sum(data[river][key]) == 5
            if focus:
                d.rect(x - w / 2 + 1, 38, w - 2, 106, "#E1EAF0")
            d.start(river + "-" + key)
            row = data[river][key]
            j = 0
            for ii, qty in enumerate(row):
                for t0 in range(qty):
                    d.mark(names[ii], x, 105 - 13.8 * j, 3.73)
                    j += 1
            t(x, 126, event.day, 8.7, focus, "center")
            t(
                x,
                137,
                [
                    "Jan",
                    "Feb",
                    "Mar",
                    "Apr",
                    "May",
                    "Jun",
                    "Jul",
                    "Aug",
                    "Sep",
                    "Oct",
                    "Nov",
                    "Dec",
                ][event.month - 1],
                8.3,
                focus,
                "center",
            )
            d.end()
        l(x0, 114, x1, 114, mute, 0.65)
        for year in ("2024", "2025"):
            group = [i for i, k in enumerate(slots) if k.startswith(year)]
            a = x0 + min(group) * w
            b = x0 + (max(group) + 1) * w
            l(a + 2, 145, b - 2, 145, axis, 0.68)
            t((a + b) / 2, 158, year, 9.05, True, "center")
        d.end()


def timing(d, data):
    """Figure 6 separates discretionary and compulsory reviews by sampling round."""
    t, l = d.text, d.line
    dark = "#344B58"
    light = "#FFFFFF"
    d.rect(51, 3, 14, 7, light, mute, 0.85)
    t(71, 10, "Selected while a choice remained", 8.85)
    d.rect(257, 3, 14, 7, dark, dark, 0.7)
    t(277, 10, "Required to meet the annual total", 8.85)
    t(2, 34, "Round", 8.7, True)
    for j in range(6):
        t(14, 58.2 + 14.2 * j, j + 1, 9.1, False, "center")
    for i, (k, title) in enumerate(
        [
            ("history", "Recent history"),
            ("concentration", "Concentration forecast"),
            ("waiting", "Waiting"),
        ]
    ):
        d.start(k)
        x0 = 46 + i * 131
        xmax = x0 + 102
        mid = (x0 + xmax) / 2
        d.mark(k, mid - W(title, 9.2, True) / 2 - 6, 27, 3.1)
        t(mid + 3.5, 30, title, 9.2, True, "center")
        force = sum(row[1] for row in data[k])
        nt = sum(row[0] for row in data[k])
        t(mid, 42, f"{force} of {nt} required", 8.4, False, "center", mute)
        unit = (xmax - x0) / 24
        l(x0, 49, x0, 136, mute, 0.7)
        for j, (n, binding) in enumerate(data[k]):
            y = 55 + 14.2 * j
            if n > binding:
                d.rect(x0, y - 4.35, (n - binding) * unit, 8.7, light, mute, 0.85)
            if binding:
                d.rect(
                    x0 + (n - binding) * unit, y - 4.35, binding * unit, 8.7, dark, dark, 0.6
                )
            t(x0 + n * unit + 4, y + 3, n, 8.65, bool(n), "left", ink if n else mute)
        d.ticks(x0, xmax, 136, [0, 8, 16, 24], 8.35)
        d.end()


PLOTS = [None, recurrence, allocation, days, date_plot, timing]


def render(n, values, c, x, top, save):
    """Draw one numbered chart and save the same layout in editable SVG form."""
    c.saveState()
    d = Art(c, x, top, n)
    PLOTS[n - 1](d, values[str(n)])
    d.save(save)
    c.restoreState()


def raster(buf, dpi):
    """Render the in-memory PDF page at the requested number of dots per inch."""
    f = pdfium.PdfDocument(buf)
    p = f[0]
    bm = p.render(scale=(dpi - 1e-8) / 72)
    im = bm.to_pil().convert("RGB").copy()
    bm.close()
    p.close()
    f.close()
    return im


def draw(values, output):
    """Make Figures 2 to 6 from checked values and verify image dimensions and labels."""
    dates = values["5"]
    (focus,) = [date.fromisoformat(key) for key, row in dates["KULIM"].items() if sum(row) == 5]
    total = sum(sum(row) for river in dates.values() for row in river.values())
    descriptions[4] = (
        "On Sungai Kulim, forecasts flagged all five transitions on "
        f"{focus.day} {focus:%B %Y}. History flagged one on this date. "
        f"The two additional rivers recorded {total} transitions."
    )
    for n in range(2, 7):
        h = heights[n - 1]
        svg = output / f"Figure_{n:02}.svg"
        png = output / f"Figure_{n:02}.png"
        buf = io.BytesIO()
        canvas = Canvas(buf, pagesize=(WID, h), invariant=True)
        render(n, values, canvas, 0, h, svg)
        canvas.showPage()
        canvas.save()
        img = raster(buf.getvalue(), 600)
        assert img.size == (3600, round(h * 600 / 72))
        img.save(png, dpi=(600, 600))
        labels = ET.parse(svg).findall(".//{http://www.w3.org/2000/svg}text")
        if not labels:
            raise ValueError(f"Missing labels in Figure {n}")
        if n == 6 and not {
            "Selected while a choice remained",
            "Required to meet the annual total",
        }.issubset({node.text for node in labels}):
            raise ValueError("Figure 6 is missing a legend label.")
        print(f"Figure {n} exported at {img.width} × {img.height} pixels and 600 dpi.")
