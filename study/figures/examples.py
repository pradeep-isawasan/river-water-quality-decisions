"""Figure 7. Derive both historical examples from private study decisions."""

import csv
import io
from xml.etree import ElementTree as ET

import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from lettering import typeface
from reportlab.pdfgen.canvas import Canvas

W, H, DPI = 432, 252, 600
INK, MUTED, RULE = "#17232B", "#41535E", "#BDCAD0"
BLUE, ORANGE = "#0072B2", "#D55E00"
SCORES = ("history_score", "ridge")
METHODS = ("history", "concentration")


def require(condition, message):
    """Stop if the underlying data do not support the illustration."""
    if not condition:
        raise ValueError(message)


def groups(results):
    """Derive both top-two lists using the quota chosen by forecasts."""
    path = results / "primary/tables/decisions.csv"
    with path.open(encoding="utf-8-sig", newline="") as fh:
        source = list(csv.DictReader(fh))
    # These are historical examples selected after the outcomes were known.
    # Group records as in the matched analysis. Use the group size and both
    # original quotas to locate the same unique groups as the case tables.
    candidates = {}
    for row in source:
        if row["prior_high"] == "0":
            key = (row["release"], row["basin"])
            candidates.setdefault(key, []).append(row)
    quota = 2
    for scenario, n, history_quota, letters in [("A", 18, 2, "ABC"), ("B", 4, 3, "DEFG")]:
        matches = [
            group
            for group in candidates.values()
            if len(group) == n
            and sum(int(r["history"]) for r in group) == history_quota
            and sum(int(r["concentration"]) for r in group) == quota
        ]
        require(len(matches) == 1, "Expected one decision group per example.")
        group = matches[0]
        require(
            all(r["target_date"] > r["release"] for r in group),
            "A review must precede the next sample.",
        )
        orders = [
            sorted(range(n), key=lambda i: (-float(group[i][score]), int(group[i]["tiebreak"])))
            for score in SCORES
        ]
        chosen = [set(order[:quota]) for order in orders]
        for k, method in enumerate(METHODS):
            stored = {i for i, r in enumerate(group) if int(r["concentration__" + method])}
            require(chosen[k] == stored, "Selection differs from the saved matched analysis.")
        # Scenario A shows all selected records. Scenario B shows the entire group.
        selected = chosen[0] | chosen[1]
        shown = [i for i in orders[0] if scenario == "B" or i in selected]
        names = dict(zip(shown, letters, strict=True))
        events = {
            i for i, r in enumerate(group) if float(r["ss"]) > 150 or float(r["nh"]) > 0.9
        }
        require(
            events == {i for i, r in enumerate(group) if int(r["new"])}
            and events.issubset(shown),
            "Unexpected transition or missing outcome.",
        )
        # Keep original positions in the full rankings even where some records
        # are omitted from display. No measurements, scores or identifiers leave
        # this function. Outcomes are categorical.
        values = [
            (
                names[i],
                [order.index(i) + 1 for order in orders],
                [i in selected for selected in chosen],
                i in events,
            )
            for i in shown
        ]
        yield scenario, n, quota, values, [len(s & events) for s in chosen], len(events)


def description(examples):
    """Describe each decision using the labels in the figure."""
    parts = []
    for scenario, n, quota, rows, _, _ in examples:
        first, second = [
            " and ".join(name for name, _, chosen, _ in rows if chosen[k]) for k in range(2)
        ]
        events = " and ".join(name for name, _, _, high in rows if high)
        parts.append(
            f"Scenario {scenario} allocated {quota} reviews among {n} records. "
            f"Recent history selected {first}. Forecasts selected {second}. "
            f"Transitions occurred at {events}."
        )
    return " ".join(parts)


class Drawing:
    """One geometry in points for both the vector output and the print image."""

    def __init__(self, examples):
        self.buffer = io.BytesIO()
        self.canvas = Canvas(self.buffer, pagesize=(W, H), invariant=True)
        self.root = ET.Element(
            "svg",
            xmlns="http://www.w3.org/2000/svg",
            width=f"{W}pt",
            height=f"{H}pt",
            viewBox=f"0 0 {W} {H}",
        )
        ET.SubElement(self.root, "title").text = "Two reviews in each decision group"
        ET.SubElement(self.root, "desc").text = description(examples)
        ET.SubElement(self.root, "rect", width=str(W), height=str(H), fill="white")
        self.g = self.root
        self.boxes = []

    def start(self, name):
        self.g = ET.SubElement(self.root, "g", id=name)

    def text(self, x, y, value, size=9.2, bold=False, align="left", color=INK):
        s = str(value)
        font = typeface(bold)
        w = pdfmetrics.stringWidth(s, font, size)
        x = x - {"right": w, "left": 0, "center": w / 2}[align]
        top, bottom = y - 0.77 * size, y + 0.25 * size
        require(0 <= x and x + w <= W and 0 <= top and bottom <= H, "Off page: " + s)
        for l, t, r, b, label in self.boxes:
            require(
                min(x + w, r) <= max(x, l) or min(bottom, b) <= max(top, t),
                "Overlapping labels: " + label + ", " + s,
            )
        self.boxes.append((x, top, x + w, bottom, s))
        self.canvas.setFont(font, size)
        self.canvas.setFillColor(HexColor(color))
        self.canvas.drawString(x, H - y, s)
        ET.SubElement(
            self.g,
            "text",
            x=f"{x:.4f}",
            y=str(y),
            fill=color,
            **{
                "font-family": "Arial, Helvetica, sans-serif",
                "font-size": str(size),
                "font-weight": "700" if bold else "400",
            },
        ).text = s

    def line(self, x, y, end, end_y, ink, width=0.7, dashed=False):
        c = self.canvas
        c.setStrokeColor(HexColor(ink))
        c.setLineWidth(width)
        if dashed:
            c.setDash([2.5, 1.75], 0)
        c.line(x, H - y, end, H - end_y)
        c.setDash()
        node = ET.SubElement(
            self.g,
            "line",
            x1=f"{x:.4f}",
            y1=str(y),
            x2=f"{end:.4f}",
            y2=str(end_y),
            stroke=ink,
            **{"stroke-width": str(width)},
        )
        if dashed:
            node.set("stroke-dasharray", "2.5 1.75")

    def mark(self, x, y, k, chosen):
        color = [BLUE, ORANGE][k]
        fill = color if chosen else "#FFFFFF"
        r = 3.15 if k == 0 else 2.86
        c = self.canvas
        c.setStrokeColor(HexColor(color))
        c.setFillColor(HexColor(fill))
        c.setLineWidth(1)
        if k == 0:
            c.circle(x, H - y, r, fill=1, stroke=1)
            ET.SubElement(
                self.g, "circle", cx=f"{x:.4f}", cy=str(y), r=str(r), fill=fill, stroke=color
            )
        else:
            c.rect(x - r, H - y - r, 2 * r, 2 * r, fill=1, stroke=1)
            ET.SubElement(
                self.g,
                "rect",
                x=f"{x-r:.4f}",
                y=str(y - r),
                width=str(2 * r),
                height=str(2 * r),
                fill=fill,
                stroke=color,
            )

    def save(self, out):
        self.canvas.showPage()
        self.canvas.save()
        doc = pdfium.PdfDocument(self.buffer.getvalue())
        page = doc[0]
        bitmap = page.render(scale=(DPI - 1e-8) / 72)
        image = bitmap.to_pil().convert("RGB").copy()
        bitmap.close()
        page.close()
        doc.close()
        require(image.size == (3600, 2100), "Unexpected print image size.")
        out.mkdir(parents=True, exist_ok=True)
        ET.indent(self.root)
        ET.ElementTree(self.root).write(out / "Figure_07.svg", encoding="utf-8")
        image.save(out / "Figure_07.png", dpi=(DPI, DPI))


def panel(d, y, scenario, n, quota, rows, hits, total):
    """Display ranks from the complete group alongside the next sample outcome."""
    d.start("scenario-" + scenario)
    d.text(3, y, "Scenario " + scenario, 11.0, True)
    d.text(429, y, f"{quota} reviews among {n} records", 9.35, align="right", color=MUTED)
    d.text(3, y + 16, "Station", 9.1, True)
    d.text(111, y + 16, "Recent history rank", 9.1, True, "center")
    d.text(239, y + 16, "Forecast rank", 9.1, True, "center")
    d.text(370, y + 16, "Next sample", 9.1, True, "center")
    d.line(3, y + 21, 429, y + 21, RULE)
    start = y + 32
    bottom = start + 17 * (len(rows) - 1)
    for j, (station, ranks, choices, transition) in enumerate(rows):
        yy = start + j * 17
        d.text(18, yy + 3.25, station, 9.55, True, "center")
        for k, (x, rank, chosen) in enumerate(zip((64, 192), ranks, choices, strict=True)):
            require(chosen == (rank <= quota), "Selection must agree with rank.")
            # Positions use the same scale across the two scenarios. The numeral
            # beside each point gives the true rank among all eligible records.
            point = x + (rank - 1) * 13
            require(point <= x + 78, "Increase the space provided for the ranks.")
            d.line(x, yy, point, yy, RULE, 0.7)
            d.mark(point, yy, k, chosen)
            d.text(point + 7, yy + 3.2, rank, 9.5, chosen, "left", INK if chosen else MUTED)
        outcome = "Transition" if transition else "Within limits"
        d.text(370, yy + 3.2, outcome, 9.2, transition, "center", INK if transition else MUTED)
    d.text(3, bottom + 19, "Transitions flagged", 9.1, True)
    for k, x in enumerate([111, 239]):
        d.text(x, bottom + 19, f"{hits[k]} of {total}", 9.55, True, "center")


def draw(results, output):
    """Rebuild Figure 7 from the two retrospectively selected groups."""
    examples = list(groups(results))
    d = Drawing(examples)
    for y, group in zip([12, 122], examples, strict=True):
        panel(d, y, *group)
    d.start("legend")
    d.line(3, 230, 429, 230, RULE)
    for x, label, chosen in ((7, "Selected", True), (123, "Not selected", False)):
        for k in [0, 1]:
            d.mark(x + 12 * k, 242, k, chosen)
        d.text(x + 22, 245.2, label, 9.15)
    d.text(429, 245.2, "Rank 1 indicates the highest priority", 9.15, align="right")
    d.save(output)
    print("Figure 7 exported at 3600 × 2100 pixels and 600 dpi.")
