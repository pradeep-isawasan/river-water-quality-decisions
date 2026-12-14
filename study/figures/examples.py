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
    # The paper illustrates two groups chosen after examining outcomes.
    # During the final test year, basin, number eligible and quota identify
    # these groups uniquely without storing dates or station identifiers.
    final_year = max(r["year"] for r in source)
    for basin, n, letters in [("MUAR", 18, "ABC"), ("LANGAT", 4, "DEFG")]:
        by_day = {}
        for row in source:
            if row["year"] == final_year and row["basin"] == basin and row["prior_high"] == "0":
                by_day.setdefault(row["release"], []).append(row)
        matches = [
            group
            for group in by_day.values()
            if len(group) == n and sum(int(r["concentration"]) for r in group) == 2
        ]
        require(len(matches) == 1, "Expected one decision group per example.")
        group = matches[0]
        require(
            all(r["target_date"] > r["release"] for r in group),
            "A review must precede the next sample.",
        )
        quota = 2
        orders = [
            sorted(range(n), key=lambda i: (-float(group[i][score]), int(group[i]["tiebreak"])))
            for score in SCORES
        ]
        chosen = [set(order[:quota]) for order in orders]
        for k, method in enumerate(METHODS):
            stored = {i for i, r in enumerate(group) if int(r["concentration__" + method])}
            require(chosen[k] == stored, "Selection differs from the saved matched analysis.")
        # Muar shows the union of the shortlists. Langat shows all candidates.
        shown = (
            orders[0][:quota] + [i for i in orders[1][:quota] if i not in chosen[0]]
            if basin == "MUAR"
            else orders[0]
        )
        names = dict(zip(shown, letters, strict=True))
        events = {
            i for i, r in enumerate(group) if float(r["ss"]) > 150 or float(r["nh"]) > 0.9
        }
        require(
            events == {i for i, r in enumerate(group) if int(r["new"])}
            and events == {i for i, r in enumerate(group) if float(r["ss"]) > 150}
            and events.issubset(shown),
            "Unexpected transition or missing outcome.",
        )
        values = [
            (
                names[i],
                [100 * float(group[i][c]) for c in SCORES],
                [i in s for s in chosen],
                float(group[i]["ss"]),
            )
            for i in shown
        ]
        yield basin.title(), n, quota, values, [len(s & events) for s in chosen], len(events)


def description(examples):
    """Derive the alternative text from the compared shortlists and outcomes."""
    parts = []
    for idx, (basin, _, _, rows, _, total) in enumerate(examples):
        first, second = [
            " and ".join(name for name, _, selected, _ in rows if selected[k]) for k in range(2)
        ]
        events = " and ".join(name for name, _, _, ss in rows if ss > 150)
        if idx == 0:
            parts.append(f"Recent history selected {first} in {basin}.")
        else:
            parts.append(f"In {basin} recent history selected {first}.")
        parts.append(f"Forecasts selected {second}.")
        prefix = "Only" if total == 1 else "Both" if total == 2 else ""
        parts.append(f"{prefix} {events} crossed the limit.".strip())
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


def panel(d, key, y, basin, n, quota, rows, hits, total):
    """Draw the candidate stations and the two selections for one river basin."""
    d.start(basin)
    d.text(3, y, key, 12.3, True)
    d.text(21, y, basin, 11.15, True)
    d.text(429, y, f"{quota} reviews among {n} records", 9.35, align="right", color=MUTED)
    d.text(3, y + 16, "Station", 9.1, True)
    d.text(104, y + 16, "Recent history", 9.1, True, "center")
    d.text(234, y + 16, "Forecasts", 9.1, True, "center")
    d.text(369, y + 16, "Next SS (mg/L)", 9.1, True, "center")
    d.line(3, y + 21, 429, y + 21, RULE)
    start = y + 32
    bottom = start + 17 * (len(rows) - 1)
    for x in (49, 179, 310):
        d.line(x, start - 6, x, bottom + 6, RULE)
    for j, (station, scores, choices, ss) in enumerate(rows):
        yy = start + j * 17
        d.text(18, yy + 3.25, station, 9.55, True, "center")
        for k, (x, score, chosen, color) in enumerate(
            zip((49, 179), scores, choices, (BLUE, ORANGE), strict=True)
        ):
            end = x + 75 * score / 35
            require(score <= 35, "Risk score outside current axis range.")
            d.line(x, yy, end - 2.5, yy, color, 1.4 if chosen else 0.75)
            d.mark(end, yy, k, chosen)
            d.text(
                x + 111,
                yy + 3.2,
                f"{score:.1f}%",
                9.15,
                chosen,
                "right",
                INK if chosen else MUTED,
            )
        require(ss <= 300, "Solids concentration outside current axis range.")
        d.line(310, yy, 310 + 89 * ss / 300, yy, MUTED if ss > 150 else RULE, 5.0)
        d.text(428, yy + 3.2, f"{ss:g}", 9.25, ss > 150, "right")
    d.line(354.5, start - 7, 354.5, bottom + 7, INK, 0.9, True)
    d.text(3, bottom + 19, "Transitions flagged", 9.1, True)
    for k, x in enumerate([123, 253]):
        d.text(x, bottom + 19, f"{hits[k]} of {total}", 9.55, True, "center")


def draw(results, output):
    """Rebuild Figure 7 from the two selected groups, keeping the output private."""
    examples = list(groups(results))
    d = Drawing(examples)
    for key, y, group in zip("AB", [12, 122], examples, strict=True):
        panel(d, key, y, *group)
    d.start("legend")
    d.line(3, 230, 429, 230, RULE)
    for x, label, chosen in ((7, "Selected", True), (102, "Not selected", False)):
        for k in [0, 1]:
            d.mark(x + 12 * k, 242, k, chosen)
        d.text(x + 22, 245.2, label, 9.15)
    d.line(226, 236, 226, 248, INK, 0.9, True)
    d.text(235, 245.2, "Suspended solids (SS) limit of 150 mg/L", 9.15)
    d.save(output)
    print("Figure 7 exported at 3600 × 2100 pixels and 600 dpi.")
