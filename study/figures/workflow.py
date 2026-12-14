"""Figure 1. Check the study counts and draw the design diagram."""

from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape
import csv
import io
import json

import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from lettering import typeface
from reportlab.pdfgen.canvas import Canvas

WIDTH, HEIGHT, DPI = 432, 264, 600
INK, MUTED, LINE, PALE = "#17232B", "#41535E", "#BDCAD0", "#EDF3F6"
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"


def check_counts(results):
    """Check the station, visit and review counts used in the study design diagram."""
    report = json.loads(
        (results / "capacity/checks/source_verification.json").read_text(encoding="utf-8")
    )
    stats = report["raw_summary"]
    assert report["passed"]
    assert sum(stats[n]["visits"] for n in ("primary", "transfer")) == 1860
    total = 0
    for network, stations, visits, reviews in (
        ("primary", 50, 300, 60),
        ("transfer", 12, 72, 14),
    ):
        assert stats[network]["stations"] == stations
        with (results / network / "tables/decisions.csv").open(encoding="utf-8-sig") as src:
            records = list(csv.DictReader(src))
        total += len(records)
        for year in [2024, 2025]:
            year_records = [r for r in records if int(r["year"]) == year]
            assert len(year_records) == visits
            assert len({r["station"] for r in year_records}) == stations
            assert all(r["release"] < r["target_date"] for r in year_records)
            for rule in ["history", "concentration", "priority"]:
                assert sum(int(r[rule]) for r in year_records) == reviews
    assert total == 744


class Workflow:
    """Draw matching PDF and SVG primitives using coordinates in points."""

    def __init__(self, canvas):
        self.c = canvas
        self.boxes = []
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}pt" height="{HEIGHT}pt" viewBox="0 0 {WIDTH} {HEIGHT}">',
            "<title>River water quality study design</title>",
            "<desc>Records from 62 stations support a chronological comparison of scores, simulated reviews and measured outcomes. The 12 additional stations were excluded from model fitting.</desc>",
            f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
        ]

    def line(self, x, y, u, v, stroke=LINE, weight=0.7):
        self.c.setStrokeColor(HexColor(stroke))
        self.c.setLineWidth(weight)
        self.c.line(x, HEIGHT - y, u, HEIGHT - v)
        self.svg.append(
            f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{stroke}" stroke-width="{weight}"/>'
        )

    def paint(self, color):
        self.c.setFillColor(HexColor(color))

    def dot(self, x, y, r, color):
        self.paint(color)
        self.c.circle(x, HEIGHT - y, r, fill=1, stroke=0)
        self.svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def rect(self, x, y, w, h, color):
        self.paint(color)
        self.c.rect(x, HEIGHT - y - h, w, h, fill=1, stroke=0)
        self.svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def triangle(self, x, y):
        points = [(x, y - 4.1), (x + 4, y + 3.1), (x - 4, y + 3.1)]
        path = self.c.beginPath()
        self.paint(GREEN)
        for i, (u, v) in enumerate(points):
            (path.moveTo if i == 0 else path.lineTo)(u, HEIGHT - v)
        path.close()
        self.c.drawPath(path, stroke=0, fill=1)
        coords = " ".join(f"{u},{v}" for u, v in points)
        self.svg.append(f'<polygon points="{coords}" fill="{GREEN}"/>')

    def text(self, x, y, s, size=9.4, bold=False, colour=INK, align="left"):
        name = typeface(bold)
        w = pdfmetrics.stringWidth(s, name, size)
        x -= w * {"left": 0, "center": 0.5, "right": 1}[align]
        y0, y1 = y - 0.78 * size, y + 0.21 * size
        assert x >= 0 and x + w < WIDTH and y0 > 0 and y1 < HEIGHT, (s, x, y, w)
        for l, t, r, b, msg in self.boxes:
            assert min(x + w, r) <= max(x, l) or min(y1, b) <= max(y0, t), (s, msg)
        self.boxes.append((x, y0, x + w, y1, s))
        self.paint(colour)
        self.c.setFont(name, size)
        self.c.drawString(x, HEIGHT - y, s)
        self.svg.append(
            f'<text x="{x:.3f}" y="{y}" font-size="{size}" font-family="Arial, Helvetica, sans-serif" font-weight="{700 if bold else 400}" fill="{colour}">{escape(s)}</text>'
        )

    def step(self, index, y, title, previous_y=None):
        if previous_y is not None:
            self.svg.append("</g>")
        self.svg.append(f'<g id="step-{index}">')
        if previous_y is not None:
            a = y - 16
            self.line(11, previous_y + 9, 11, a, MUTED, 0.8)
            for x in (8.2, 13.8):
                self.line(x, a - 4.1, 11, a, MUTED, 1)
        self.dot(11, y - 3.5, 8.1, INK)
        self.text(11, y - 0.2, str(index), 9.7, True, "#ffffff", "center")
        self.text(28, y, title, 10.8, True)

    def draw(self):
        """Draw Figure 1 after checking the study totals against the saved records."""
        t, l = self.text, self.line
        self.step(1, 13, "Use recorded water quality data")
        t(428, 13, "1,860 visits at 62 stations", 10, True, MUTED, "right")
        t(28, 31, "2021–2023", 9.8, True)
        l(86, 27.5, 218, 27.5, MUTED, 0.85)
        for y in (24.7, 30.3):
            l(213.8, y, 218, 27.5, MUTED, 1)
        t(235, 31, "2024–2025", 9.8, True)
        t(28, 44, "Fit and validate models at 50 primary stations.")
        t(28, 56, "Reserve 12 additional stations for testing.")
        t(235, 44, "Test on 744 visits in date order.")
        t(235, 56, "Refit for 2025 with earlier primary data.")
        l(28, 65, 429, 65)
        self.step(2, 82, "Score each upcoming visit using earlier results", 13)
        self.dot(32, 96.5, 3.5, BLUE)
        t(41, 100, "Recent history")
        self.rect(151, 93.3, 6.5, 6.5, ORANGE)
        t(163, 100, "Concentration forecasts")
        self.triangle(318, 96.5)
        t(327, 100, "Logistic regression")
        l(28, 110, 429, 110)
        self.step(3, 127, "Simulate record reviews before sampling", 82)
        t(28, 144, "Records reviewed each year", 9.6, True)
        t(166, 144, "60 of 300 at primary stations")
        l(292, 135, 292, 146)
        t(428, 144, "14 of 72 at additional stations", 9.4, False, INK, "right")
        t(
            28,
            161,
            "Group records by decision date, river basin and previous sample status.",
            9.4,
            False,
            MUTED,
        )
        self.rect(28, 169, 195, 47, PALE)
        self.rect(230, 169, 199, 47, PALE)
        t(36, 182, "Independent allocation", 9.8, True)
        t(36, 196, "Each rule decides how to distribute")
        t(36, 208, "reviews across groups.")
        t(238, 182, "Matched allocation", 9.8, True)
        t(238, 196, "All rules select the same number of")
        t(238, 208, "records in each group.")
        l(28, 224, 429, 224)
        self.step(4, 241, "Compare predictions and decisions with observed outcomes", 127)
        t(28, 259, "Ranking accuracy")
        l(135, 250, 135, 261)
        t(163, 259, "Transitions flagged")
        l(283, 250, 283, 261)
        t(314, 259, "Stations reached")
        self.svg.extend(["</g>", "</svg>"])


def draw(results, output):
    """Draw Figure 1 after checking the study totals against the saved records."""
    check_counts(results)
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(WIDTH, HEIGHT), invariant=True)
    diagram = Workflow(canvas)
    diagram.draw()
    canvas.showPage()
    canvas.save()
    svg = output / "Figure_01.svg"
    svg.write_text("\n".join(diagram.svg) + "\n", encoding="utf-8")
    assert len(ET.parse(svg).findall(".//{http://www.w3.org/2000/svg}text")) == len(
        diagram.boxes
    )
    doc = pdfium.PdfDocument(buffer.getvalue())
    page = doc[0]
    # Round down the scale by a negligible amount before PDFium rounds pixel dimensions up.
    bitmap = page.render(scale=DPI / 72 - 1e-8)
    image = bitmap.to_pil().convert("RGB").copy()
    bitmap.close()
    assert image.size == (3600, 2200)
    image.save(output / "Figure_01.png", dpi=(DPI, DPI))
    print(f"Figure 1 exported at {image.width} x {image.height} pixels, {DPI} dpi.")
    page.close()
    doc.close()
