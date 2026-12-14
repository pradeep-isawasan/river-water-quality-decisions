"""Use local Arial fonts when available, with a standard Helvetica fallback."""

from pathlib import Path
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.rl_config import TTFSearchPath

_family = "Helvetica"


def typeface(bold):
    """Return the registered name for either regular or bold labels."""
    return _family + ("-Bold" if bold else "")


def configure(folder=None, standard=False):
    """Use a matched pair of Arial fonts when available, otherwise select Helvetica."""
    global _family
    _family = "Helvetica"
    if standard:
        return _family
    if folder is None:
        locations = [
            p for root in map(Path, TTFSearchPath) for p in (root, root / "Supplemental")
        ]
    else:
        locations = [folder]
    for root in locations:
        for normal, bold in [("Arial.ttf", "Arial Bold.ttf"), ("arial.ttf", "arialbd.ttf")]:
            if (root / normal).is_file() and (root / bold).is_file():
                for name, path in [("Arial", normal), ("Arial-Bold", bold)]:
                    pdfmetrics.registerFont(TTFont(name, str(root / path)))
                _family = "Arial"
                return _family
    if folder is not None:
        raise ValueError("The selected font directory needs both Arial font files.")
    return _family
