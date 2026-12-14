"""Render Figures 1 to 7 from the full study results in a new private directory."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    """Check the plotted values and generate both file formats for every figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, required=True, help="Full study results directory"
    )
    parser.add_argument("--out", type=Path, required=True, help="New private output directory")
    fonts = parser.add_mutually_exclusive_group()
    fonts.add_argument("--fonts", type=Path, help="Directory containing Arial regular and bold")
    fonts.add_argument("--helvetica", action="store_true", help="Use standard Helvetica")
    options = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O or PYTHONOPTIMIZE to enable the input checks.")
    root = options.results.expanduser().resolve()
    out = options.out.expanduser().absolute()
    if out.exists() or out.is_symlink():
        parser.error("Choose a new output directory.")
    if out.resolve().is_relative_to(root):
        parser.error("Keep the figures outside the study results.")
    if not (root / "capacity/checks/source_verification.json").is_file():
        parser.error("Supply the results directory produced by the full study workflow.")
    os.umask(0o077)
    import charts
    import check_plot_data
    import examples
    import lettering
    import workflow

    family = lettering.configure(options.fonts, options.helvetica)
    print(f"Rendering with {family}. Keep all generated artwork private.")
    # One path reads the summary tables. The other recomputes the plotted
    # values from individual decisions. They must agree before drawing.
    values = charts.aggregate(root)
    checked = check_plot_data.expected(root)
    if values != checked:
        raise ValueError("The plotting tables disagree with the study decisions.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as parent:
        target = Path(parent) / "artwork"
        target.mkdir()
        # Figure 1 explains the design, Figures 2–6 compare methods, and
        # Figure 7 follows two retrospectively selected examples.
        workflow.draw(root, target)
        charts.draw(values, target)
        examples.draw(root, target)
        paths = {f"Figure_{i:02}.{ext}" for i in range(1, 8) for ext in ("png", "svg")}
        if {p.name for p in target.iterdir()} != paths:
            raise RuntimeError("The figure set is incomplete.")
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        target.rename(out)
    print("All seven figures saved in PNG and SVG formats.")


if __name__ == "__main__":
    main()
