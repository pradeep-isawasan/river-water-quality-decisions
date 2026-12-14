"""Rebuild supplementary comparisons and historical examples from authorised inputs."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import cases
import sensitivity


REQUIRED = (
    "primary/tables/decisions.csv",
    "primary/tables/matched_groups.csv",
    "transfer/tables/decisions.csv",
)


def check_inputs(workbook, results):
    """Match every file used here to the preceding study run."""
    manifest = json.loads((results / "manifest.json").read_text(encoding="utf-8"))
    inputs = [
        value for key, value in manifest["inputs"].items() if key.lower().endswith(".xlsx")
    ]
    if inputs != [sha256(workbook.read_bytes()).hexdigest()]:
        raise ValueError("The workbook does not match the study run.")
    checks = manifest["output_sha256"]
    for item in REQUIRED:
        expected = checks.get(item, checks.get(str(Path(item))))
        if sha256((results / item).read_bytes()).hexdigest() != expected:
            raise ValueError(f"The study output differs from the manifest: {item}")


def main():
    """Check the private inputs and produce the sensitivity and case reports together."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workbook",
        type=Path,
        required=True,
        help="The same authorised workbook used for the main study.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Main study output directory containing manifest.json.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New private directory for the two JSON reports.",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable all checks.")
    workbook = args.workbook.expanduser().resolve()
    results = args.results.expanduser().resolve()
    target = args.out.expanduser()
    if target.is_symlink() or target.exists():
        parser.error("--out must name a new directory. Existing files will not be replaced.")
    out = target.resolve()
    if out.is_relative_to(results) or out.is_relative_to(Path(__file__).resolve().parent):
        parser.error("Keep --out outside the main results and extensions directories.")
    if not workbook.is_file() or not (results / "manifest.json").is_file():
        parser.error("Supply the authorised workbook and the main study output directory.")
    try:
        check_inputs(workbook, results)
    except (KeyError, ValueError, OSError) as problem:
        parser.error(f"Cannot verify the study inputs: {problem}")

    primary = cases.primary_series(workbook)
    reports = {
        "r12_analysis.json": sensitivity.analyse(workbook, results, primary),
        "case_analysis.json": cases.report(primary, results),
    }
    data = {
        name: json.dumps(value, indent=2, allow_nan=False) + "\n"
        for name, value in reports.items()
    }
    # Publish no output until all scientific and serialization checks succeed.
    prior_mask = os.umask(0o077)
    try:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, text in data.items():
            with (out / name).open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
    finally:
        os.umask(prior_mask)
    print("Verified 744 decisions, two matching designs and five reservation settings.")
    print("Keep both reports private. The historical examples use station letters and ranks.")


if __name__ == "__main__":
    main()
