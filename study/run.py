"""Recreate the study using the authorised monitoring workbook.

For a first look without access to the workbook, use synthetic_demo/walkthrough.py.
With authorised data, supply --workbook and a private --output outside this folder.
Read main() at the end first. Each helper corresponds to one step there.
"""

import argparse
import csv
from datetime import date, time
import hashlib
import json
import os
from pathlib import Path
from importlib.metadata import version
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
STAGES = ("primary", "transfer", "capacity", "calendar")
SOURCES = (
    "Original/Lampiran A - UITM.xlsx",
    "Processed/JAS_water_quality_Johor_2021-2025.csv",
    "Processed/JAS_water_quality_Selangor_2021-2025.csv",
)


def digest(file):
    """Fingerprint the exact bytes of a file so we can detect a changed copy."""
    return hashlib.sha256(file.read_bytes()).hexdigest()


def hashes(folder, extensions):
    """Map relative paths to fingerprints. A manifest cannot hash itself."""
    return {
        f.relative_to(folder).as_posix(): digest(f)
        for f in sorted(folder.rglob("*"))
        if f.is_file() and f.suffix in extensions and f.name != "manifest.json"
    }


def write(path, value):
    """Save a reproducible JSON report and reject undefined numerical values."""
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def prepare_inputs(book, inputs, extracts):
    """Check all 62 stations and extract the two primary states for model fitting.

    Keep the workbook intact. The transfer analysis reads the other stations
    separately. If existing state extracts were supplied, verify them too.
    """
    import openpyxl

    if digest(book) != "cc034bf6cce3da2fdaac69858e9ef9027eeb5f3946943692c8b73ee1903600e6":
        raise ValueError(
            "Workbook differs from the study copy. Check its provenance and version."
        )
    header = (
        "state basin longitude latitude jas_station_id_2016 jas_station_id station_location "
        "sampling_round river sample_datetime source_time do_saturation_pct do_mg_l bod_mg_l "
        "cod_mg_l ss_mg_l ph nh3_n_mg_l do_index bod_index cod_index an_index ss_index "
        "ph_index wqi wqi_class river_status source_sheet source_row"
    ).split()
    copy = inputs / Path(SOURCES[0]).name
    shutil.copyfile(book, copy)
    data = openpyxl.load_workbook(copy, read_only=True, data_only=True)
    # Row numbers start at 2 because the first row contains column headings.
    # Store the source sheet and row with each record for later verification.
    groups = {"JOHOR": [], "SELANGOR": []}
    stations = set()
    visits = 0
    try:
        assert data.sheetnames == [str(y) for y in range(2021, 2026)]
        for sheet in data:
            rows = sheet.values
            assert len(next(rows)) == 27
            for number, row in enumerate(rows, 2):
                stations.add(row[5])
                visits += 1
                if row[0] in groups:
                    fields = [
                        v.isoformat() if isinstance(v, (date, time)) else str(v) for v in row
                    ]
                    groups[row[0]].append(fields + [sheet.title, number])
    finally:
        data.close()
    assert len(stations) == 62 and visits == 1860
    for state, rows in groups.items():
        path = inputs / f"JAS_water_quality_{state.title()}_2021-2025.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        if extracts is not None:
            prior = extracts / path.name
            if not prior.is_file() or digest(prior) != digest(path):
                raise ValueError(
                    f"Processed extract missing or inconsistent with workbook: {path.name}"
                )
    print(f"Workbook checked. {visits} visits at {len(stations)} stations.", flush=True)


def parse_arguments():
    """Read the command line. See study/README.md for working examples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=HERE.parent / "02_Data",
        help="Optional input folder with Original and Processed subfolders. Use --workbook for a single file.",
    )
    parser.add_argument(
        "--workbook",
        type=Path,
        help="Use only the original workbook and regenerate both extracts in temporary storage.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "results",
        help="Choose a private directory outside the software folder. Omitting this option writes to study/results inside the software folder. Existing results are compared in place.",
    )
    parser.add_argument(
        "--allow-plot-differences",
        action="store_true",
        help="Report PNG rendering differences without relaxing any numerical checks.",
    )
    return parser.parse_args()


def prepare_workspace(work):
    """Set up isolated analysis directories and limit numerical parallelism."""
    env = dict(
        os.environ,
        MPLCONFIGDIR=str(work / "plot_cache"),
        MPLBACKEND="Agg",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONHASHSEED="0",
    )
    # Run the supplied scripts in a temporary project. This keeps their
    # intermediate tables separate from both the source code and user data.
    env.pop("PYTHONPATH", None)
    progress = work / "Analysis"
    for stage in STAGES:
        dest = progress / stage
        shutil.copytree(
            HERE / "src" / stage, dest, ignore=shutil.ignore_patterns("__pycache__")
        )
        for d in ("tables", "checks", "figures"):
            (dest / d).mkdir(exist_ok=True)
        if stage in ("primary", "transfer"):
            shutil.copyfile(HERE / "src/models.py", dest / "code/models.py")
    return progress, env


def run_analyses(work, progress, env):
    """Run the four linked analyses in dependency order."""

    def run(stage, rel, pass_workspace=True):
        """Run a script in its own stage directory and stop on the first failure."""
        print(f"Running {stage} / {Path(rel).stem}", flush=True)
        cwd = progress / stage
        cmd = [sys.executable, "-B", str(cwd / rel)]
        subprocess.run(
            cmd + ([str(work)] if pass_workspace else []), cwd=cwd, env=env, check=True
        )

    def seal(stage):
        """Record what was run before downstream checks read that stage."""
        root = progress / stage
        write(root / "manifest.json", {"sha256": hashes(root, {".py", ".csv", ".json"})})

    # The primary network provides the training data. The transfer stage
    # checks whether the same fitted approach carries over to other rivers.
    for f in ["recurrence/recurrence.py", "code/inference.py", "code/validation.py"]:
        run("primary", f)
    run("primary", "figures/make_figures.py", pass_workspace=False)
    seal("primary")
    run("transfer", "run.py")
    seal("transfer")

    # Cross-check the two regenerated daily lists with a separate allocation implementation.
    independent = work / "verification"
    independent.mkdir()
    with (independent / "independent.json").open("w") as stream:
        subprocess.run(
            [sys.executable, "-B", str(HERE / "src/independent.py"), str(work)],
            cwd=work,
            stdout=stream,
            env=env,
            check=True,
        )
    # Compare workloads and decision timing, then change the weekly calendar.
    for f in (
        "source_verification",
        "ranking_priority",
        "timing",
        "score_audit",
        "capacity_bootstrap",
        "plot_timing",
    ):
        run("capacity", f"code/{f}.py")
    seal("capacity")
    for f in ("reviewer_checks", "weekly_review", "summarise", "plot_calendar"):
        run("calendar", f"code/{f}.py")


def collect_outputs(work):
    """Gather only generated tables, checks and plots. Exclude the source workbook."""
    results = work / "completed"
    for f in sorted((work / "Analysis").rglob("*")):
        if f.suffix not in (".json", ".csv", ".png", ".pdf") or f.name == "manifest.json":
            continue
        new = results / f.relative_to(work / "Analysis")
        new.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, new)
    shutil.copyfile(
        work / "verification/independent.json", results / "capacity/checks/independent.json"
    )
    return results


def verify_results(results, inputs, versions, allow_plot_differences):
    """Compare the new files with the reference run and record how they were made."""
    expected = json.loads((HERE / "expected.json").read_text())
    actual = hashes(results, {".csv", ".png", ".pdf", ".json"})
    diff = [k for k, v in expected.items() if actual.get(k) != v]
    # Small font differences can change the bytes in a plot. The optional
    # exception covers PNG rendering only. Every reference CSV must match.
    if diff:
        if not allow_plot_differences or any(
            not name.endswith(".png") or name not in actual for name in diff
        ):
            raise RuntimeError(
                "Different outputs relative to the reference run: " + ", ".join(diff)
            )
        print("PNG files differ from reference rendering: " + ", ".join(diff), file=sys.stderr)
    source_checks = json.loads(
        (results / "capacity/checks/source_verification.json").read_text()
    )
    assert source_checks["passed"] and len(source_checks["folds"]) == 8
    write(
        results / "manifest.json",
        dict(
            python=platform.python_version(),
            packages=versions,
            inputs={p: digest(inputs / Path(p).name) for p in SOURCES},
            source=hashes(HERE / "src", {".py"}),
            driver_sha256=digest(Path(__file__)),
            output_sha256=actual,
            reference_files_matched=len(expected) - len(diff),
            reference_tables=sum(k.endswith(".csv") for k in expected),
            reference_figures=sum(k.endswith(".png") for k in expected) - len(diff),
            **({"different_renderings": diff} if diff else {}),
        ),
    )
    return actual, len(expected) - len(diff), len(expected)


def save_or_compare(results, out, actual, matched, total):
    """Move a verified run into place, or compare it with a previous run without overwriting."""
    if out.exists():
        other = hashes(out, {".csv", ".png", ".pdf", ".json"})
        if actual != other:
            raise RuntimeError(
                "Existing results differ. Choose a new --output directory to compare."
            )
        print("Verified existing results against a fresh run. No files replaced.")
    else:
        results.rename(out)
    print(
        f"{matched} of {total} reference files matched. Eight fold checks passed. Results in {out}."
    )


def main():
    """Coordinate one replication from private inputs to verified outputs."""
    opts = parse_arguments()
    out = opts.output.expanduser().resolve()
    data = opts.data.expanduser().resolve()
    if not __debug__:
        raise SystemExit("Use python without -O. Scientific checks must be enabled.")
    book = opts.workbook.expanduser().resolve() if opts.workbook else data / SOURCES[0]
    if not book.is_file():
        raise SystemExit("Supply the authorised study workbook. See README.md.")
    if out.is_relative_to(data) or out.is_relative_to(HERE / "src"):
        raise SystemExit("Choose an output folder separate from the inputs and code.")
    versions = {
        p.split("==")[0]: version(p.split("==")[0])
        for p in (HERE / "requirements.txt").read_text().splitlines()
        if "==" in p
    }

    # The temporary directory is removed on both success and failure.
    # Keep its parent private because the study uses actual observations.
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".water_run_", dir=out.parent) as name:
        work = Path(name)
        inputs = work / "Dataset"
        inputs.mkdir()
        prepare_inputs(book, inputs, None if opts.workbook else data / "Processed")
        progress, env = prepare_workspace(work)
        run_analyses(work, progress, env)
        results = collect_outputs(work)
        fingerprints, matched, total = verify_results(
            results, inputs, versions, opts.allow_plot_differences
        )
        save_or_compare(results, out, fingerprints, matched, total)


if __name__ == "__main__":
    main()
