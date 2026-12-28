#!/usr/bin/env python3
"""Runs the reference programs again and compares their scores with the committed ones.

    scripts/check-goldens.py            # every metric
    scripts/check-goldens.py ssim cvvdp # some of them
    scripts/check-goldens.py --no-octave # what needs no Octave

The generators print the tables of tests/*_reference.rs. This script runs them and fails if

- a score differs from the committed one by more than one unit in its last printed digit
  (CVVDP's single-precision scores may also move to the next single-precision number),
- a committed table or a row of it is printed by no generator, or the reverse, or
- a generator writes a fixture that differs from the committed one.

It needs what the generators need: uv, and for some Octave with its image package, or CMake
and a C++ compiler. The C++ tools print these digits only on a CPU with fused multiply-add.
.github/workflows/goldens.yml runs it every month.
"""

import argparse
import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Metric -> its test file and its generators. The authors' own code comes first; a second
# generator is an independent implementation that has to print the same scores.
METRICS = {
    "ssim": ("ssim", ["gen-ssim-goldens.sh"]),
    "ms-ssim": ("ms_ssim", ["gen-msssim-goldens.sh", "gen-msssim-goldens.py"]),
    "iw-ssim": ("iw_ssim", ["gen-iwssim-goldens.sh", "gen-iwssim-goldens.py"]),
    "psnr-hvs-m": ("psnr_hvs_m", ["gen-psnrhvs-goldens.sh", "gen-psnrhvs-goldens.py"]),
    "ciede2000": ("ciede2000", ["gen-ciede2000-goldens.py"]),
    "delta-e-itp": ("delta_e_itp", ["gen-delta-e-itp-goldens.py"]),
    "pu21": ("pu21", ["gen-pu21-goldens.sh"]),
    "cvvdp": ("cvvdp", ["gen-cvvdp-goldens.py"]),
    "ssimulacra2": ("ssimulacra2", ["gen-ssimulacra2-goldens.sh"]),
    "butteraugli": ("butteraugli", ["gen-butteraugli-goldens.sh"]),
}
OCTAVE = {"gen-ssim-goldens.sh", "gen-msssim-goldens.sh", "gen-iwssim-goldens.sh",
          "gen-psnrhvs-goldens.sh", "gen-pu21-goldens.sh"}

# Metric -> the decimals of the scores that its reference computes in single precision. Those
# of CVVDP are near 10, where neighboring numbers are 1e-6 apart, ten units in the last of
# the 7 decimals. That is the least they can move by, and runs on GitHub have differed by it.
SINGLE_PRECISION = {"cvvdp": 7}

TABLE = re.compile(r"^const (\w+): &\[\(&str, (?:f64|\[f64; \d+\])[^=]*= &\[\n(.*?)^\];", re.M | re.S)
ROW = re.compile(r'\(\s*"([^"]+)",([^()]*)\)', re.S)
NUMBER = re.compile(r"-?\d[\d_]*\.?\d*(?:e-?\d+)?")


def tables(text):
    """`{table: {case: [numbers as they are written]}}`"""
    return {
        name: {case: NUMBER.findall(numbers) for case, numbers in ROW.findall(body)}
        for name, body in TABLE.findall(text)
    }


def decimals(number):
    return len(number.partition(".")[2])


def tolerance(metric, number):
    last_digit = 10.0 ** -decimals(number)
    if decimals(number) != SINGLE_PRECISION.get(metric):
        return last_digit
    _, exponent = math.frexp(float(number))
    return last_digit + 2.0 ** (exponent - 24)


def compare(metric, committed, printed):
    """The problems with what one generator printed, and the largest difference."""
    problems, largest = [], 0.0
    for name, rows in printed.items():
        want = committed.get(name, {})
        if rows.keys() != want.keys():
            problems.append(f"{name}: other cases: {sorted(rows.keys() ^ want.keys())}")
        for case in rows.keys() & want.keys():
            if len(rows[case]) != len(want[case]) or not rows[case]:
                problems.append(f"{name} {case}: {rows[case]} for {want[case]}")
                continue
            for new, old in zip(rows[case], want[case]):
                delta = abs(float(new) - float(old))
                largest = max(largest, delta)
                # The 1.001 is for the rounding of the subtraction.
                if delta > tolerance(metric, old) * 1.001:
                    problems.append(f"{name} {case}: {new}, but {old} is committed")
    return problems, largest


def fixtures_changed():
    status = ["git", "status", "--porcelain", "--", "tests/fixtures"]
    return subprocess.run(status, cwd=ROOT, check=True, capture_output=True, text=True).stdout


def check(metric, no_octave):
    test, generators = METRICS[metric]
    committed = tables((ROOT / f"tests/{test}_reference.rs").read_text())
    failed = not committed
    missing, skipped = set(committed), False
    for generator in generators:
        if no_octave and generator in OCTAVE:
            print(f"SKIP {metric}: {generator} needs Octave")
            skipped = True
            continue
        command = ["uv", "run"] if generator.endswith(".py") else []
        run = subprocess.run(
            [*command, ROOT / "scripts" / generator], cwd=ROOT, stdout=subprocess.PIPE, text=True
        )
        printed = tables(run.stdout)
        problems, largest = compare(metric, committed, printed)
        if run.returncode != 0:
            problems.append(f"exit status {run.returncode}")
        if not printed:
            problems.append("it printed no table")
        missing -= printed.keys()
        scores = sum(len(numbers) for rows in printed.values() for numbers in rows.values())
        verdict = "FAIL" if problems else "ok  "
        print(
            f"{verdict} {metric}: {generator}, {scores} scores, largest difference {largest:.1e}",
            flush=True,
        )
        for problem in problems:
            print(f"     {problem}")
        failed |= bool(problems)
    if missing and not skipped:
        print(f"FAIL {metric}: no generator prints {sorted(missing)}")
        failed = True
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("metric", nargs="*", help=", ".join(METRICS))
    parser.add_argument("--no-octave", action="store_true")
    args = parser.parse_args()
    if unknown := set(args.metric) - METRICS.keys():
        parser.error(f"unknown: {sorted(unknown)}")
    if fixtures_changed():
        sys.exit("tests/fixtures has uncommitted changes; commit or undo them first")
    failed = [m for m in args.metric or METRICS if check(m, args.no_octave)]
    if changed := fixtures_changed():
        sys.exit(f"FAIL the generators changed fixtures:\n{changed}")
    if failed:
        sys.exit(f"FAIL {', '.join(failed)}")


if __name__ == "__main__":
    main()
