"""Compare reproduced aggregate metrics with the verified reference run.

Every mismatch is collected and reported, and the script exits with status 1
if any value differs, so it is safe to use in a pipeline and unaffected by
``python -O``.
"""
import argparse
import json
import math
from pathlib import Path

REL_TOL = 1e-8
ABS_TOL = 1e-6


def compare(actual, expected, path="root", bad=None):
    """Append a description of every mismatch between actual and expected."""
    if bad is None:
        bad = []
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            bad.append(f"{path}: expected object, got {type(actual).__name__}")
            return bad
        for key in sorted(set(expected) - set(actual)):
            bad.append(f"{path}: missing key '{key}'")
        for key in sorted(set(actual) - set(expected)):
            bad.append(f"{path}: unexpected key '{key}'")
        for key in expected:
            if key in actual:
                compare(actual[key], expected[key], f"{path}.{key}", bad)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            bad.append(f"{path}: list length or type differs from reference")
            return bad
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{path}[{i}]", bad)
    elif isinstance(expected, bool) or not isinstance(expected, (int, float)):
        if actual != expected:
            bad.append(f"{path}: {actual!r} != {expected!r}")
    else:
        try:
            ok = math.isclose(actual, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL)
        except TypeError:
            ok = False
        if not ok:
            bad.append(f"{path}: {actual!r} != {expected!r}")
    return bad


def main(metrics_path):
    """Load both metric files, report mismatches, and set the exit status."""
    reference = Path(__file__).with_name("reference_metrics.json")
    actual = json.loads(metrics_path.read_text(encoding="utf-8"))
    expected = json.loads(reference.read_text(encoding="utf-8"))
    bad = compare(actual, expected)
    if bad:
        print(f"FAIL: {len(bad)} value(s) differ from reference_metrics.json")
        for line in bad[:20]:
            print("  " + line)
        if len(bad) > 20:
            print(f"  ... and {len(bad) - 20} more")
        print("Check the workbook SHA-256 before interpreting any difference.")
        raise SystemExit(1)
    print("PASS: all metrics match the verified reference within tolerance.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, help="results/metrics.json")
    args = parser.parse_args()
    main(args.metrics)
