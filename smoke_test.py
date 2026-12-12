"""End-to-end smoke test on synthetic data.

The course workbook cannot be redistributed, so a reviewer without it can still
confirm that the pipeline runs on their machine. This script writes a small
synthetic workbook with the same sheet name and column layout, runs the full
analysis and figure code, and checks that every output is produced and finite.
Nothing here reproduces the report's numbers: it is an installation test.
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

import analyse
import figures

COLUMNS = ["source_sheet", "refrigerant", "refrigerant_original", "T_sat_K", "T_sat_C",
           "P_sat_Pa", "P_sat_MPa", "G_kg_m2s", "q_kW_m2", "Dh_mm", "quality", "h_W_m2K"]


class SmokeTestError(RuntimeError):
    """Raised when the synthetic run does not produce usable outputs."""


def check(condition, message):
    """Fail loudly even under ``python -O``, where asserts are removed."""
    if not condition:
        raise SmokeTestError(message)


def make_frame(rows=240, sources=6, seed=2024):
    """Build a synthetic table with the workbook's layout and plausible ranges."""
    rng = np.random.default_rng(seed)
    blocks = []
    for k in range(sources):
        n = rows // sources + (rows % sources if k == 0 else 0)
        t_c = rng.uniform(0.0, 40.0, n)
        g = rng.uniform(150.0, 700.0, n)
        q = rng.uniform(5.0, 80.0, n)
        dh = rng.uniform(0.5, 3.0, n)
        x = rng.uniform(0.02, 0.95, n)
        h = 1800.0 + 6.0 * q + 3.0 * g + 400.0 * x - 300.0 * dh + rng.normal(0.0, 600.0, n)
        blocks.append(pd.DataFrame({
            "source_sheet": f"Sheet{k + 1}",
            "refrigerant": "R134a",
            "refrigerant_original": "R134a",
            "T_sat_K": t_c + 273.15,
            "T_sat_C": t_c,
            "P_sat_Pa": 1e5 + 2.0e4 * t_c,
            "P_sat_MPa": (1e5 + 2.0e4 * t_c) / 1e6,
            "G_kg_m2s": g,
            "q_kW_m2": q,
            "Dh_mm": dh,
            "quality": x,
            "h_W_m2K": np.maximum(h, 300.0),
        }))
    return pd.concat(blocks, ignore_index=True)[COLUMNS]


def write_workbook(frame, path):
    """Write the sheet with the marker row on top and field names on row 2."""
    frame.to_excel(path, sheet_name="All_Data", index=False, startrow=1)
    book = load_workbook(path)
    sheet = book["All_Data"]
    sheet["A1"] = "x"
    sheet["L1"] = "y"
    book.save(path)


def main(workdir=None):
    """Run analysis and figures on synthetic data and check the outputs."""
    if workdir is not None:
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        run(workdir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(Path(tmp))
    print("SMOKE TEST PASS: synthetic workbook ran through analysis and figures.")


def run(tmp):
    """Exercise the whole pipeline inside ``tmp``.

    Outputs go to ``synthetic_results`` so that pointing ``--workdir`` at a real
    working directory can never overwrite a genuine ``results/`` folder.
    """
    workbook = tmp / "synthetic_boiling_data.xlsx"
    frame = make_frame()
    write_workbook(frame, workbook)

    out = tmp / "synthetic_results"
    analyse.main(workbook, out)

    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    figures.sources_dumbbell(metrics, out / "figure1_sources.png")
    figures.quality_bars(metrics, out / "figure2_quality.png")
    figures.predictions_scatter(out / "figure3_predictions.png", out / "predictions.csv")

    check(metrics["retained"] == len(frame),
          f"retained {metrics['retained']} rows, expected {len(frame)}")
    for key in ("grouped", "random"):
        check(all(np.isfinite(metrics[key]["mae"])), f"non-finite MAE under '{key}'")
    check(np.isfinite(metrics["bootstrap"]["median"]), "bootstrap median is not finite")
    check(len(metrics["loso"]) == frame.source_sheet.nunique(),
          "leave-one-source-out group count differs from the synthetic sources")

    produced = ["metrics.json", "predictions.csv", "figure1_sources.png",
                "figure2_quality.png", "figure3_predictions.png"]
    for name in produced:
        path = out / name
        check(path.exists() and path.stat().st_size > 0, f"{name} missing or empty")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, default=None,
                        help="keep outputs here instead of a temporary directory")
    main(parser.parse_args().workdir)
