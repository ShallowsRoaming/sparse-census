"""Render the current manuscript figures in an isolated workspace."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
import pymupdf

ROOT = Path(__file__).resolve().parents[1]


def playroom(path):
    with (ROOT / "configs/dataset_inputs.csv").open(encoding="utf-8-sig") as stream:
        row = next(
            r
            for r in csv.DictReader(stream)
            if r["dataset"] == "M1" and r["scene"] == "Playroom"
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["left_sha256"]:
        raise ValueError("Expected the official Middlebury trainingQ/Playroom/im0.png")
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures/generated")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--playroom",
        type=Path,
        help="Middlebury trainingQ/Playroom/im0.png for Figure S4",
    )
    inputs.add_argument(
        "--config", type=Path, help="Local dataset configuration for Figure S4"
    )
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Choose an empty output directory")
    image = args.playroom
    if args.config:
        sys.path.insert(0, str(ROOT / "experiments"))
        from paper_unified import protocol

        cfg = protocol.read_json(args.config)
        protocol.check_config(cfg)
        data = cfg["datasets"]["M1"]
        image = Path(
            protocol.resolve(
                data, next(s for s in data["scenes"] if s["id"] == "Playroom"), "left"
            )
        )
    with tempfile.TemporaryDirectory(prefix="census_plots_") as temp:
        work = Path(temp)
        results = ROOT / "results"
        shutil.copytree(results / "paper_tables", work / "data")
        shutil.copytree(results / "margin_statistics", work / "evidence")
        shutil.copyfile(
            results / "candidate_sets/paired_decrease_by_set.csv",
            work / "data/paired_decrease_by_candidate.csv",
        )
        shutil.copyfile(
            results / "visual_cases/visual_cases.json", work / "data/visual_cases.json"
        )
        if image:
            np.savez_compressed(work / "data/Playroom_rgb.npz", rgb=playroom(image))
        scripts = ROOT / "figures/scripts"
        targets = ["patterns", "framework", "draw_main", "draw_supplement"]
        for name in targets + ["trajectory", "figure_style", "rcvd_style"]:
            shutil.copyfile(scripts / (name + ".py"), work / (name + ".py"))
        env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(work / "cache"))
        for name in targets:
            subprocess.run(
                [sys.executable, work / (name + ".py")], cwd=work, env=env, check=True
            )
        built = work / "figures"
        expected = {p.name for p in (ROOT / "paper/source").glob("Figure_*.pdf")}
        if not image:
            expected.remove("Figure_S04.pdf")
        if {p.name for p in built.glob("*.pdf")} != expected:
            raise ValueError("Unexpected figure list")
        for name in sorted(expected):
            with pymupdf.open(built / name) as d:
                if not d[0].get_fonts() or any(
                    "Arial" not in x[3] for x in d[0].get_fonts()
                ):
                    raise ValueError(f"Check fonts in {name}")
        shutil.copytree(built, out, dirs_exist_ok=True)
        print(f"Wrote {len(expected)} PDFs to {out}")
        if not image:
            print("To include S4, pass --playroom or --config.")


if __name__ == "__main__":
    main()
