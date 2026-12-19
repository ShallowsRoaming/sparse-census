"""Rebuild the current paper figures from archived statistics and verified inputs."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import re

import pymupdf

from visual_inputs import prepare_visual_inputs
from scripts.redraw_all_arial import normalize_pdf


SCRIPTS = (
    "plot_main_results.py",
    "plot_supplement_results.py",
    "plot_paired_intervals.py",
    "plot_candidate_set_sensitivity.py",
    "plot_special.py",
)


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "figures" / "generated")
    parser.add_argument("--config", type=Path, help="Local frozen configuration for the three qualitative figures")
    args = parser.parse_args()
    output = args.output.resolve()

    results = root / "results"
    references = root / "paper/source/figures"
    active = set()
    for name in ("main.tex", "supplement.tex"):
        source = (references.parent / name).read_text(encoding="utf-8")
        active.update(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^}]+\.pdf)\}", source))
    qualitative = {"qualitative_m1.pdf", "qualitative_kitti.pdf", "playroom_pixel_costs.pdf"}
    expected = active if args.config else active - qualitative
    if output.exists() and any(output.iterdir()):
        parser.error("Choose an empty output directory")
    with tempfile.TemporaryDirectory(prefix="census_figures_") as temporary:
        work = Path(temporary)
        # The original figure environment uses ASCII minus signs for numeric ticks.
        # The selected-panel script explicitly sets its own symbol conventions.
        matplotlib_rc = work / "matplotlibrc"
        matplotlib_rc.write_text("axes.unicode_minus: False\n", encoding="utf-8")
        env = dict(
            os.environ,
            MPLBACKEND="Agg",
            MPLCONFIGDIR=str(work / "matplotlib-cache"),
            MATPLOTLIBRC=str(matplotlib_rc),
        )
        shutil.copytree(results / "paper_tables", work / "data")
        shutil.copytree(results / "margin_statistics", work / "evidence")
        candidate_data = work / "data" / "candidate_set_sampling"
        candidate_data.mkdir()
        shutil.copyfile(
            results / "candidate_sets" / "paired_decrease_by_set.csv",
            candidate_data / "paired_decrease_by_candidate.csv",
        )
        built = work / "source" / "figures"
        built.mkdir(parents=True)
        if args.config:
            prepare_visual_inputs(args.config, work / "data")
        shutil.copyfile(root / "figures/scripts/figure_style.py", work / "figure_style.py")

        for name in SCRIPTS:
            script = work / name
            shutil.copyfile(root / "figures" / "scripts" / name, script)
            flags = ["--statistics-only"] if name == "plot_special.py" and not args.config else []
            subprocess.run([sys.executable, str(script), *flags], cwd=work, env=env, check=True)

        if {p.name for p in built.glob("*.pdf")} != expected:
            raise ValueError(f"Generated figures differ from the current manuscript: {sorted(expected)}")
        output.mkdir(parents=True, exist_ok=True)
        for name in sorted(expected):
            destination = output / name
            normalize_pdf(built / name, references / name, destination)
            with pymupdf.open(destination) as doc:
                fonts = doc[0].get_fonts(full=True)
                if not fonts or any("Arial" not in font[3] for font in fonts):
                    raise ValueError(f"Unexpected font in {name}")
                doc[0].get_pixmap(dpi=600, alpha=False).save(destination.with_suffix(".png"))
            svg = (built / name).with_suffix(".svg")
            if svg.exists():
                shutil.copyfile(svg, destination.with_suffix(".svg"))
        print(f"Wrote {len(expected)} PDF figures to {output}")


if __name__ == "__main__":
    main()
