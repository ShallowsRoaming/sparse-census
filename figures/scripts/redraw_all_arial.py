"""Rebuild the manuscript figures in Arial while retaining their original page dimensions."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import pymupdf
from PIL import Image
from pypdf import PdfReader, PdfWriter, Transformation

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT / 'source/figures'
SCRIPTS = ('redraw_main.py', 'redraw_supplement.py', 'redraw_full136_intervals.py',
           'redraw_candidate_set_sensitivity.py', 'redraw_special.py')


def normalize_pdf(source, reference, destination):
    old, new = PdfReader(reference), PdfReader(source)
    assert len(old.pages) == len(new.pages) == 1
    original, rendered = old.pages[0].mediabox, new.pages[0].mediabox
    width, height = float(original.width), float(original.height)
    rendered_width, rendered_height = float(rendered.width), float(rendered.height)
    if abs(width - rendered_width) < .001 and abs(height - rendered_height) < .001:
        shutil.copyfile(source, destination)
        return
    scale = min(width / rendered_width, height / rendered_height)
    offset_x = (width - scale * rendered_width) / 2
    offset_y = (height - scale * rendered_height) / 2
    writer = PdfWriter()
    writer.pdf_header = new.pdf_header
    page = writer.add_blank_page(width, height)
    page.merge_transformed_page(new.pages[0], Transformation().scale(scale).translate(offset_x, offset_y))
    with destination.open('wb') as stream:
        writer.write(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Choose an empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='census-figures-') as temporary:
        work = Path(temporary)
        for folder in ('data', 'evidence'):
            shutil.copytree(ROOT / folder, work / folder)
        built = work / 'source/figures'
        built.mkdir(parents=True)
        for name in (*SCRIPTS, 'figure_style.py'):
            shutil.copyfile(ROOT / name, work / name)
        env = dict(os.environ, MPLBACKEND='Agg')
        for script in SCRIPTS:
            print(f'Rendering {script}', flush=True)
            subprocess.run([sys.executable, str(work / script)], env=env, check=True)
        for reference in sorted(ORIGINAL.glob('*.pdf')):
            regenerated = built / reference.name
            destination = output / reference.name
            if regenerated.exists():
                normalize_pdf(regenerated, reference, destination)
                old_png = reference.with_suffix('.png')
                dpi = 600
                if old_png.exists():
                    with Image.open(old_png) as image:
                        dpi = round(image.info.get('dpi', (600, 600))[0])
                with pymupdf.open(destination) as doc:
                    doc[0].get_pixmap(dpi=dpi, alpha=False).save(destination.with_suffix('.png'))
                svg = regenerated.with_suffix('.svg')
                if svg.exists():
                    shutil.copyfile(svg, destination.with_suffix('.svg'))
            else:
                # These already use Arial and retain their original renderings.
                if reference.stem not in ('margin_correlations', 'error_performance_profiles'):
                    raise FileNotFoundError(f'Plot generation missing for {reference.name}')
                for file in ORIGINAL.glob(reference.stem + '.*'):
                    shutil.copyfile(file, output / file.name)
            with pymupdf.open(destination) as doc:
                fonts = [font[3] for font in doc[0].get_fonts(full=True)]
                if not fonts or any('Arial' not in font and 'STIX' not in font for font in fonts):
                    raise ValueError(f'Unexpected fonts in {reference.name}: {fonts}')
                print(f'{reference.name}: {", ".join(fonts)}', flush=True)


if __name__ == '__main__':
    main()
