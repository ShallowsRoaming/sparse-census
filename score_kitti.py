"""Rescore saved KITTI WTA predictions using the reader's official development kit."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'experiments'))
from paper_unified import protocol

PROVENANCE = ROOT / 'experiments/paper_results_20261103/official_kitti/PROVENANCE.json'
CPP_PREFIX = '''#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include "io_disp.h"
#include "io_integer.h"
using namespace std;
#define ABS_THRESH 3.0
#define REL_THRESH 0.05
'''
CPP_ADAPTER = '''
extern "C" int score(const float* gt,const float* pred,int w,int h,int png_mode,const char* roundtrip,long long* out) {
 try {
  DisparityImage G(gt,w,h), D(pred,w,h); IntegerImage O(w,h);
  if(png_mode) {
   if(roundtrip && roundtrip[0]) { D.write(roundtrip); D.read(roundtrip); }
   else for(int i=0;i<w*h;i++) D.data()[i]=((uint16_t)max(D.data()[i]*256.0f,1.0f))/256.0f;
  }
  DisparityImage I(D); I.interpolateBackground();
  vector<float> e=disparityErrorsOutlier(G,D,I,O);
  out[0]=(long long)e[8];out[1]=(long long)e[9];out[2]=(long long)e[10];out[3]=(long long)e[11];
  return 0;
 } catch(...) {return 1;}
}
'''


def checked_sha(value, expected, label):
    if hashlib.sha256(value).hexdigest() != expected:
        raise ValueError(f'SHA-256 mismatch: {label}')


def prepare_scoring_source(devkit, work, headers=None):
    expected = protocol.read_json(PROVENANCE)
    if protocol.file_hash(devkit) != expected['zip_sha256']:
        raise ValueError(f'Expected the KITTI scene-flow development kit recorded in {PROVENANCE}')
    members = ('io_disp.h', 'io_integer.h', 'log_colormap.h')
    headers = work if headers is None else headers
    headers.mkdir(parents=True, exist_ok=True)
    with ZipFile(devkit) as archive:
        original = archive.read('devkit/cpp/evaluate_scene_flow.cpp')
        for name in members:
            (headers / name).write_bytes(archive.read(f'devkit/cpp/{name}'))
    checked_sha(original, expected['official_cpp_sha256'], 'KITTI evaluate_scene_flow.cpp')
    source = original.decode('utf-8').replace('\r\n', '\n')
    routine = source[source.index('vector<float> disparityErrorsOutlier'):source.index('vector<float> flowErrorsOutlier')]
    checked_sha(routine.encode(), expected['unchanged_function_sha256'], 'KITTI disparityErrorsOutlier')
    # The historical adapter was generated on Windows and hashed with CRLF.
    adapter = (CPP_PREFIX + routine + CPP_ADAPTER).replace('\n', '\r\n').encode()
    checked_sha(adapter, expected['adapter_sha256'], 'generated scoring adapter')
    (work / 'official_adapter.cpp').write_bytes(adapter)
    if headers != work:
        (headers / 'evaluate_scene_flow.cpp').write_bytes(original)
        shutil.copyfile(PROVENANCE, work / 'PROVENANCE.json')


def compile_scoring(devkit, include, compiler, work):
    prepare_scoring_source(devkit, work)
    flags = ['-D__STDC_LIB_EXT1__=1'] if os.name == 'nt' else ['-fPIC']
    library = work / ('official.dll' if os.name == 'nt' else 'official.so')
    if os.name == 'nt':
        shutil.copytree(include / 'png++', work / 'png++')
        include = work
    subprocess.run([compiler, '-std=c++11', '-O3', '-shared', *flags, '-I', str(include),
                    str(work / 'official_adapter.cpp'), '-o', str(library), '-lpng'], check=True)
    return library


def score_scene(config, folder, record_path, score):
    scene_id = record_path.stem
    scene = next((entry for entry in config['datasets']['KITTI']['scenes'] if entry['id'] == scene_id), None)
    if scene is None:
        raise ValueError(f'Unknown KITTI scene: {scene_id}')
    gt_pin = config['input_manifest'][f'KITTI/{scene_id}/gt']
    if protocol.file_hash(gt_pin['path']) != gt_pin['sha256']:
        raise ValueError(f'KITTI ground truth changed: {scene_id}')
    with Image.open(gt_pin['path']) as image:
        raw = np.asarray(image, dtype=np.float32) / 256
    gt = np.ascontiguousarray(np.where(raw > 0, raw, -1), dtype=np.float32)
    expected_valid = np.count_nonzero(gt > 0)
    record = protocol.read_json(record_path)
    if record['smoke'] or not record['rows']:
        raise ValueError(f'Expected formal KITTI prediction rows: {record_path}')
    for row in record['rows']:
        identity = row['config_sha256'], row['dataset'], row['scene_id'], str(row['fold_id'])
        if identity != (config['config_sha256'], 'KITTI', scene_id, str(scene['fold'])):
            raise ValueError(f'KITTI prediction record does not match the local configuration: {record_path}')
        name = row['prediction_file']
        if Path(name).name != name:
            raise ValueError(f'Expected a prediction filename: {name}')
        path = folder / name
        if protocol.file_hash(path) != row['prediction_file_sha256']:
            raise ValueError(f'Prediction changed: {path}')
        pred = np.ascontiguousarray(np.load(path, allow_pickle=False), dtype=np.float32)
        if pred.shape != gt.shape or not np.isfinite(pred).all() or pred.min() < 0 or pred.max() > 255:
            raise ValueError(f'Unexpected values or dimensions in {path}')
        counts = np.zeros(4, dtype=np.int64)
        if score(gt.ctypes.data, pred.ctypes.data, pred.shape[1], pred.shape[0], 1, b'', counts.ctypes.data):
            raise RuntimeError(f'Official scoring returned an error for {path}')
        if counts[1] != expected_valid or counts[1] != row['valid_pixels']:
            raise ValueError(f'Unexpected number of KITTI evaluation pixels in {path}')
        yield {**row, 'official_png_bad': int(counts[0]), 'official_png_valid': int(counts[1])}


def rescore(config, runs, args, library):
    score = library.score
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    score.argtypes = [pointer, pointer, integer, integer, integer, ctypes.c_char_p, pointer]
    score.restype = integer
    with TemporaryDirectory(prefix='.kitti-score-', dir=args.out.parent) as directory:
        staged = Path(directory) / args.out.name
        seen = set()
        with staged.open('w', encoding='utf-8', newline='') as stream:
            writer = None
            for run in runs:
                folder = run / 'evaluation'
                files = sorted(folder.glob('*.json'))
                if not files:
                    raise ValueError(f'No evaluation JSON records in {folder}')
                for path in files:
                    if path.stem in seen:
                        raise ValueError(f'Duplicate KITTI scene: {path.stem}')
                    seen.add(path.stem)
                    for row in score_scene(config, folder, path, score):
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    print(f'{path.stem}: scored ({len(seen)} scenes)', flush=True)
        staged.rename(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--runs', type=Path, nargs='+', required=True, help='KITTI fold run directories')
    parser.add_argument('--devkit', type=Path, required=True, help='official devkit_scene_flow.zip')
    parser.add_argument('--pngpp-include', type=Path, required=True, help='parent directory of png++/png.hpp')
    parser.add_argument('--cxx', default='g++')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f'Choose a new output CSV path: {args.out}')
    compiler = shutil.which(args.cxx)
    if not compiler or not (args.pngpp_include / 'png++/png.hpp').is_file():
        parser.error('The C++ compiler and png++ headers are required (with libpng development files).')
    config = protocol.read_json(args.config)
    protocol.check_config(config)
    if 'KITTI' not in config['datasets']:
        parser.error('The local configuration does not include KITTI')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        work = Path(stack.enter_context(TemporaryDirectory(prefix='census-kitti-')))
        if os.name == 'nt':
            stack.enter_context(os.add_dll_directory(str(Path(compiler).resolve().parent)))
        library = ctypes.CDLL(str(compile_scoring(args.devkit, args.pngpp_include.resolve(), compiler, work)))
        if os.name == 'nt':
            from _ctypes import FreeLibrary
            stack.callback(FreeLibrary, library._handle)
        rescore(config, args.runs, args, library)


if __name__ == '__main__':
    main()
