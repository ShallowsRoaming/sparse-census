"""Prepare optional native dependencies from the reader's downloaded archives."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
from zipfile import ZipFile

from score_kitti import prepare_scoring_source, protocol

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / 'experiments/kaggle_backend_study'
OFFICIAL = ROOT / 'experiments/kaggle_objective_study/official'


def prepare_trws(archive):
    vendor = BACKEND / 'vendor'
    expected = protocol.read_json(vendor / 'PROVENANCE.json')
    if protocol.file_hash(archive) != expected['sha256']:
        raise ValueError('TRW-S archive differs from the recorded version 1.3 distribution')
    with ZipFile(archive) as source:
        for name, fingerprint in expected['files'].items():
            target = vendor / name
            data = source.read(name)
            import hashlib
            if hashlib.sha256(data).hexdigest() != fingerprint:
                raise ValueError(f'TRW-S checksum mismatch: {name}')
            if target.exists() and target.read_bytes() != data:
                raise ValueError(f'Existing dependency differs: {target}')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    print(f'TRW-S: verified {len(expected["files"])} files')


def prepare_kitti(devkit, pngpp):
    if not (pngpp / 'png++/png.hpp').is_file():
        raise ValueError('--pngpp-include must contain png++/png.hpp')
    OFFICIAL.mkdir(parents=True, exist_ok=True)
    prepare_scoring_source(devkit, OFFICIAL, OFFICIAL / 'cpp')
    shutil.copytree(pngpp / 'png++', OFFICIAL / 'include/png++', dirs_exist_ok=True)
    print(f'KITTI: verified official scoring source in {OFFICIAL}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kitti-devkit', type=Path)
    parser.add_argument('--pngpp-include', type=Path)
    parser.add_argument('--trws-zip', type=Path)
    args = parser.parse_args()
    if bool(args.kitti_devkit) != bool(args.pngpp_include) or not (args.kitti_devkit or args.trws_zip):
        parser.error('Supply --trws-zip and/or both --kitti-devkit and --pngpp-include')
    if args.kitti_devkit:
        prepare_kitti(args.kitti_devkit, args.pngpp_include)
    if args.trws_zip:
        prepare_trws(args.trws_zip)


if __name__ == '__main__':
    main()
