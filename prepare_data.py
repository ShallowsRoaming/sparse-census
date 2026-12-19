"""Verify downloaded benchmark inputs and freeze a local copy of the paper protocol."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / 'configs'
sys.path.insert(0, str(ROOT / 'experiments'))
from paper_unified import protocol
from paper_unified.vendor.mb_io import read_pfm

M2_SOURCE_FILES = {'left': 'im0.png', 'right': 'im1.png', 'gt': 'disp0.pfm'}


def require_hash(path, expected, label):
    if not path.is_file():
        raise FileNotFoundError(f'{label}: missing {path}')
    actual = protocol.file_hash(path)
    if actual != expected:
        raise ValueError(f'{label}: SHA-256 mismatch for {path}\nExpected {expected}\nFound    {actual}')


def verify_m2_rgb(path, expected, label):
    if not path.is_file():
        raise FileNotFoundError(f'{label}: missing {path}')
    with Image.open(path) as image:
        if image.mode == 'RGB' and protocol.array_hash(np.asarray(image)) == expected:
            return
    raise ValueError(f'{label}: decoded RGB samples differ from the frozen input ({path})')


def find_m2_scene(root, scene_id):
    direct = root / f'{scene_id}-perfect'
    nested = root / scene_id / direct.name
    for folder in (direct, nested):
        if all((folder / name).is_file() for name in M2_SOURCE_FILES.values()):
            return folder
    raise FileNotFoundError(f'M2/{scene_id}: expected im0.png, im1.png and disp0.pfm in {direct} or {nested}')


def verify_prepared_scene(root, dataset, scene, manifest, m2_pixels):
    for role in ('left', 'right', 'gt'):
        key = f'{dataset}/{scene["id"]}/{role}'
        path = root / scene[role]
        if dataset == 'M2' and role != 'gt':
            verify_m2_rgb(path, m2_pixels[key], key)
        else:
            require_hash(path, manifest[key]['sha256'], key)


def convert_m2_scene(source, work, scene, metadata):
    height, width = metadata['source_hw']
    q_height, q_width = metadata['quarter_hw']
    if (height // 4, width // 4) != (q_height, q_width):
        raise ValueError(f'M2/{scene["id"]}: inconsistent source and quarter dimensions')
    for role in ('left', 'right'):
        with Image.open(source / M2_SOURCE_FILES[role]) as image:
            if image.size != (width, height) or image.mode != 'RGB':
                raise ValueError(f'M2/{scene["id"]}/{role}: unexpected source dimensions or mode')
            image.resize((q_width, q_height), Image.Resampling.BILINEAR).save(work / scene[role])
    disparity, _ = read_pfm(source / M2_SOURCE_FILES['gt'])
    if disparity.shape != (height, width):
        raise ValueError(f'M2/{scene["id"]}: unexpected disparity dimensions')
    rows = np.arange(q_height) * height // q_height
    cols = np.arange(q_width) * width // q_width
    disparity_q = disparity[np.ix_(rows, cols)] * np.float32(0.25)
    with (work / scene['gt']).open('wb') as stream:
        stream.write(f'Pf\n{q_width} {q_height}\n-1.000000\n'.encode('ascii'))
        stream.write(np.flipud(disparity_q).astype('<f4').tobytes())


def prepare_m2(source, target, scenes, manifest, m2_pixels):
    if source.resolve() == target.resolve():
        raise ValueError('Choose distinct source and output directories for M2')
    metadata = {row['scene']: row for row in protocol.read_json(CONFIGS / 'm2_conversion_verification.json')['scenes']}
    sources = {}
    for scene in scenes:
        scene_id = scene['id']
        folder = find_m2_scene(source, scene_id)
        sources[scene_id] = folder
        for role, name in M2_SOURCE_FILES.items():
            require_hash(folder / name, metadata[scene_id]['files'][role]['source_sha256'], f'M2 source/{scene_id}/{role}')
    target.mkdir(parents=True, exist_ok=True)
    for scene in scenes:
        scene_id = scene['id']
        destination = target / scene_id
        if destination.exists():
            verify_prepared_scene(target, 'M2', scene, manifest, m2_pixels)
            continue
        with TemporaryDirectory(prefix='.m2-', dir=target) as temporary:
            work = Path(temporary)
            (work / scene_id).mkdir()
            convert_m2_scene(sources[scene_id], work, scene, metadata[scene_id])
            verify_prepared_scene(work, 'M2', scene, manifest, m2_pixels)
            (work / scene_id).rename(destination)
        print(f'M2/{scene_id}: converted and verified', flush=True)


def prepare(args):
    if args.out.exists():
        raise FileExistsError(f'Choose a new path for the local configuration: {args.out}')
    archived = protocol.read_json(CONFIGS / 'formal_protocol_frozen.json')
    protocol.check_config(archived)
    roots = {'M1': args.m1, 'KITTI': args.kitti, 'M2': args.m2 or args.m2_output}
    manifest = archived['input_manifest']
    m2_pixels = protocol.read_json(CONFIGS / 'm2_rgb_fingerprints.json') if roots['M2'] else {}
    datasets = {}
    for dataset, root in roots.items():
        if root is None:
            continue
        data = archived['datasets'][dataset]
        scenes = data['scenes']
        if dataset == 'M2' and args.m2_source:
            prepare_m2(args.m2_source, root, scenes, manifest, m2_pixels)
        else:
            for scene in scenes:
                verify_prepared_scene(root, dataset, scene, manifest, m2_pixels)
        datasets[dataset] = {**data, 'root': str(root.resolve())}
        print(f'{dataset}: verified {len(scenes)} image pairs and their ground truth', flush=True)
    draft = {key: value for key, value in archived.items()
             if key not in ('config_sha256', 'input_manifest', 'source_manifest')}
    draft.update(status='DRAFT', datasets=datasets)
    frozen = protocol.freeze(draft, args.out)
    print(f'Frozen local configuration: {args.out.resolve()} ({len(frozen["input_manifest"])} files)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--m1', type=Path, required=True, help='extracted MiddEval3/trainingQ directory')
    parser.add_argument('--kitti', type=Path, help='extracted KITTI 2015 training directory')
    m2 = parser.add_mutually_exclusive_group()
    m2.add_argument('--m2-source', type=Path, help='directory containing extracted M2 *-perfect directories')
    m2.add_argument('--m2', type=Path, help='previously converted M2 directory')
    parser.add_argument('--m2-output', type=Path, help='output directory when --m2-source is used')
    parser.add_argument('--out', type=Path, required=True, help='new local frozen configuration JSON')
    args = parser.parse_args()
    if bool(args.m2_source) != bool(args.m2_output):
        parser.error('--m2-source and --m2-output must be supplied together')
    try:
        prepare(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
