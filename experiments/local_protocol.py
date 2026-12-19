"""Verify that a relocated configuration preserves the published experiment protocol."""
from pathlib import Path

import numpy as np
from PIL import Image

from paper_unified import protocol

ROOT = Path(__file__).resolve().parent.parent


def load_local_config(path):
    config = protocol.read_json(path)
    protocol.check_config(config)
    archived = protocol.read_json(ROOT / 'configs/formal_protocol_frozen.json')
    excluded = {'datasets', 'config_sha256', 'input_manifest'}
    for key, value in archived.items():
        if key not in excluded and config.get(key) != value:
            raise ValueError(f'Published protocol setting changed: {key}')
    pixels = protocol.read_json(ROOT / 'configs/m2_rgb_fingerprints.json')
    for dataset, data in config['datasets'].items():
        if data['scenes'] != archived['datasets'][dataset]['scenes']:
            raise ValueError(f'Published split or paths changed: {dataset}')
        for scene in data['scenes']:
            for role in ('left', 'right', 'gt'):
                key = f'{dataset}/{scene["id"]}/{role}'
                pin = config['input_manifest'][key]
                if pin['sha256'] == archived['input_manifest'][key]['sha256']:
                    continue
                if dataset != 'M2' or role == 'gt':
                    raise ValueError(f'Published input hash changed: {key}')
                path = protocol.resolve(data, scene, role)
                if protocol.file_hash(path) != pin['sha256']:
                    raise ValueError(f'Local input hash changed: {key}')
                with Image.open(path) as image:
                    if image.mode != 'RGB' or protocol.array_hash(np.asarray(image)) != pixels[key]:
                        raise ValueError(f'Published M2 RGB input changed: {key}')
    return config
