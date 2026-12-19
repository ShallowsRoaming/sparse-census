from pathlib import Path
import csv
import hashlib
import gzip

ROOT = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    target = ROOT / path
    if not target.is_file() or sha(target) != expected:
        raise ValueError(f'Checksum mismatch or missing file: {path}')


def main():
    manifest = (ROOT/'MANIFEST.sha256').read_text(encoding='utf-8').splitlines()
    for line in manifest:
        expected, path = line.split('  ',1)
        verify(path,expected)
    with (ROOT/'docs/source_map.csv').open(encoding='utf-8-sig',newline='') as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        verify(row['file'],row['file_sha256'])
        if row['encoding']=='original' and row['source_sha256']!=row['file_sha256']:
            raise ValueError(f'Original source digest mismatch: {row["file"]}')
    expected_counts = {
        'wta/scene_metrics.csv.gz':44004,
        'baselines/random_and_center_scene_metrics.csv.gz':32148,
        'parameter_sensitivity/scene_metrics.csv.gz':46284,
        'selection_criteria/scene_metrics.csv.gz':7980,
        'candidate_sets/scene_metrics.csv.gz':201780,
    }
    for name, expected in expected_counts.items():
        with gzip.open(ROOT/'results'/name,'rt',encoding='utf-8-sig',newline='') as file:
            count = sum(1 for _ in csv.DictReader(file))
        if count!=expected:
            raise ValueError(f'Unexpected record count for {name}: {count}')
    print(f'PASS: {len(manifest)} file digests, {len(rows)} provenance records, {sum(expected_counts.values()):,} scene rows.')


if __name__=='__main__':
    main()
