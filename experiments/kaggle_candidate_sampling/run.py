"""Run a single candidate-set and frozen split on WTA, with atomic resume."""

import os

for setting in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[setting] = os.environ.get("CENSUS_THREADS", "2")

import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
import shutil
import sys
import tempfile
import time
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from paper_unified import engine, protocol
from paper_unified.vendor import core
from design import BASE_CONFIG, SETS, SPLITS, validate
from native import Native, source_files
from local_protocol import load_local_config

PROPOSED = "Proposed"
DIAGONAL = "Diagonal covariance"
RANDOM = "Random"
FULL = "Full136"
BASELINE_METHODS = {PROPOSED: "C_ruleM_full", DIAGONAL: "D_ruleM_diag"}


def config_file():
    shipped = HERE / "config.frozen.json"
    return shipped if shipped.exists() else (HERE.parents[1] / "configs/formal_protocol_frozen.json" if (HERE.parents[1] / "configs/formal_protocol_frozen.json").exists() else BASE_CONFIG)


def read_design():
    spec = protocol.read_json(HERE / "candidate_sets.json")
    validate(spec)
    return spec


def frozen_config(spec, local_path=None):
    if local_path is not None:
        return load_local_config(local_path)
    config = protocol.read_json(config_file())
    protocol.check_config(config)
    if config["config_sha256"] != spec["base_config_sha256"] or set(config["dmax"].values()) != {256}:
        raise ValueError("Unexpected baseline configuration or disparity range")
    return config


def seal(path, record):
    protocol.write_json(path, {**record, "record_sha256": protocol.digest(record)})


def unseal(path):
    record = protocol.read_json(path)
    expected = record.pop("record_sha256")
    if protocol.digest(record) != expected:
        raise ValueError(f"Checkpoint checksum mismatch: {path}")
    return record


@contextmanager
def candidate_edges(candidate):
    # Each worker handles one job. Scope the input substitution to this process.
    offsets = np.asarray(candidate["edges"], dtype=np.int16)
    old = core.A, core.B
    core.A, core.B = offsets[:, :2].copy(), offsets[:, 2:].copy()
    try:
        yield
    finally:
        core.A, core.B = old


def bitmask(path):
    words = [0, 0, 0]
    for edge in path:
        words[edge//64] |= 1 << (edge % 64)
    return np.asarray(words, dtype=np.uint64)


FULL_MASK = bitmask(range(136))


class Inputs:
    def __init__(self, config, mounts, raw, overrides):
        self.config, self.mounts, self.raw = config, mounts, raw
        self.roots = dict(overrides)

    def root(self, ds):
        if ds in self.roots:
            return self.roots[ds]
        if ds == "KITTI":
            options = {p.parent.parent for p in self.mounts.rglob("image_2/000000_10.png")
                       if (p.parent.parent / "disp_occ_0/000000_10.png").is_file()}
            if len(options) != 1:
                raise ValueError(f"Expected one KITTI training root, found {sorted(options)}. Use --data KITTI=PATH.")
            root, = options
        else:
            archives = list(self.mounts.rglob("paper_payload.bin"))
            if len(archives) != 1:
                raise ValueError(f"Expected one frozen paper_payload.bin, found {archives}. Use --data {ds}=PATH.")
            root = self.raw / ds
            entries = {scene[key] for scene in self.config["datasets"][ds]["scenes"]
                       for key in ("left", "right", "gt")}
            with ZipFile(archives[0]) as archive:
                for name in sorted(entries):
                    file = root / name
                    file.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(f"data/{ds}/{name}") as src, file.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        self.roots[ds] = root
        return root

    def load(self, ds, scene):
        data = {"root": self.root(ds)}
        for field in ("left", "right", "gt"):
            path = protocol.resolve(data, scene, field)
            wanted = self.config["input_manifest"][f'{ds}/{scene["id"]}/{field}']["sha256"]
            if protocol.file_hash(path) != wanted:
                raise ValueError(f"Image or ground truth differs from frozen experiment: {path}")
        return engine.load_scene(data, scene, ds)


def fit_candidates(config, candidate, inputs, fit_ds, fold, fit, train_dir, cache):
    train_dir.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    anchors = {}

    def samples():
        for idx, scene in enumerate(fit, 1):
            name = scene["id"]
            key = protocol.digest([candidate["edge_sha256"], config["config_sha256"], fit_ds, name])
            path = cache / (key + ".npz")
            # Scratch space belongs to this worker. Resume across jobs starts from the frozen fit.
            if not path.exists():
                left, right, gt = inputs.load(fit_ds, scene)
                coords = core.deterministic_positions(left.shape, name, config["sampling_seed"], config["anchors"])
                costs = core.anchor_costs(core.image_bits(left), core.image_bits(right), coords, config["dmax"][fit_ds])
                np.savez(path, positions=coords, costs=costs, gt=gt[coords[:, 0], coords[:, 1]])
                engine.log(f"training sample {idx}/{len(fit)} {fit_ds}/{name}")
            with np.load(path, allow_pickle=False) as file:
                sample = {array: file[array] for array in file.files}
            anchors[name] = protocol.array_hash(sample["positions"])
            yield name, sample

    local_mu, local_cov, coverage = engine.local_statistics(samples())
    reference = core.greedy_select(local_mu, local_cov, config["reference_k"], core.LOCAL_WEIGHTS).tolist()
    far, mining = engine.mine(samples(), reference, config["sampling_seed"], fold)
    learned = engine.learned_paths(local_mu, local_cov, far, mining["lambda"])
    paths = {method: learned[name] for method, name in BASELINE_METHODS.items()}
    np.savez_compressed(train_dir / "training_moments.npz", local_mu=local_mu, local_cov=local_cov,
                        hard_mu=far["hard"][0], hard_cov=far["hard"][1])
    protocol.write_json(train_dir / "mining.json", mining)
    protocol.write_json(train_dir / "paths.json", paths)
    return paths, {"local_reference": reference, "lambda": mining["lambda"], "L": mining["L"], "F": mining["F"],
                   "local_n": mining["local_n"], "far_n": mining["far_n"], "anchor_hashes": anchors,
                   "coverage": coverage}


def archived_fit(dataset, fold):
    shipped = HERE / "archived_fits.json"
    if shipped.exists():
        return protocol.read_json(shipped)[f"{dataset}/{fold}"]
    slug = f"M1_f{int(fold):02d}" if dataset == "M1" else "M2_all" if dataset == "M2" else f"KITTI_f{fold}"
    folder = ROOT / "paper_results_20261103/shards" / slug / "paper_project/runs" / dataset / f"fold_{fold}"
    old = protocol.read_json(folder / "freeze.json")
    paths = protocol.read_json(folder / "paths.json")
    return {"local_reference": old["reference_mask"], "lambda": old["lambda"],
            "paths": {method: paths[key] for method, key in BASELINE_METHODS.items()}}


def restore(relative, output, sources):
    path = output / relative
    if path.exists():
        return path
    for src in sources:
        old = src / relative
        if old.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".restore")
            shutil.copyfile(old, tmp)
            tmp.replace(path)
            return path
    return path


def training(config, spec, candidate, inputs, ds, fold, fit, test, job, scratch, resume, identity, original):
    names = ("training_moments.npz", "mining.json", "paths.json")
    train_dir = job / "training"
    checkpoint = restore(Path("training/freeze.json"), job, resume)
    if checkpoint.exists():
        record = unseal(checkpoint)
        if record["identity"] != identity:
            raise ValueError(f"Training checkpoint belongs to another job: {checkpoint}")
        for name in names:
            file = restore(Path("training") / name, job, resume)
            if protocol.file_hash(file) != record["artifacts"][name]:
                raise ValueError(f"Frozen training artifact changed: {file}")
        paths = protocol.read_json(train_dir / "paths.json")
    else:
        paths, record = fit_candidates(config, candidate, inputs, "M1" if ds == "M2" else ds, fold, fit,
                                       train_dir, scratch / "anchor_costs")
        if original:
            old = archived_fit(ds, fold)
            if record["local_reference"] != old["local_reference"] or paths != old["paths"]:
                raise ValueError("Refitted original reference or selection paths differ from archive")
            np.testing.assert_allclose(record["lambda"], old["lambda"], rtol=0, atol=1e-12)
        for seed, path in spec["random_paths"].items():
            paths[f"Random/{seed}"] = path
        paths[FULL] = list(range(136))
        protocol.write_json(train_dir / "paths.json", paths)
        record.update(identity=identity, candidate_sha256=candidate["edge_sha256"],
                      fit_scenes=[s["id"] for s in fit], evaluation_scenes=[s["id"] for s in test],
                      artifacts={name: protocol.file_hash(train_dir / name) for name in names})
        seal(checkpoint, record)
    if not all(sorted(path) == list(range(136)) for path in paths.values()):
        raise ValueError("A selection path is not a 136-edge permutation")
    return paths, protocol.file_hash(checkpoint)


def scene_metrics(native, pred, gt, ds, png=b""):
    result = engine.metrics(pred, gt, ds, 256)
    if ds == "KITTI":
        errors, count = native.kitti_counts(gt, pred, png)
        if count != result["valid_pixels"]:
            raise ValueError("KITTI scorer and frozen evaluation support disagree")
        result["error_pixels"] = errors
    result["prediction_sha256"] = protocol.array_hash(pred)
    return result


def evaluate_scene(native, paths, scene, inputs, ds, fold, spec, candidate, group, scratch, audit):
    left, right, gt = inputs.load(ds, scene)
    dense = ds == "KITTI"
    if dense:
        left, right = (np.pad(image, 7, mode="reflect") for image in (left, right))
    lb, rb = core.image_bits(left), core.image_bits(right)
    packed_left, packed_right = (core.pack_bits(bits, range(136)) for bits in (lb, rb))
    full_pred = native.predict(packed_left, packed_right, FULL_MASK, dense)
    full = scene_metrics(native, full_pred, gt, ds)
    if audit and dense:
        png = os.fsencode(scratch / "official_roundtrip.png")
        if scene_metrics(native, full_pred, gt, ds, png) != full:
            raise ValueError("KITTI PNG roundtrip differs at K=136")
    rows = []
    methods = [(PROPOSED, 0, paths[PROPOSED]), (DIAGONAL, 0, paths[DIAGONAL]),
               *((RANDOM, int(seed), paths[f"Random/{seed}"]) for seed in spec["random_seeds"]),
               (FULL, 0, paths[FULL])]
    scored = {tuple(FULL_MASK): full}
    for method, seed, path in methods:
        if not np.array_equal(bitmask(path), FULL_MASK):
            raise ValueError(f"Incomplete K=136 mask: {method}/{seed}")
        if audit:
            # Repack in actual order, then compare real prediction arrays for every method and seed.
            a, b = (core.pack_bits(bits, path) for bits in (lb, rb))
            np.testing.assert_array_equal(native.predict(a, b, FULL_MASK, dense), full_pred)
        budgets = [136] if method == FULL else [*spec["budgets"], 136]
        for k in budgets:
            mask = bitmask(path[:k])
            key = tuple(mask)
            if key not in scored:
                p = native.predict(packed_left, packed_right, mask, dense)
                scored[key] = scene_metrics(native, p, gt, ds)
                if (scored[key]["eval_support_sha256"], scored[key]["valid_pixels"]) != (
                        full["eval_support_sha256"], full["valid_pixels"]):
                    raise ValueError("Valid support changed between methods")
            rows.append({"candidate_set": group, "candidate_sha256": candidate["edge_sha256"],
                         "dataset": ds, "fold_id": fold, "scene_id": scene["id"],
                         "family_id": scene.get("family", ""), "method": method, "seed": seed, "K": k,
                         **scored[key]})
    return rows


def job_path(group, candidate, ds, fold):
    return Path(f"{group}-{candidate['edge_sha256']}") / ds / f"fold_{fold}"


def run(args):
    spec = read_design()
    config = frozen_config(spec, getattr(args, "config", None))
    if getattr(args, "config", None) is not None:
        args.data = {**{ds: Path(data['root']) for ds, data in config['datasets'].items()}, **args.data}
    ds, fold = args.dataset, args.fold
    if (ds, fold) not in SPLITS or (args.scene_limit is not None and args.scene_limit < 1):
        raise ValueError("Invalid dataset, fold, or scene limit")
    candidate = spec["sets"][args.group]
    relative = job_path(args.group, candidate, ds, fold)
    if args.scene_limit is not None:
        relative = Path(f"smoke-{args.scene_limit}") / relative
    job = args.output / relative
    job.mkdir(parents=True, exist_ok=True)
    packed, official = source_files()
    code = {file.name: protocol.file_hash(file) for file in
            (Path(__file__), HERE / "native.py", HERE / "design.py", packed)}
    code.update({p.relative_to(official).as_posix(): protocol.file_hash(p)
                 for p in sorted(official.rglob("*")) if p.is_file()})
    identity = protocol.digest([spec, config["config_sha256"], args.group, ds, fold, args.scene_limit, code])
    _, fit, _, test = protocol.split(config, ds, fold)
    test = test[:args.scene_limit]
    source_jobs = [source / relative for source in args.resume]
    start = time.monotonic()
    protocol.write_json(job / "candidate_set.json", candidate)
    args.scratch.mkdir(parents=True, exist_ok=True)
    with (tempfile.TemporaryDirectory(prefix="census-candidates-", dir=args.scratch) as work,
          candidate_edges(candidate), ExitStack() as resources):
        scratch = Path(work)
        inputs = Inputs(config, args.mounts, scratch / "raw", args.data)
        paths, fit_sha = training(config, spec, candidate, inputs, ds, fold, fit, test, job, scratch,
                                  source_jobs, identity, args.group == "original")
        engine.log(f"{args.group} {ds}/{fold} training ready after {time.monotonic()-start:.1f}s")
        native = None
        fresh_seconds = []
        for i, scene in enumerate(test, 1):
            name = scene["id"]
            path = restore(Path("scenes") / f"{name}.json", job, source_jobs)
            audit = i == 1
            if path.exists():
                record = unseal(path)
                if (record["identity"], record["fit_sha256"], record["repacked_K136_check"]) != (identity, fit_sha, audit):
                    raise ValueError(f"Incompatible resumed scene: {path}")
                engine.log(f"{args.group} {ds}/{fold} {i}/{len(test)} {name} resumed")
                continue
            if args.seconds and time.monotonic() - start >= args.seconds:
                protocol.write_json(job / "status.json", {"status": "checkpointed", "done": i-1, "total": len(test)})
                return
            if native is None:
                native = resources.enter_context(Native(scratch / "native", ds == "KITTI"))
            scene_start = time.monotonic()
            rows = evaluate_scene(native, paths, scene, inputs, ds, fold, spec, candidate, args.group, scratch, audit)
            elapsed = time.monotonic() - scene_start
            seal(path, {"identity": identity, "fit_sha256": fit_sha, "repacked_K136_check": audit,
                        "elapsed_seconds": elapsed, "rows": rows})
            fresh_seconds.append(elapsed)
            eta = sum(fresh_seconds) / len(fresh_seconds) * (len(test)-i)
            engine.log(f"{args.group} {ds}/{fold} {i}/{len(test)} {name} {elapsed:.1f}s, ETA {eta/60:.1f} min")
        protocol.write_json(job / "status.json", {"status": "complete", "done": len(test), "total": len(test),
                                                 "identity": identity, "fit_sha256": fit_sha})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=SETS, required=True)
    parser.add_argument("--dataset", choices=("M1", "M2", "KITTI"), required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path, action="append", default=[])
    parser.add_argument("--mounts", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--data", action="append", default=[], metavar="DATASET=PATH")
    parser.add_argument("--config", type=Path, help="Local frozen configuration created by prepare_data.py")
    parser.add_argument("--scratch", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--scene-limit", type=int, help="Run a smoke test under a separate output namespace")
    parser.add_argument("--seconds", type=int, help="Stop at a scene boundary after this wall-clock budget")
    args = parser.parse_args()
    args.data = {ds: Path(path) for ds, path in (value.split("=", 1) for value in args.data)}
    run(args)


if __name__ == "__main__":
    main()
