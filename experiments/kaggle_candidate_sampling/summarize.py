"""Verify and summarize all five candidate-set campaigns."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run import (DIAGONAL, FULL, PROPOSED, RANDOM, SETS, SPLITS, frozen_config, job_path, read_design, unseal)
from paper_unified import protocol

METRICS = {"M1": ("Bad3", "EPE"), "M2": ("Bad3", "EPE"), "KITTI": ("D1-all",)}
BASELINES = (FULL, DIAGONAL, RANDOM)


def complete_jobs(roots, spec):
    jobs, missing = {}, []
    for group in SETS:
        candidate = spec["sets"][group]
        for ds, fold in SPLITS:
            key = group, ds, fold
            relative = job_path(group, candidate, ds, fold)
            options = [root / relative for root in roots if (root / relative / "status.json").is_file()]
            complete = [job for job in options if protocol.read_json(job / "status.json")["status"] == "complete"]
            if len(complete) > 1:
                files = [set(p.relative_to(job) for p in (job / "scenes").glob("*.json")) for job in complete]
                if any(items != files[0] for items in files):
                    raise ValueError(f"Complete job copies disagree on scene coverage: {key}")
                for name in files[0] | {Path("training/freeze.json")}:
                    if len({protocol.file_hash(job / name) for job in complete}) != 1:
                        raise ValueError(f"Conflicting complete copies for {key}/{name}")
            if complete:
                jobs[key] = complete[0]
            else:
                missing.append("/".join(key))
    if missing:
        raise ValueError(f"Only {len(jobs)}/90 formal jobs complete. Missing: {', '.join(missing)}")
    return jobs


def rows_from_jobs(jobs, config, spec):
    expected_masks = {(FULL, 0, 136)}
    selectors = [(PROPOSED, 0), (DIAGONAL, 0), *((RANDOM, seed) for seed in spec["random_seeds"])]
    expected_masks.update((m, seed, k) for m, seed in selectors for k in [*spec["budgets"], 136])
    scene_rows = []
    anchor_hashes = {}
    for (group, ds, fold), job in jobs.items():
        _, fit, _, scenes = protocol.split(config, ds, fold)
        status = protocol.read_json(job / "status.json")
        train = job / "training/freeze.json"
        freeze = unseal(train)
        if (status["fit_sha256"] != protocol.file_hash(train) or freeze["identity"] != status["identity"]
                or freeze["fit_scenes"] != [s["id"] for s in fit]
                or freeze["evaluation_scenes"] != [s["id"] for s in scenes]):
            raise ValueError(f"Training and scene records disagree: {job}")
        for name, digest in freeze["artifacts"].items():
            if protocol.file_hash(train.parent / name) != digest:
                raise ValueError(f"Frozen training artifact differs: {train.parent / name}")
        if set(freeze["anchor_hashes"]) != {scene["id"] for scene in fit}:
            raise ValueError(f"Missing training anchor record: {job}")
        for name, digest in freeze["anchor_hashes"].items():
            key = ("M1" if ds == "M2" else ds, name)
            if anchor_hashes.setdefault(key, digest) != digest:
                raise ValueError(f"Training locations differ for {key}: {job}")
        for i, scene in enumerate(scenes):
            name = scene["id"]
            path = job / "scenes" / f"{name}.json"
            record = unseal(path)
            if (record["identity"], record["fit_sha256"], record["repacked_K136_check"]) != (
                    status["identity"], status["fit_sha256"], i == 0):
                raise ValueError(f"Scene record candidate, split, or K=136 audit differs: {path}")
            rows = record["rows"]
            if len(rows) != len(expected_masks) or {(r["method"], r["seed"], r["K"]) for r in rows} != expected_masks:
                raise ValueError(f"Incomplete or duplicate method results: {path}")
            if any((r["candidate_set"], r["candidate_sha256"], r["dataset"], r["fold_id"], r["scene_id"], r["family_id"])
                   != (group, spec["sets"][group]["edge_sha256"], ds, fold, name, scene.get("family", "")) for r in rows):
                raise ValueError(f"Invalid scene metadata: {path}")
            full = [r for r in rows if r["K"] == 136]
            fields = ("prediction_sha256", "eval_support_sha256", "error_pixels",
                      "valid_pixels", "metric_bad3_pct", "metric_epe_px")
            if len({tuple(r[f] for f in fields) for r in full}) != 1:
                raise ValueError(f"K=136 comparison failed: {path}")
            scene_rows.extend(rows)
    result = pd.DataFrame(scene_rows)
    supports = result.groupby(["dataset", "scene_id"])[["eval_support_sha256", "valid_pixels"]].nunique()
    if (supports != 1).any().any():
        raise ValueError("Evaluation support differs across methods or candidate sets")
    return result


def reduce_scores(scenes):
    keys = ["candidate_set", "dataset", "method", "K", "seed"]
    measurements = []
    for key, rows in scenes.groupby(keys, sort=False):
        _, ds, _, _, _ = key
        if ds == "KITTI":
            metrics = {"D1-all": 100 * rows.error_pixels.sum() / rows.valid_pixels.sum()}
        else:
            values = rows[["metric_bad3_pct", "metric_epe_px"]].astype(float)
            if ds == "M1":
                values = values.groupby(rows.family_id).mean()
            bad3, epe = values.mean()
            metrics = {"Bad3": bad3, "EPE": epe}
        measurements.extend((*key, metric, error) for metric, error in metrics.items())
    seed_scores = pd.DataFrame(measurements, columns=[*keys, "metric", "error"])
    per_set = seed_scores.groupby([*keys[:-1], "metric"], as_index=False).agg(
        error=("error", "mean"), seed_sd=("error", "std"), seeds=("seed", "size"),
    )
    across_sets = per_set.groupby(["dataset", "method", "K", "metric"], as_index=False).agg(
        mean_error=("error", "mean"), candidate_sd=("error", "std"), candidate_sets=("error", "size"),
    )
    rows = []
    for key, frame in per_set.groupby(["candidate_set", "dataset", "metric"]):
        table = frame.set_index(["method", "K"]).error
        for k in protocol.BUDGETS:
            for baseline in BASELINES:
                reference_k = 136 if baseline == FULL else k
                rows.append((*key, k, baseline, table.loc[baseline, reference_k] - table.loc[PROPOSED, k]))
    differences = pd.DataFrame(rows, columns=["candidate_set", "dataset", "metric", "K", "baseline", "decrease"])
    gain = differences.groupby(["dataset", "metric", "K", "baseline"], as_index=False).agg(
        mean_decrease=("decrease", "mean"), candidate_sd=("decrease", "std"),
        candidate_sets=("decrease", "size"), positive_sets=("decrease", lambda x: int((x > 0).sum())),
    )
    assert across_sets.candidate_sets.eq(5).all() and gain.candidate_sets.eq(5).all()
    return seed_scores, per_set, across_sets, differences, gain


def draw_gain(gain, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 8})
    colors = {FULL: "#174D85", DIAGONAL: "#A35439", RANDOM: "#597B55"}
    styles = {FULL: ("-", "o"), DIAGONAL: ("--", "s"), RANDOM: (":", "^")}
    panels = (("M1", "Bad3"), ("M2", "Bad3"), ("KITTI", "D1-all"), ("M1", "EPE"), ("M2", "EPE"))
    fig, axes = plt.subplots(2, 3, figsize=(8, 4.6), layout="constrained")
    for ax, (ds, metric) in zip(axes.flat, panels):
        data = gain[(gain.dataset == ds) & (gain.metric == metric)]
        ax.axhline(0, linewidth=.7, color=".5")
        for baseline in BASELINES:
            rows = data[data.baseline == baseline].sort_values("K")
            k, delta, sd = rows[["K", "mean_decrease", "candidate_sd"]].to_numpy().T
            line, marker = styles[baseline]
            label = f"{'Random mean' if baseline == RANDOM else baseline} − Proposed"
            ax.plot(k, delta, color=colors[baseline], linestyle=line, marker=marker, ms=3, label=label)
            ax.fill_between(k, delta-sd, delta+sd, color=colors[baseline], alpha=.16, lw=0)
        unit = "px" if metric == "EPE" else "pp"
        ax.set(title=f"{ds} · {metric}", xticks=protocol.BUDGETS, xlabel="$K$", ylabel=f"Error decrease ({unit})")
    key = axes.flat[-1]
    key.axis("off")
    key.legend(*axes.flat[0].get_legend_handles_labels(), frameon=False, loc="center",
               title="Mean and ±1 SD across five sets")
    for ext in ("pdf", "png"):
        fig.savefig(output / f"candidate_set_error_decrease.{ext}", dpi=400)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    spec = read_design()
    config = frozen_config(spec, args.config)
    scenes = rows_from_jobs(complete_jobs(args.runs, spec), config, spec)
    tables = reduce_scores(scenes)
    args.out.mkdir(parents=True, exist_ok=True)
    scenes.to_csv(args.out / "per_scene.csv.gz", index=False)
    for name, table in zip(("per_seed_dataset", "per_candidate_dataset", "across_candidate_sets",
                            "paired_decrease_by_candidate", "paired_decrease_across_candidates"), tables):
        table.to_csv(args.out / f"{name}.csv", index=False)
    draw_gain(tables[-1], args.out)
    print(f"Complete: {len(scenes):,} scene records, 90 candidate-set × split jobs")


if __name__ == "__main__":
    main()
