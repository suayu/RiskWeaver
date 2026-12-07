"""构建固定配额的合成数据版本，原数据和评测曲线族保持隔离。"""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np


ROOT = Path.cwd()
SPLITS = {"train": 150, "validation": 25, "test": 25}
CONSTANTS = {"dt", "anchor_times_s"}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def token(anchors):
    return tuple(np.rint(np.asarray(anchors, np.float32).ravel() * 100).astype(int))


def subset(data, keep):
    return {k: v if k in CONSTANTS else v[keep] for k, v in data.items()}


def combine(data, records):
    # 用现有数组的数值精度保存，字符串类型由合并结果推导。
    return {
        k: v if k in CONSTANTS else np.concatenate((
            v, np.asarray([row[k] for row in records], dtype=None if v.dtype.kind == "U" else v.dtype)
        ))
        for k, v in data.items()
    }


def generate_records(old, new, counts, seen, rng):
    config = old.OmegaConf.create({"sim": old.OmegaConf.load(ROOT / "cfgs/sim/base.yaml")})
    config.sim.joint_trajectory_gate_enabled = True
    legacy, expansion = [], []
    rejected = Counter()

    for kind, split, count in counts:
        rows = []
        for _ in range(count * 100):
            if len(rows) == count:
                break
            try:
                if kind in old.BEHAVIORS:
                    state, anchors, peer, teacher, _, _ = old.generate(config, kind, rng)
                    hist = np.repeat(state[None], 11, axis=0)
                    hist[:, :2] += np.arange(-10, 1)[:, None] * old.DT * state[2:4]
                    row = dict(anchors_xy=anchors, teacher=teacher, target_current=state,
                               target_history=hist, peer_current=np.zeros(8) if peer is None else peer,
                               has_peer=peer is not None, origin="synthetic_v3_legacy")
                else:
                    row = new.build(kind, split, rng)
                    row.update(template_family=f"{kind}/{new.PROFILE[split]}", origin="synthetic_v3_curve")
            except (old.NoSafeJointCandidate, new.Reject) as error:
                rejected[f"{kind}/{split}/{error}"] += 1
                continue
            key = token(row["anchors_xy"])
            if key in seen:
                rejected[f"{kind}/{split}/duplicate_anchor"] += 1
                continue
            seen.add(key)
            sample_id = f"v3_{kind}_{split}_{len(rows) + 1:03d}"
            row.update(behavior=kind, split=split, sample_id=sample_id, scene_id=sample_id)
            rows.append(row)
        if len(rows) != count:
            raise RuntimeError(f"{kind}/{split}: {len(rows)}/{count}")
        print(kind, split, count, flush=True)
        (legacy if kind in old.BEHAVIORS else expansion).extend(rows)
    return legacy, expansion, dict(rejected)


def save_replan(out, expanded):
    # 视图随原样本划分, 仅改变当前坐标和剩余时间。
    ages = np.array([5, 15, 25])
    remaining = np.array([1., 2., 3.]) - ages[:, None] * .1
    active = remaining > 0
    pose = expanded["teacher"][:, ages - 1]
    offset = expanded["anchors_xy"][:, None, 1:] - pose[:, :, None, :2]
    c = np.cos(pose[:, :, None, 4])
    s = np.sin(pose[:, :, None, 4])
    xy = np.stack((offset[..., 0] * c + offset[..., 1] * s,
                   -offset[..., 0] * s + offset[..., 1] * c), axis=-1)
    xy *= active[None, :, :, None]
    np.savez_compressed(out / "replan_views.npz", sample_id=expanded["sample_id"],
                       split=expanded["split"], template_family=expanded["template_family"],
                       plan_age_frames=ages, plan_age_s=ages * .1, active_anchor_mask=active,
                       anchor_times_remaining_s=np.where(active, remaining, 0.),
                       anchors_local=xy, current_pose_in_source_frame=pose)


def verify(data, expanded, holdout, original, old, new):
    # 从落盘数组复算配额、原样本一致性和运动学验收。
    kinds = old.BEHAVIORS + new.CATEGORIES
    expected = {(kind, split): n for kind in kinds for split, n in SPLITS.items()}
    assert Counter(zip(data["behavior"], data["split"])) == expected
    assert Counter(zip(holdout["behavior"], holdout["split"])) == {
        (kind, split): 25 for kind in new.CATEGORIES for split in ("validation", "test")
    }
    ids = list(data["sample_id"]) + list(holdout["sample_id"])
    assert len(set(ids)) == 3400
    assert len({token(a) for a in np.concatenate([data["anchors_xy"], holdout["anchors_xy"]])}) == 3400
    by_id = {sid: (table, i) for table in (data, holdout) for i, sid in enumerate(table["sample_id"])}
    for i, sid in enumerate(original["sample_id"]):
        table, j = by_id[sid]
        for key in set(original) - CONSTANTS:
            assert np.array_equal(original[key][i], table[key][j]), (sid, key)
    for key in CONSTANTS:
        assert np.array_equal(original[key], data[key])
    assert Counter(expanded["split"]) == {"train": 1200, "validation": 200, "test": 200}
    for split, family in new.PROFILE.items():
        assert all(v.endswith("/" + family) for v in expanded["template_family"][expanded["split"] == split])
    tol = {k: v + 1e-4 for k, v in new.LIMITS.items()}
    maxima = {}
    for table, label in ((data, "main"), (holdout, "reserved")):
        a, p = table["anchors_xy"], table["teacher"]
        assert p.shape == (len(a), 32, 5) and a.shape == (len(p), 4, 2)
        assert np.isfinite(p).all() and np.isfinite(a).all()
        errors = np.linalg.norm(p[:, [9, 19, 29], :2] - a[:, 1:], axis=-1)
        assert errors.max() <= .25
        maxima[label] = float(errors.max())
        for i, sid in enumerate(table["sample_id"]):
            state = table["target_current"][i]
            vel, _, valid = new.check_dynamics(p[i, :, :2], state, .1, tol)
            assert valid and new.forward_headings(vel, state, .1) is not None, sid
            kind = table["behavior"][i]
            if kind in old.BEHAVIORS:
                peer = table["peer_current"][i] if table["has_peer"][i] else None
                assert old.physical_labels(kind, state, peer, p[i]), sid
                if peer is not None:
                    assert old.peer_margin(state, peer, p[i]) >= .15 - 1e-4, sid
    for table in (expanded, holdout):
        for i, ego in enumerate(table["teacher"]):
            state = table["target_current"][i]
            peers = table["peer_trajectories"][i, table["peer_valid"][i], :, :5]
            boxes = [new.boxes(np.vstack((state[:5], ego))), *[new.boxes(p, 4.5, 1.9) for p in peers]]
            for j, box in enumerate(boxes):
                for other in boxes[:j]:
                    assert new.obb_clearance(box, other).min() >= .15 - 1e-4, table["sample_id"][i]
    return maxima


def main(args):
    old = load_module("legacy_generator", args.legacy_generator)
    new = load_module("expansion_generator", args.expansion_generator)
    original = read_npz(args.source / "anchor_teachers.npz")
    expanded = read_npz(args.source / "synthetic_expansion.npz")
    source_manifest = json.loads((args.source / "manifest.json").read_text())
    assert sha(args.source / "anchor_teachers.npz") == source_manifest["combined_sha256"]
    assert sha(args.source / "synthetic_expansion.npz") == source_manifest["expansion_sha256"]
    legacy = subset(original, original["origin"] == "synthetic_v1")
    seen = {token(a) for a in original["anchors_xy"]}
    rng = np.random.default_rng(20261206)
    counts = [(kind, split, SPLITS[split] - n) for kind in old.BEHAVIORS for split, n in old.SPLITS.items()]
    counts += [(kind, "train", 50) for kind in new.CATEGORIES]
    if args.smoke:
        generate_records(old, new, [(kind, split, 1) for kind, split, _ in counts], seen, rng)
        return
    legacy_add, expanded_add, rejected = generate_records(old, new, counts, seen, rng)

    # 每个验证和测试组随机留一半进入主库，其余仅供独立复核。
    keep = expanded["split"] == "train"
    for kind in new.CATEGORIES:
        for split in ("validation", "test"):
            group = np.flatnonzero((expanded["behavior"] == kind) & (expanded["split"] == split))
            assert len(group) == 50
            keep[rng.choice(group, 25, replace=False)] = True
    held = subset(expanded, ~keep)
    active = combine(subset(expanded, keep), expanded_add)
    combined_legacy = combine(legacy, legacy_add)
    combined = {k: v if k in CONSTANTS else np.concatenate((v, active[k]))
                for k, v in combined_legacy.items()}
    out = args.output
    out.mkdir()
    for filename, data in (("anchor_teachers.npz", combined), ("synthetic_expansion.npz", active),
                           ("reserved_evaluation.npz", held)):
        np.savez_compressed(out / filename, **data)
    save_replan(out, active)
    combined = read_npz(out / "anchor_teachers.npz")
    active = read_npz(out / "synthetic_expansion.npz")
    held = read_npz(out / "reserved_evaluation.npz")
    maxima = verify(combined, active, held, original, old, new)
    views = read_npz(out / "replan_views.npz")
    assert views["anchors_local"].shape == (1600, 3, 3, 2)
    assert np.array_equal(views["sample_id"], active["sample_id"])
    assert np.array_equal(views["split"], active["split"])
    with (out / "sample_index.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "behavior", "split", "origin", "bundle"])
        for name, data in (("main", combined), ("reserved", held)):
            writer.writerows((*row, name) for row in zip(
                data["sample_id"], data["behavior"], data["split"], data["origin"]
            ))
    manifest = dict(total=len(combined["sample_id"]), seed=20261206,
                    counts_by_behavior={kind: dict(SPLITS) for kind in old.BEHAVIORS + new.CATEGORIES},
                    split=dict(Counter(combined["split"])), new_legacy=len(legacy_add),
                    new_expansion_train=len(expanded_add), retained_in_main=2096,
                    reserved_outside_main=len(held["sample_id"]), prior_samples_verified=2496,
                    max_anchor_error_m=maxima, replan_views=4800, curve_family_by_split=new.PROFILE,
                    rejection_counts=rejected, source_npz_sha256=source_manifest["combined_sha256"],
                    generator_sha256={p.name: sha(p) for p in (args.legacy_generator, args.expansion_generator)},
                    files_sha256={p.name: sha(p) for p in sorted(out.iterdir())})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("legacy_generator", type=Path)
    parser.add_argument("expansion_generator", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
