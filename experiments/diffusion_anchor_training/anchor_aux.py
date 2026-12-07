"""仅使用程序化锚点监督。通过零特征显式屏蔽缺失的场景上下文。"""
from collections import Counter
from pathlib import Path
import json

import numpy as np
import torch
import torch.nn.functional as F


def load_auxiliary(job, context_dim, as_control, interpolation_reference, clock):
    from hashlib import sha256

    path = job / 'anchor_teachers.npz'
    recorded = json.loads((job/'manifest.json').read_text())
    digest = sha256(path.read_bytes()).hexdigest()
    expected = recorded['files_sha256']['anchor_teachers.npz'] if 'files_sha256' in recorded else recorded['npz_sha256']
    if digest != expected:
        raise ValueError('synthetic dataset hash mismatch')
    if 'counts_by_behavior' in recorded:
        if len(recorded['counts_by_behavior']) != 15 or any(
            counts != {'train': 150, 'validation': 25, 'test': 25}
            for counts in recorded['counts_by_behavior'].values()
        ):
            raise ValueError('unexpected v3 quotas')
        quotas = Counter({(kind, split): n for kind, counts in recorded['counts_by_behavior'].items()
                          for split, n in counts.items()})
    else:
        quotas = None
    total = sum(quotas.values()) if quotas is not None else 896
    counts = {'train': 2250, 'validation': 375, 'test': 375} if quotas else {'train': 672, 'validation': 112, 'test': 112}
    with np.load(path, allow_pickle=False) as source:
        if not np.array_equal(source['anchor_times_s'], [0, 1, 2, 3]):
            raise ValueError('synthetic anchor times do not match the model')
        anchors = source['anchors_xy'].copy()
        initial = source['target_current'].copy()
        behavior = source['behavior'].copy()
        split = source['split'].copy()
        ids = source['sample_id'].copy()
        if anchors.shape != (total, 4, 2):
            raise ValueError('unexpected synthetic sample schema')
    if quotas is not None and Counter(zip(behavior, split)) != quotas:
        raise ValueError('unexpected v3 distribution')
    if not np.isfinite(anchors).all() or not np.isfinite(initial).all():
        raise ValueError('non-finite synthetic inputs')
    if not np.allclose(anchors[:, 0], initial[:, :2]) or not np.allclose(initial[:, [0, 1, 4]], 0):
        raise ValueError('synthetic examples must use the vehicle-local frame')
    if len(np.unique(ids)) != total or len(np.unique(np.rint(anchors.reshape(-1, 8)*100), axis=0)) != total:
        raise ValueError('duplicated synthetic anchors')
    sets = {}
    for partition, expected in counts.items():
        chosen = np.flatnonzero(split == partition)
        if len(chosen) != expected or len(set(behavior[chosen])) != (15 if quotas else 7):
            raise ValueError(f'invalid split {partition}')
        if partition == 'test':
            continue
        proposals = []
        speeds = np.linalg.norm(initial[chosen, 2:4], axis=1)
        for xy, speed in zip(anchors[chosen], speeds):
            reference = interpolation_reference(xy, np.array([speed, 0.]), clock)
            velocity = np.diff(np.vstack((xy[0], reference)), axis=0) / .1
            magnitude = np.linalg.norm(velocity, axis=1)
            yaw = np.arctan2(velocity[:, 1], velocity[:, 0])
            for i in range(len(yaw)):
                if magnitude[i] < .15:
                    yaw[i] = yaw[i-1] if i else 0.
            proposals.append(as_control(magnitude, yaw, speed, 0.))
        states = np.zeros((expected, 4), dtype=np.float32)
        states[:, 2] = speeds
        sets[partition] = dict(
            context=torch.zeros((expected, context_dim), dtype=torch.float32),
            state=torch.from_numpy(states), anchor=torch.from_numpy(anchors[chosen, 1:]),
            proposal=torch.from_numpy(np.stack(proposals)), behavior=behavior[chosen],
        )
    return sets, digest


def anchor_errors(net, adapter, data, rows, device, kernel, start, stride, generator):
    batch = {key: data[key][rows].to(device).float()
             for key in ('context', 'state', 'anchor', 'proposal')}
    mask = torch.ones_like(batch['anchor'][..., 0])
    context, features = adapter(batch['context'], batch['anchor'], mask)
    noise = torch.randn((1+(start-1)//stride, *batch['proposal'].shape),
                        generator=generator, device=device)
    _, rollout = kernel(net, context, features, batch, noise, start, stride)
    return torch.linalg.vector_norm(rollout[:, [9, 19, 29], :2].float()-batch['anchor'], dim=-1)


def balanced_rows(data, step, rank, batch_size):
    import os
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if '_class_rows' not in data:
        data['_class_rows'] = [torch.from_numpy(np.flatnonzero(data['behavior'] == k))
                               for k in sorted(set(data['behavior']))]
    groups = data['_class_rows']
    first = (step // 5 - 1) * world * batch_size + rank * batch_size
    rows = []
    orders = data.setdefault('_class_orders', {})
    for slot in range(first, first + batch_size):
        ordinal, group = divmod(slot, len(groups))
        candidates = groups[group]
        cycle, index = divmod(ordinal, len(candidates))
        if group not in orders or orders[group][0] != cycle:
            seed = torch.Generator().manual_seed(20261206 + cycle * 1009 + group)
            orders[group] = cycle, candidates[torch.randperm(len(candidates), generator=seed)]
        rows.append(orders[group][1][index])
    return torch.stack(rows)


def auxiliary_loss(net, adapter, data, step, rank, batch_size, device, kernel, start, stride, amp):
    # 独立随机种子，不改变配对 Waymo 批次和噪声序列。
    noise_rng = torch.Generator(device=device).manual_seed(731200 + 17*step + rank)
    # 每个类独立洗牌，一个类内用完后才开始新一轮；按全局样本槽分给各进程。
    rows = balanced_rows(data, step, rank, batch_size)
    with torch.cuda.amp.autocast(enabled=amp, dtype=torch.float16):
        errors = anchor_errors(net, adapter, data, rows, device, kernel, start, stride, noise_rng)
    loss = F.smooth_l1_loss(errors, torch.zeros_like(errors), beta=.25)
    return loss + 1.*(errors.amax(dim=1)-.25).clamp_min(0).mean()


@torch.no_grad()
def validate_auxiliary(net, module, data, device, kernel, start, stride, stats):
    generator = torch.Generator(device=device).manual_seed(316725)
    errors = torch.cat([
        anchor_errors(net, module, data, slice(i, i+32), device, kernel, start, stride, generator).cpu()
        for i in range(0, len(data['state']), 32)
    ])
    return dict(all=stats(errors),
                per_behavior={k: stats(errors[data['behavior']==k]) for k in sorted(set(data['behavior']))})
