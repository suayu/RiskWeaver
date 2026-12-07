"""训练 Safe-Sim 时序锚点适配器，训练与验证共用截断扩散。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'work/skills_anchor_execution_20261109'))
from anchor_execution import interpolation_reference
from anchor_aux import load_auxiliary, auxiliary_loss, validate_auxiliary

DT = .1
IDS = (9, 19, 29)
CLOCK = (np.arange(32) + 1) * DT


def read_atomic(path):
    with path.open('rb') as handle:
        return pickle.load(handle)


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    os.replace(tmp, path)


def checkpoint(path, value):
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(handle.read()).hexdigest()


def load_model(job, device):
    from policies.diffusion_model_wrapper import DiffusionModelWrapper

    model_copy = job / 'official_training_copy.ckpt'
    config_copy = job / 'official_config_copy.json'
    receipt = [line.split() for line in (job / 'official.sha256').read_text().splitlines()]
    for copy, (expected, original) in zip((config_copy, model_copy), receipt):
        if copy.samefile(original) or digest(copy) != expected:
            raise RuntimeError(f'invalid baseline copy: {copy}')
    wrapper = DiffusionModelWrapper(ROOT / 'safe-sim', config_copy, model_copy,
                                    device=str(device), num_samples=2, sample_step=10)
    wrapper.policy.eval().requires_grad_(False)
    return wrapper, wrapper.policy.nets['policy']


def as_control(speed, yaw, initial_speed, initial_yaw):
    return np.column_stack((
        np.diff(np.r_[initial_speed, speed]) / DT,
        np.diff(np.unwrap(np.r_[initial_yaw, yaw])) / DT,
    )).astype(np.float32)


def build_input(wrapper, item):
    from policies.safe_sim_adapter import _transform_points

    frame = item['frame']
    target = item['target']
    future = item['future']
    safe = wrapper.adapter.build(frame, controlled_agent_ids=[target])
    local = _transform_points(future[:, :2], safe.agent_from_world[0])
    state = frame.states_global[target]
    v0 = float(np.linalg.norm(state[2:4]))
    if 'anchors' in item:
        anchors = _transform_points(item['anchors'][1:], safe.agent_from_world[0])
    else:
        anchors = local[list(IDS)]
    reference = interpolation_reference(np.vstack((np.zeros(2), anchors)), np.array([v0, 0]), CLOCK)
    vector = np.diff(np.vstack((np.zeros(2), reference)), axis=0) / DT
    speed = np.linalg.norm(vector, axis=1)
    yaw = np.arctan2(vector[:, 1], vector[:, 0])
    for i in range(len(yaw)):
        if speed[i] < .15:
            yaw[i] = yaw[i-1] if i else 0.
    ref_control = as_control(speed, yaw, v0, 0.)
    target_control = as_control(future[:, 3], future[:, 2], v0, state[4])
    obs = {key: safe.data[key] for key in ('image', 'agent_hist', 'neigh_hist', 'curr_speed')}
    return obs, dict(position=local.astype(np.float32), anchor=anchors.astype(np.float32),
                     label=target_control, proposal=ref_control)


@torch.no_grad()
def encode(wrapper, net, items, device):
    from tbsim.utils.batch_utils import batch_utils

    groups = []
    for offset in range(0, len(items), 16):
        inputs = [build_input(wrapper, item) for item in items[offset:offset+16]]
        obs = {key: torch.cat([row[0][key] for row in inputs]).to(device) for key in inputs[0][0]}
        states = batch_utils().get_current_states(obs, net.diffnet.dyn.type())
        context = net._encode_history(obs)
        values = {key: torch.from_numpy(np.stack([row[1][key] for row in inputs])) for key in inputs[0][1]}
        groups.append(dict(context=context.cpu().half(), state=states.cpu().float(), **values))
    output = {key: torch.cat([group[key] for group in groups]) for key in groups[0]}
    if not all(torch.isfinite(item).all() for item in output.values()):
        raise RuntimeError('non-finite cached features')
    return output


def cached_split(job, name, chunks, wrapper, net, device, rank, world):
    folder = job / 'cache' / name
    folder.mkdir(parents=True, exist_ok=True)
    for path in chunks[rank::world]:
        destination = folder / f'{path.stem}.pt'
        if not destination.exists():
            checkpoint(destination, encode(wrapper, net, read_atomic(path), device))
    if world > 1:
        dist.barrier()
    parts = [torch.load(folder / f'{path.stem}.pt', map_location='cpu') for path in chunks]
    return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}


class AnchorAdapter(nn.Module):
    """用带时间的锚点与未来步相对距离构造局部时序条件。"""

    def __init__(self, dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 64))
        self.to_context = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, dim))
        self.to_state = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 6))
        for layer in (self.to_context[-1], self.to_state[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.register_buffer('times', torch.tensor([1., 2., 3.]))
        self.register_buffer('clock', torch.arange(1, 33) * DT)

    def forward(self, context, points, mask):
        clock = self.times.expand(len(points), -1)
        tokens = torch.cat((points / 20., clock[..., None] / 3., mask[..., None]), dim=-1)
        encoded = self.encoder(tokens) * mask[..., None]
        distance = (self.clock[:, None] - self.times[None, :]).abs()
        weights = (-3. * distance).exp()[None] * mask[:, None]
        temporal = (weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)) @ encoded
        context_input = torch.cat((temporal.mean(dim=1), temporal[:, -3:].mean(dim=1)), dim=-1)
        active = mask.any(dim=-1)
        return (context + self.to_context(context_input) * active[:, None],
                self.to_state(temporal) * active[:, None, None])


def sample_short(net, context, features, batch, noise, start=20, stride=10):
    # 训练、验证复用同一 DDPM 反向更新和同一初始提案噪声。
    schedule = net.diffusion.var_sched
    alpha_start = schedule.alpha_bars[start]
    proposal = batch['proposal'].float()
    current = alpha_start.sqrt() * proposal + (1 - alpha_start).sqrt() * noise[0]
    ground = batch['state']
    for i, step in enumerate(range(start, 0, -stride)):
        after = max(0, step - stride)
        alpha = schedule.alpha_bars[step]
        next_alpha = schedule.alpha_bars[after]
        ratio = alpha / next_alpha
        beta = 1 - ratio
        dynamics = net.diffnet.dyn.forward_dynamics(ground, current.float(), DT)[0]
        prediction = net.diffnet(
            torch.cat((current, dynamics), dim=-1) + features, context,
            time=schedule.betas[step].expand(len(ground)),
            current_states=ground, output_type='control',
        ).float()
        variance = (beta * (1 - next_alpha) / (1 - alpha)).clamp_min(0)
        current = (next_alpha.sqrt() * beta / (1 - alpha) * prediction
                   + ratio.sqrt() * (1 - next_alpha) / (1 - alpha) * current)
        if after:
            current = current + variance.sqrt() * noise[i+1]
    states = net.diffnet.dyn.forward_dynamics(ground, current.float(), DT)[0]
    return current, states


def gather(data, rows, device):
    return {key: item[rows].to(device).float() for key, item in data.items()}


def pack_items(job, source, wrapper, net, device, rank, world):
    splits = {}
    for split in ('train', 'dev'):
        name = f'{source.name}_{split}'
        chunks = sorted((source / split).glob('*.pkl'))
        if not chunks:
            raise RuntimeError(f'missing {split} data')
        splits[split] = cached_split(job, name, chunks, wrapper, net, device, rank, world)
        if rank == 0:
            print('CACHE', name, len(splits[split]['state']), flush=True)
    return splits


def stats(errors):
    maximum = errors.amax(dim=-1)
    return dict(n=len(errors), anchor_mean_m=errors.mean(0).tolist(),
                terminal_p95_m=float(torch.quantile(errors[:, -1], .95)),
                max_p95_m=float(torch.quantile(maximum, .95)),
                all_within_025=float((maximum <= .25).float().mean()))


def motion_profile(batch, rollout=None):
    """用同一初帧差分口径比较真实轨迹和模型实际积分轨迹。"""
    initial_speed = batch['state'][:, 2:3]
    initial_yaw = batch['state'][:, 3:4]
    if rollout is None:
        acceleration = batch['label'][..., 0]
        yaw_rate = batch['label'][..., 1]
        speed = initial_speed + DT * acceleration.cumsum(-1)
    else:
        speed = rollout[..., 2].float()
        yaw = rollout[..., 3].float()
        acceleration = torch.diff(torch.cat((initial_speed, speed), dim=-1), dim=-1) / DT
        angle = torch.diff(torch.cat((initial_yaw, yaw), dim=-1), dim=-1)
        yaw_rate = torch.atan2(angle.sin(), angle.cos()) / DT
    return {
        'speed_mps': speed,
        'longitudinal_accel_mps2': acceleration,
        'yaw_rate_radps': yaw_rate,
        'lateral_accel_mps2': speed * yaw_rate,
        'longitudinal_jerk_mps3': torch.diff(acceleration, dim=-1) / DT,
    }


def distribution_distance(left, right):
    # 等样本数的一维 Wasserstein-1 距离，单位随指标。
    return {name: float((torch.cat(left[name]).flatten().sort().values
                         - torch.cat(right[name]).flatten().sort().values).abs().mean())
            for name in left}


@torch.no_grad()
def evaluate(net, module, data, device, count, start, stride):
    results = []
    proposal = []
    generator = torch.Generator(device=device).manual_seed(20261201)
    direction_responses = []
    from collections import defaultdict
    reference_motion = defaultdict(list)
    predicted_motion = defaultdict(list)
    proposal_motion = defaultdict(list)
    ade, final = [], []
    for begin in range(0, min(count, len(data['state'])), 32):
        end = min(begin+32, count, len(data['state']))
        batch = gather(data, slice(begin, end), device)
        enabled = torch.ones((end-begin, 3), device=device)
        context, features = module(batch['context'], batch['anchor'], enabled)
        noise = torch.randn((1+(start-1)//stride, *batch['label'].shape), device=device, generator=generator)
        _, rollout = sample_short(net, context, features, batch, noise, start, stride)
        points = rollout[:, IDS, :2]
        results.append(torch.linalg.vector_norm(points-batch['anchor'], dim=-1).cpu())
        ref = net.diffnet.dyn.forward_dynamics(batch['state'], batch['proposal'], DT)[0]
        proposal.append(torch.linalg.vector_norm(ref[:, IDS, :2]-batch['anchor'], dim=-1).cpu())
        pos_error = torch.linalg.vector_norm(rollout[..., :2]-batch['position'], dim=-1)
        ade.append(pos_error.mean(dim=-1).cpu())
        final.append(pos_error[:, -1].cpu())
        for group, states in ((reference_motion, None), (predicted_motion, rollout), (proposal_motion, ref)):
            for key, value in motion_profile(batch, states).items():
                group[key].append(value.cpu())
        # 这里固定提案和噪声，隔离锚点网络条件自身的定向响应。
        shift = torch.tensor([.33, .67, 1.], device=device)
        other = batch['anchor'].clone()
        other[..., 1] += shift
        other_context, other_features = module(batch['context'], other, enabled)
        _, other_rollout = sample_short(net, other_context, other_features, batch, noise, start, stride)
        direction_responses.append((other_rollout[:, 29, 1]-rollout[:, 29, 1]).cpu())
    return dict(refiner=stats(torch.cat(results)), proposal=stats(torch.cat(proposal)),
                waypoint_reconstruction_ade_m=float(torch.cat(ade).mean()),
                waypoint_reconstruction_fde_m=float(torch.cat(final).mean()),
                motion_w1_refiner=distribution_distance(predicted_motion, reference_motion),
                motion_w1_proposal=distribution_distance(proposal_motion, reference_motion),
                fixed_proposal_positive_lateral_fraction=float((torch.cat(direction_responses) > 0).float().mean()))


def train(args):
    rank = int(os.environ.get('RANK', '0'))
    world = int(os.environ.get('WORLD_SIZE', '1'))
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', '0')))
    torch.cuda.set_device(device)
    if world > 1:
        import datetime
        # 该环境的 NCCL 加载了与 PyTorch CUDA 不匹配的库，默认走已验证的本机 Gloo。
        backend = os.getenv('RW_DIST_BACKEND', 'gloo')
        if backend == 'gloo':
            os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo')
        dist.init_process_group(backend, timeout=datetime.timedelta(minutes=180))
    torch.manual_seed(20261201 + rank)
    wrapper, net = load_model(args.job, device)
    data = pack_items(args.job, args.data, wrapper, net, device, rank, world)
    module = AnchorAdapter(data['train']['context'].shape[-1]).to(device)
    auxiliary, dataset_hash = load_auxiliary(args.job, data['train']['context'].shape[-1],
                                              as_control, interpolation_reference, CLOCK)
    validation_hash = dataset_hash
    if args.validation_job:
        # 旧数据对照使用与 v3 相同的独立验证集。
        validation, validation_hash = load_auxiliary(args.validation_job, data['train']['context'].shape[-1],
                                                      as_control, interpolation_reference, CLOCK)
        auxiliary['validation'] = validation['validation']
        del validation
    parent_hash = digest(args.parent)
    official_hash = digest(args.job / 'official_training_copy.ckpt')
    parent = torch.load(args.parent, map_location='cpu')
    if parent['parent_sha256'] != official_hash or parent['start'] != args.start or parent['stride'] != args.stride:
        raise RuntimeError('parent does not match the official lineage or denoising schedule')
    module.load_state_dict(parent['adapter'], strict=True)
    adapter = DistributedDataParallel(module, device_ids=[device.index]) if world > 1 else module
    if rank == 0:
        print('WARM_START', parent['step'], parent_hash, flush=True)
    optimizer = torch.optim.AdamW(module.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    sampler = torch.Generator().manual_seed(1127 + rank)
    best = float('inf')
    initial = 0
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        if state['stage2_parent_sha256'] != parent_hash or state['start'] != args.start or state['stride'] != args.stride:
            raise RuntimeError('resume checkpoint belongs to a different stage-2 lineage or schedule')
        if (state['world'], state.get('planned_steps'), state.get('arm'), state.get('resume_config')) != (
            world, args.steps, args.name, [args.batch, args.accum, args.warm_data, args.amp, args.lr]
        ) or state.get('auxiliary_dataset_sha256') != dataset_hash or state.get('validation_dataset_sha256') != validation_hash:
            raise RuntimeError('resume requires the same DDP topology')
        module.load_state_dict(state['adapter'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        initial = state['step']
        best = state['best']
        torch.set_rng_state(state['rng'][rank]['cpu'].cpu())
        torch.cuda.set_rng_state(state['rng'][rank]['cuda'].cpu(), device)
        sampler.set_state(state['rng'][rank]['sampler'].cpu())
        if rank == 0:
            print('RESUMED', initial, 'synthetic', len(auxiliary['train']['state']), dataset_hash, flush=True)
    if rank == 0:
        blank = torch.zeros((2, 3), device=device)
        sample = gather(data['dev'], slice(0, 2), device)
        with torch.no_grad():
            condition, offset = module(sample['context'], sample['anchor'], blank)
        assert torch.equal(condition, sample['context']) and torch.count_nonzero(offset) == 0
        if not initial and args.name == 'waymo_plus':
            diag = validate_auxiliary(net, module, auxiliary['validation'], device, sample_short,
                                      args.start, args.stride, stats)
            write_json(args.job / 'synthetic_baseline.json', diag)
            print('SYNTHETIC BASELINE', json.dumps(diag['all']), flush=True)
        if not initial:
            baseline = evaluate(net, module, data['dev'], device, args.eval_count, args.start, args.stride)
            write_json(args.job / f'{args.name}_baseline.json', baseline)
            print('BASELINE', json.dumps(baseline), flush=True)
    if world > 1:
        dist.barrier()
    clock = time.monotonic()
    measured = 0
    stop = min(args.steps, args.pause_after or args.steps)
    for step in range(initial+1, stop+1):
        optimizer.zero_grad(set_to_none=True)
        lr_factor = min(1., step / max(1, min(1000, args.steps//10)))
        lr_factor *= .15 + .85*(1. + np.cos(np.pi*step/args.steps)) * .5
        optimizer.param_groups[0]['lr'] = args.lr * lr_factor
        for micro in range(args.accum):
            size = len(data['train']['state'])
            if args.warm_data and step < args.warm_data:
                size = min(size, 20000 + int((size - 20000) * step / args.warm_data))
            rows = torch.randint(0, size, (args.batch,), generator=sampler)
            batch = gather(data['train'], rows, device)
            mask = torch.ones_like(batch['anchor'][..., 0])
            context, temporal = adapter(batch['context'], batch['anchor'], mask)
            noise = torch.randn((1+(args.start-1)//args.stride, *batch['label'].shape), device=device)
            with torch.cuda.amp.autocast(enabled=args.amp, dtype=torch.float16):
                controls, states = sample_short(net, context, temporal, batch, noise, args.start, args.stride)
            positions = states[..., :2].float()
            errors = torch.linalg.vector_norm(positions[:, IDS]-batch['anchor'], dim=-1)
            real = motion_profile(batch)
            pred = motion_profile(batch, states)
            motion = sum(F.smooth_l1_loss(pred[key] / scale, real[key] / scale)
                         for key, scale in (('speed_mps', 5.), ('longitudinal_accel_mps2', 2.),
                                            ('yaw_rate_radps', .3), ('lateral_accel_mps2', 2.),
                                            ('longitudinal_jerk_mps3', 5.))) / 5.
            loss = (F.smooth_l1_loss(controls, batch['label'])
                    + .5*F.smooth_l1_loss(positions, batch['position'])
                    + 3.*F.smooth_l1_loss(errors, torch.zeros_like(errors), beta=.25)
                    + .5*(errors.amax(dim=1)-.25).clamp_min(0).mean() + .2*motion)
            if not torch.isfinite(loss):
                raise RuntimeError('non-finite loss')
            scaler.scale(loss/args.accum).backward()
        if args.name == 'waymo_plus' and step % 5 == 0:
            aux_loss = auxiliary_loss(net, adapter, auxiliary['train'], step, rank, args.batch,
                                      device, sample_short, args.start, args.stride, False)
            if not torch.isfinite(aux_loss):
                raise RuntimeError(f'non-finite synthetic anchor loss at {step}')
            scaler.scale(.5 * aux_loss / args.accum).backward()
            if rank == 0 and (step == initial+5 or step % 100 == 0):
                print('ANCHOR_AUX', step, 'loss', round(float(aux_loss.detach()), 6), flush=True)
        scaler.unscale_(optimizer)
        gradient = nn.utils.clip_grad_norm_(module.parameters(), 1.)
        if not torch.isfinite(gradient):
            if not args.amp:
                raise RuntimeError('non-finite gradient')
            scaler.step(optimizer)
            scaler.update()
            if rank == 0:
                print('AMP skipped step', step, flush=True)
        else:
            scaler.step(optimizer)
            scaler.update()
            measured += 1
        # AMP 溢出时保留该里程碑的验证与恢复文件。
        if measured and rank == 0 and (step == initial+1 or step % 10 == 0):
            elapsed = time.monotonic() - clock
            print('STEP', step, 'loss', round(float(loss), 5), 'gradient', round(float(gradient), 5),
                  'sec_per_step', round(elapsed/measured, 3), flush=True)
        if step == stop or step % args.interval == 0 or (args.full_interval and step % args.full_interval == 0):
            if rank == 0:
                full = bool(args.full_interval and (step % args.full_interval == 0 or step == args.steps))
                count = len(data['dev']['state']) if full else args.eval_count
                metrics = evaluate(net, module, data['dev'], device, count, args.start, args.stride)
                metrics['synthetic_validation'] = validate_auxiliary(
                    net, module, auxiliary['validation'], device, sample_short, args.start, args.stride, stats)
                metrics['auxiliary_dataset_sha256'] = dataset_hash
                metrics['validation_dataset_sha256'] = validation_hash
                print('VALIDATION', step, json.dumps(metrics), flush=True)
                write_json(args.job / f'{args.name}_{step:06d}_metrics.json', metrics)
            rng = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device), sampler=sampler.get_state())
            if world > 1:
                gathered = [None] * world
                dist.all_gather_object(gathered, rng)
            else:
                gathered = [rng]
            if rank == 0:
                score = metrics['refiner']['terminal_p95_m']
                eligible = full or not args.full_interval
                is_best = eligible and score < best
                best = min(best, score) if eligible else best
                payload = dict(step=step, adapter=module.state_dict(), optimizer=optimizer.state_dict(),
                               scaler=scaler.state_dict(), rng=gathered, world=world, best=best,
                               parent_sha256=official_hash, stage2_parent_sha256=parent_hash,
                               auxiliary_dataset_sha256=dataset_hash,
                               start=args.start, stride=args.stride, planned_steps=args.steps,
                               validation_dataset_sha256=validation_hash,
                               arm=args.name, resume_config=[args.batch, args.accum, args.warm_data, args.amp, args.lr])
                checkpoint(args.job / f'{args.name}_latest.pt', payload)
                if full or step == stop:
                    checkpoint(args.job / f'{args.name}_step{step:06d}.pt', payload)
                if is_best:
                    checkpoint(args.job / f'{args.name}_best.pt', payload)
                measured = 0
                clock = time.monotonic()
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--name', required=True, choices=('waymo_only','waymo_plus'))
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--noise-start', dest='start', type=int, default=20)
    parser.add_argument('--stride', type=int, default=10)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--accum', type=int, default=1)
    parser.add_argument('--interval', type=int, default=50)
    parser.add_argument('--eval-count', type=int, default=128)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--validation-job', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--pause-after', type=int)
    parser.add_argument('--warm-data', type=int, default=0)
    parser.add_argument('--full-interval', type=int, default=0)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--amp', action='store_true')
    train(parser.parse_args())
