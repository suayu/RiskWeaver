"""Safe-Sim 的目标车时空锚点条件细化。"""
import hashlib
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline
import torch
from torch import nn

from policies.joint_safety import NoSafeJointCandidate
from policies.safe_sim_adapter import _transform_points

DT = .1


def as_control(speed, yaw, initial_speed, initial_yaw):
    return np.column_stack((
        np.diff(np.r_[initial_speed, speed]) / DT,
        np.diff(np.unwrap(np.r_[initial_yaw, yaw])) / DT,
    )).astype(np.float32)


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

    def forward(self, context, points, mask, anchor_times):
        clock = anchor_times.expand(len(points), -1)
        tokens = torch.cat((points / 20., clock[..., None] / 3., mask[..., None]), dim=-1)
        encoded = self.encoder(tokens) * mask[..., None]
        distance = (self.clock[:, None] - anchor_times[None, :]).abs()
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


def proposal_controls(points, times, speed, dt, horizon):
    nodes = np.r_[0., times]
    values = np.vstack((np.zeros(2), points))
    secants = np.diff(values, axis=0)/np.diff(nodes)[:, None]
    tangents = np.vstack(([speed, 0.], (secants[:-1]+secants[1:])*.5, secants[-1]))
    clock = (np.arange(horizon)+1)*dt
    ref = CubicHermiteSpline(nodes, values, tangents)(np.minimum(clock, nodes[-1]))
    ref += np.maximum(clock-nodes[-1], 0)[:,None]*tangents[-1]
    vectors = np.diff(np.vstack((np.zeros(2), ref)), axis=0)/dt
    velocity = np.linalg.norm(vectors, axis=1)
    yaw = np.arctan2(vectors[:,1], vectors[:,0])
    for index in range(len(yaw)):
        if velocity[index] < .15:
            yaw[index] = yaw[index-1] if index else 0.
    return as_control(velocity, yaw, speed, 0.)



class TrainedAnchorRefiner:
    """仅替换目标车候选，联合选择仍由原包装器执行。"""

    def __init__(self, path, backbone_path, device):
        path = Path(path)
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        with Path(backbone_path).open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != checkpoint["parent_sha256"]:
            raise RuntimeError("trained anchor adapter backbone hash mismatch")
        if (checkpoint["start"], checkpoint["stride"]) != (20, 7):
            raise RuntimeError("trained anchor adapter schedule mismatch")
        self.step = int(checkpoint["step"])
        self.module = AnchorAdapter(384).to(device)
        self.module.load_state_dict(checkpoint["adapter"], strict=True)
        self.module.eval().requires_grad_(False)

    @torch.no_grad()
    def refine(self, net, frame, safe_batch, model_batch, action, info, intent, interval):
        from tbsim.utils.batch_utils import batch_utils

        points = np.asarray(intent["anchors"], dtype=np.float32)
        times = np.asarray(intent.get("anchor_times_s", np.arange(4) * interval), dtype=float)
        if points.shape != (4, 2) or times.shape != (4,) or abs(frame.dt - DT) > 1e-6:
            return action, None
        if not np.isfinite(points).all() or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("invalid trained anchor conditioning")
        times = times[1:] - DT * (frame.step - int(intent["source_step"]))
        active = (times >= DT - 1e-6) & (times <= 32 * DT + 1e-6)
        rows = np.flatnonzero(safe_batch.row_to_agent_id == int(intent["target_id"]))
        if not active.any() or not len(rows):
            return action, None
        row = int(rows[0])
        samples = info.get("action_samples")
        if not isinstance(samples, dict) or samples["positions"].shape[-2] != 32:
            raise NoSafeJointCandidate("trained_adapter_requires_joint_candidates")

        # 保留其他交通参与者的同编号候选，只细化指定目标车。
        positions, yaws = samples["positions"].clone(), samples["yaws"].clone()
        anchors = _transform_points(points[1:], safe_batch.agent_from_world[row])
        obs = {k: model_batch[k][row:row + 1] for k in ("image", "agent_hist", "neigh_hist", "curr_speed")}
        initial = batch_utils().get_current_states(obs, net.diffnet.dyn.type())
        n = positions.shape[1]
        device = positions.device
        points_tensor = torch.as_tensor(anchors, dtype=torch.float32, device=device).expand(n, -1, -1)
        mask = torch.as_tensor(active, dtype=torch.float32, device=device).expand(n, -1)
        clock = torch.as_tensor(times.clip(0), dtype=torch.float32, device=device)
        context, temporal = self.module(net._encode_history(obs).float().expand(n, -1), points_tensor, mask, clock)
        proposal = proposal_controls(anchors[active], times[active], float(initial[0, 2]), DT, 32)
        batch = dict(state=initial.expand(n, -1), proposal=torch.from_numpy(proposal).to(device).expand(n, -1, -1))
        _, state = sample_short(net, context, temporal, batch, torch.randn((3, n, 32, 2), device=device), 20, 7)
        if not torch.isfinite(state).all():
            raise NoSafeJointCandidate("trained_adapter_nonfinite")
        positions[row], yaws[row] = state[..., :2], state[..., 3:4]
        info["action_samples"] = dict(samples, positions=positions, yaws=yaws)
        return type(action)(positions=positions[:, 0], yaws=yaws[:, 0]), (row, times[active], anchors[active])

    def audit(self, action, details):
        row, times, anchors = details
        indices = np.rint(times / DT).astype(int) - 1
        error = np.linalg.norm(action.positions[row, indices].detach().cpu().numpy() - anchors, axis=-1)
        return dict(checkpoint_step=self.step, sha256=self.sha256, active_anchor_count=len(times),
                    relative_times_s=times.tolist(), anchor_errors_m=error.tolist(), max_error_m=float(error.max()))
