"""ICLR 2025 Diffusion Planner 的结构化 BEV 推理适配。"""
import os
from pathlib import Path
import sys

import numpy as np


def direction(yaw):
    return np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)


def polyline(line):
    line = np.asarray(line)
    line = line[np.isfinite(line).all(axis=1)]
    if len(line) < 2:
        return line
    return line[np.r_[True, np.linalg.norm(np.diff(line, axis=0), axis=1) > 1e-5]]


def features(frame, cfg, previous=None):
    # nuPlan 以自车后轴为原点，Scenario Dreamer 存储车身中心。
    ego = frame.ego_state_global
    yaw = ego[4]
    offset = 1.67
    origin = ego[:2] - offset * direction(yaw)
    rotation = np.stack((direction(yaw), direction(yaw + np.pi / 2)), axis=1)
    velocity = ego[2:4] @ rotation
    speed = np.linalg.norm(velocity)
    yaw_rate = 0.0 if previous is None else np.angle(np.exp(1j * (yaw - previous[4]))) / frame.dt
    yaw_rate = np.clip(yaw_rate, -.95, .95) if speed >= .2 else 0.0
    acceleration = np.zeros(2) if previous is None else (ego[2:4] - previous[2:4]) @ rotation / frame.dt
    ego_input = [0, 0, 1, 0, velocity[0], velocity[1] - offset * yaw_rate,
                 *acceleration, np.arctan2(3.09 * yaw_rate, max(speed, .2)), yaw_rate]
    neighbors = np.zeros((cfg.agent_num, cfg.time_len, 11), np.float32)
    active = np.flatnonzero(frame.active_mask)
    order = active[np.argsort(np.linalg.norm(frame.states_global[active, :2] - origin, axis=1))]
    for slot, idx in enumerate(order[:cfg.agent_num]):
        history = frame.history_global[idx, -cfg.time_len:]
        mask = frame.history_mask[idx, -cfg.time_len:]
        tail = neighbors[slot, -len(history):]
        tail[mask, :8] = np.column_stack(((history[mask, :2] - origin) @ rotation,
            direction(history[mask, 4] - yaw), history[mask, 2:4] @ rotation,
            history[mask, 6], history[mask, 5]))
        tail[:, 8:] = frame.agent_types[idx, 1:4]
    static = np.zeros((cfg.static_objects_num, 10), np.float32)
    objects = frame.static_obstacles_global
    order = np.argsort(np.linalg.norm(objects[:, :2] - origin, axis=1))
    for slot, row in enumerate(objects[order[:len(static)]]):
        static[slot, :6] = [*((row[:2] - origin) @ rotation), *direction(row[2] - yaw), row[4], row[3]]
        static[slot, 9] = 1  # 使用官方 generic object 类别。

    def encode(lines, count, points):
        result = np.zeros((count, points, 12), np.float32)
        for index, line in enumerate(lines[:count]):
            distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            samples = np.linspace(0, distance[-1], points)
            xy = (np.column_stack([np.interp(samples, distance, line[:, i]) for i in range(2)]) - origin) @ rotation
            result[index, :, :2] = xy
            result[index, :-1, 2:4] = np.diff(xy, axis=0)
            # 当前地图只有中心线。边界偏移用标称半宽，信号灯使用官方未知类别。
            tangent = np.gradient(xy, axis=0)
            normal = tangent[:, [1, 0]] * [-1, 1]
            normal *= 1.75 / np.maximum(1e-6, np.linalg.norm(normal, axis=1)[:, None])
            result[index, :, 4:6] = normal
            result[index, :, 6:8] = -normal
            result[index, :, 11] = 1
        return result

    lanes = [line for source in frame.lanes_global if len(line := polyline(source)) > 1]
    lanes.sort(key=lambda line: np.min(np.linalg.norm(line - origin, axis=1)))
    route = polyline(frame.route_global)
    if len(route) < 2:
        raise ValueError("Diffusion Planner requires a nondegenerate route")
    nearest = max(0, int(np.argmin(np.linalg.norm(route - origin, axis=1))) - 2)
    route = route[min(nearest, len(route) - 2):]
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    cuts = np.unique(np.r_[0, np.searchsorted(distance, np.arange(20, distance[-1], 20)), len(route)-1])
    route_lines = [route[a:b+1] for a, b in zip(cuts[:-1], cuts[1:])]
    data = dict(ego_current_state=np.asarray(ego_input, np.float32), neighbor_agents_past=neighbors,
                static_objects=static, lanes=encode(lanes, cfg.lane_num, cfg.lane_len),
                route_lanes=encode(route_lines, cfg.route_num, cfg.route_len))
    for key in ('lanes', 'route_lanes'):
        data[key + '_speed_limit'] = np.zeros((len(data[key]), 1), np.float32)
        data[key + '_has_speed_limit'] = np.zeros((len(data[key]), 1), bool)
    return data, origin, rotation


class EgoDiffusion:
    def __init__(self, device):
        import torch

        assets = Path(os.environ.get('RW_EGO_DIFFUSION_ASSETS',
                      Path(__file__).resolve().parents[1] / 'work/ego_planner_assets'))
        for name in ('vendor', 'nuplan-devkit', 'Diffusion-Planner'):
            path = str(assets / name)
            if path not in sys.path:
                sys.path.append(path)
        from diffusion_planner.utils.config import Config
        from diffusion_planner.model.diffusion_planner import Diffusion_Planner

        self.torch = torch
        self.device = torch.device(device)
        self.cfg = Config(assets / 'args.json', guidance_fn=None)
        self.cfg.device = str(self.device)
        self.model = Diffusion_Planner(self.cfg)
        state = torch.load(assets / 'model.pth', map_location='cpu', weights_only=True)['ema_state_dict']
        self.model.load_state_dict({key.removeprefix('module.'): value for key, value in state.items()})
        self.model.to(self.device).eval()

    def predict(self, frame, previous=None, seed=0):
        torch = self.torch
        data, origin, rotation = features(frame, self.cfg, previous)
        inputs = {key: torch.from_numpy(value)[None].to(self.device) for key, value in data.items()}
        devices = [self.device.index or 0] if self.device.type == 'cuda' else []
        # 自车采样使用独立随机序列，防止改变背景交通的随机数。
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.random.default_generator.manual_seed(seed)
            for device in devices:
                torch.cuda.default_generators[device].manual_seed(seed)
            _, output = self.model(self.cfg.observation_normalizer(inputs))
        trajectory = output['prediction'][0, 0].cpu().numpy()
        if trajectory.shape != (self.cfg.future_len, 4) or not np.isfinite(trajectory).all():
            raise ValueError("invalid Diffusion Planner trajectory")
        yaw = frame.ego_state_global[4] + np.arctan2(trajectory[:, 3], trajectory[:, 2])
        positions = trajectory[:, :2] @ rotation.T + origin + 1.67 * direction(yaw)
        return np.column_stack((positions, yaw))
