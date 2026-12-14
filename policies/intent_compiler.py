"""只将当前原语编译为 0/1/2/3 秒稀疏位置，沿可用道路参考线采样。"""
import math
import numpy as np
from policies.intent_validation import validate_world_intent
from policies.action_progress import measure


def axis(car):
    c, s = np.cos(car[4]), np.sin(car[4])
    return np.array([c, s]), np.array([-s, c])


def lane_reference(env, car):
    # 同向最近线段投影，延伸仅使用原生有向连接，不将分流道路简单拼接。
    f, left = axis(car)
    best = None
    lanes = env.scenario_dict.get("lanes", [])
    for i, raw in enumerate(lanes):
        p = np.asarray(raw, float)[:, :2]
        if len(p) < 2:
            continue
        v = np.diff(p, axis=0)
        lens = np.linalg.norm(v, axis=1)
        u = v / np.maximum(lens[:, None], 1e-8)
        q = p[:-1] + u * np.clip(((car[:2] - p[:-1]) * u).sum(1), 0, lens)[:, None]
        score = np.linalg.norm(q - car[:2], axis=1) + 5 * (1 - u @ f)
        j = int(score.argmin())
        if u[j] @ f > 0.9 and score[j] < 2.5 and (best is None or score[j] < best[0]):
            best = (score[j], i, np.vstack([q[j], p[j + 1 :]]))
    if best is None:
        return None
    _, i, path = best
    edges = getattr(env, "rw_edges", ())
    for _ in range(6):
        if len(path) < 2:
            break
        options = []
        for a, b in edges:
            if a != i:
                continue
            line = np.asarray(lanes[b], float)[:, :2]
            if len(line) < 2 or np.linalg.norm(line[0] - path[-1]) > 2:
                continue
            v = line[1] - line[0]
            options.append((float(v @ f) / max(np.linalg.norm(v), 1e-8), b))
        if not options:
            break
        _, i = max(options)
        path = np.vstack([path, np.asarray(lanes[i])[:, :2]])
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    return arc, path


def offer(engine, planner, env, state, i, action, reference):
    car = np.asarray(env.data_dict["agent"][-1][i], float)
    ego = np.asarray(env.ego_state, float)
    r = measure(car, ego)
    t = np.arange(4, dtype=float)
    f, left = axis(car)
    v = float(car[2:4] @ f)
    if v < -0.1:
        return None, "reverse"
    v = max(v, 0)
    cap = float(env.lane_speed_caps[i]) if hasattr(env, "lane_speed_caps") else 25.0
    if not math.isfinite(cap) or cap <= 0:
        return None, "limit"
    a = {
        "speed_up": 1.5,
        "slow_down": -1.5,
        "stop": -v / 3,
        "pass": 1.5,
        "match": (r["ego_speed"] - v) / 3,
    }.get(action, 0.0)
    if action == "pass" and (
        r["alignment"] < 0.9 or abs(r["d"]) < 1.5 or r["s"] > r["half_lengths"]
    ):
        return None, "not_parallel"
    a = float(np.clip(a, max(-2.0, -v / 3), min(2.0, max(0.0, (cap - v) / 3))))
    if (action in ("slow_down", "stop") and a > -0.05) or (
        action == "speed_up" and a < 0.2
    ):
        return None, "no_change"
    dist = v * t + 0.5 * a * t * t
    lateral = {"left": 3.5, "right": -3.5}.get(action, 0.0)
    if action == "cut_in":
        if r["alignment"] < 0.9 or not 1.5 <= abs(r["d"]) <= 5:
            return None, "not_adjacent"
        lateral = -r["d"]
    if reference is None:
        xy = car[:2] + dist[:, None] * f
        normal = np.tile(left, (4, 1))
    else:
        arc, path = reference
        travel = np.minimum(dist, arc[-1])
        xy = np.column_stack([np.interp(travel, arc, col) for col in path.T])
        xy += car[:2] - path[0]
        last = path[-1] - path[-2]
        xy += (
            np.maximum(0.0, dist - arc[-1])[:, None]
            * last
            / max(np.linalg.norm(last), 1e-8)
        )
        tangent = np.gradient(xy, axis=0)
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-8)
    phase = t / 3
    xy += normal * (lateral * phase**2 * (3 - 2 * phase))[:, None]
    if lateral and (v < 1 or reference is None):
        return None, "missing_lane"
    if lateral:
        # 需有同向目标车道证据，过线时核对双方车身间隔。
        dest = lane_reference(env, np.r_[xy[-1], car[2:]])
        if dest is None or np.linalg.norm(dest[1][0] - xy[-1]) > 1.5:
            return None, "no_destination"
        dense = np.linspace(0, 3, 31)
        delta = (
            np.column_stack([np.interp(dense, t, col) for col in xy.T])
            - ego[:2]
            - dense[:, None] * ego[2:4]
        )
        forward, normal_ego = axis(ego)
        cross = np.abs(delta @ normal_ego) <= (ego[6] + car[6]) / 2
        gap = delta @ forward
        clearance = r["half_lengths"] + max(2.0, r["ego_speed"])
        if np.any(np.abs(gap[cross]) < clearance):
            return None, "insufficient_clearance"
        if action == "cut_in" and (
            gap[-1] < clearance or np.any(gap[cross] < clearance)
        ):
            return None, "no_front_gap"
    if np.max(np.linalg.norm(np.diff(xy, axis=0), axis=1)) > max(cap, v) + 0.05:
        return None, "speed_limit"
    estimate, reason = engine.builder.screen(env, i, xy, env.scenario_dict["lanes"])
    if reason:
        return None, reason
    strategy = {
        "left": "lane_change",
        "right": "lane_change",
        "pass": "speed_up",
        "stop": "slow_down",
        "match": "speed_up" if a > 0 else "slow_down",
        "hold": "maintain_speed",
    }.get(action, action)
    row = dict(
        target_id=i,
        strategy=strategy,
        maneuver=action,
        anchors=xy.tolist(),
        duration=round(3 / float(env.dt)),
        attack_family="interaction",
        **estimate
    )
    verdict = validate_world_intent(planner, state, row)
    if not verdict["accepted"]:
        return None, verdict["reason"]
    return row, None
