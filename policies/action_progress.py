"""用实际回读推进任务，不从已发送的控制推断执行成功。"""
import math
import numpy as np


def measure(car, ego):
    car, ego = np.asarray(car, float), np.asarray(ego, float)
    c, s = np.cos(ego[4]), np.sin(ego[4])
    rel = car[:2] - ego[:2]
    return dict(
        speed=round(math.hypot(*car[2:4]), 3),
        ego_speed=round(math.hypot(*ego[2:4]), 3),
        s=round(float(rel @ [c, s]), 3),
        d=round(float(rel @ [-s, c]), 3),
        alignment=round(math.cos(car[4] - ego[4]), 3),
        half_lengths=float((car[5] + ego[5]) / 2)
        if min(len(car), len(ego)) > 5
        else 4.5,
    )


def assess(task, now, elapsed):
    # 条件按原语共享。前方、后方、并排行驶分开记，不以是否发生接触验收。
    start = task["start"]
    dv = now["speed"] - start["speed"]
    ds = now["s"] - start["s"]
    dd = now["d"] - start["d"]
    aligned = now["alignment"] > 0.9
    ahead = now["s"] > now["half_lengths"]
    op = task["action"]
    tests = {
        "speed_up": dv > 0.5,
        "slow_down": dv < -0.5,
        "hold": abs(dv) < 0.6 and elapsed >= 2.8,
        "stop": now["speed"] < 0.3,
        "match": abs(now["speed"] - now["ego_speed"]) < 0.6 and elapsed >= 1.5,
        "left": dd > 2.5 and aligned,
        "right": dd < -2.5 and aligned,
        "lane_change": abs(dd) > 2.5 and aligned,
        "pass": aligned and ahead and abs(now["d"]) >= 1.5,
        "cut_in": aligned and ahead and abs(start["d"]) >= 1.5 and abs(now["d"]) < 1.5,
    }
    return dict(
        now=now,
        delta_speed=round(dv, 3),
        delta_s=round(ds, 3),
        delta_d=round(dd, 3),
        elapsed=round(elapsed, 3),
        condition=bool(tests.get(op, False)),
        relative_position="ahead"
        if ahead
        else ("behind" if now["s"] < -now["half_lengths"] else "alongside"),
    )
