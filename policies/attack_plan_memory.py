"""场内任务记忆，和单次轨迹窗口分开；不跨场读取或执行旧控制。"""
import copy
import math
import uuid
from policies.action_progress import measure, assess


class PlanMemory:
    def __init__(self):
        self.reset()

    def reset(self):
        self.scene = None
        self.task = None
        self.history = []
        self.window = None
        self.last_tick = -1
        self.next_query = -1
        self.last_signature = None
        self.last_rejection = None

    def close(self, reason):
        if self.task:
            t = self.task
            self.history.append(
                dict(
                    plan_id=t["plan_id"],
                    actor=t["actor"],
                    goal=t["goal"],
                    completed=t["completed"],
                    reason=reason,
                    feedback=t.get("feedback"),
                )
            )
            self.history = self.history[-3:]
        self.task = self.window = None

    def observe(self, scene, tick, dt, ids, states, active, ego):
        # 每帧更新。世界重建、帧号倒退或原车消失均禁止沿用旧轨迹。
        if self.scene != scene or tick < self.last_tick:
            self.reset()
            self.scene = scene
        if tick == self.last_tick:
            return None
        self.last_tick = tick
        t = self.task
        if not t:
            return None
        if t["actor"] not in ids or not active[ids.index(t["actor"])]:
            self.close("actor_lost")
            return "actor_lost"
        i = ids.index(t["actor"])
        t["index"] = i
        if not self.window:
            if (tick - t["last_commit"]) * dt > 6:
                self.close("wait_timeout")
                return "wait_timeout"
            return None
        w = self.window
        age = (tick - w["tick"]) * dt
        if age <= 0:
            return None
        fb = assess(t, measure(states[i], ego), (tick - t["since"]) * dt)
        # 按当前执行窗口的相对时间，记录实际车身中心与计划位置的差异。
        u = min(3.0, age)
        j = min(int(u), 2)
        a, b = w["anchors"][j : j + 2]
        ref = [x + (y - x) * (u - j) for x, y in zip(a, b)]
        fb.update(
            frame=int(tick),
            window_s=round(age, 3),
            anchor_error_m=round(math.dist(ref, states[i][:2]), 3),
        )
        t["observed"] = True
        if t.get("direct"):
            # 自由动作无需命中旧原语。只回传测量，下一次模型决策负责判断语义完成。
            fb.pop("condition", None)
            t["feedback"] = fb
            return None
        t["feedback"] = fb
        w["hits"] = w["hits"] + 1 if fb["condition"] else 0
        w["misses"] = w["misses"] + 1 if fb["anchor_error_m"] > 4 else 0
        w["confirmed"] = w["hits"] >= 3 and age >= 1
        if w["confirmed"]:
            return "condition_confirmed"
        if w["misses"] >= 5 and age >= 1.5:
            return "tracking_deviation"
        return None

    def observe_env(self, env):
        states = env.data_dict["agent"][-1]
        ids = list(getattr(env, "rw_actor_ids", range(len(states))))
        return self.observe(
            str(getattr(env, "current_scene_id", "bev")),
            int(env.current_step),
            float(getattr(env, "dt", 0.1)),
            ids,
            states,
            env.agent_active,
            env.ego_state,
        )

    def reject(self, request_id, tick, reason):
        """只撤销当前请求，避免无引导的回退帧被记成执行进度。"""
        t = self.task
        if not self.window or not t or not request_id or request_id != t.get("request_id"):
            return None
        sent = int(tick) > self.window["tick"]
        status = "interrupted" if sent else "not_executed"
        if not sent:
            t["attempts"] = max(0, t["attempts"] - 1)
        self.last_rejection = dict(request_id=request_id, tick=int(tick), reason=reason, status=status)
        t.update(phase="unfinished", last_window_end=status, rejection=self.last_rejection)
        self.window = None
        return status

    def settle(self, reason):
        if not self.window:
            return
        w, t = self.window, self.task
        self.window = None
        if "feedback" not in t or t["feedback"]["frame"] <= w["tick"]:
            self.close("unobserved")
            return
        t["last_window_end"] = reason
        if t.get("direct"):
            t["phase"] = "review"
            return
        if w["confirmed"]:
            t["completed"].append(t["action"])
            t["remaining"] = t["remaining"][1:]
            t["phase"] = "advance" if t["remaining"] else "complete"
            t["attempts"] = 0
            if not t["remaining"]:
                self.close("complete")
        elif t["attempts"] >= 3:
            self.close("progress_timeout")
        else:
            t["phase"] = "unfinished"

    def context(self):
        data = dict(active=self.task, recent=self.history)
        if self.last_rejection:
            data["last_rejection"] = self.last_rejection
        return copy.deepcopy(data)

    def commit(self, env, plan):
        # 只在仿真入口采用了新计划后登记。需下一帧真实回读才会产生进度。
        i = int(plan["attack_target_id"])
        states = env.data_dict["agent"][-1]
        actor = int(getattr(env, "rw_actor_ids", range(len(states)))[i])
        spec = plan.get("program") or dict(
            goal=plan["strategy"], steps=[plan["strategy"]], source="catalog"
        )
        steps = spec["steps"]
        t = self.task
        tick = int(env.current_step)
        direct = spec.get("source") == "llm" and "expected_relation" in spec
        if direct and t and spec.get("decision") == "NEW":
            self.close("replaced")
            t = None
        if t and actor != t["actor"]:
            self.close("switch: " + plan.get("reason", "")[:120])
            t = None
        if not t:
            t = self.task = dict(
                plan_id=uuid.uuid4().hex,
                revision=0,
                actor=actor,
                completed=[],
                attempts=0,
            )
        if t.get("remaining") != steps:
            t["revision"] += 1
        if t.get("action") != steps[0] or t.get("phase") == "advance":
            t.update(start=measure(states[i], env.ego_state), since=tick, attempts=0)
        t.update(
            index=i,
            goal=spec["goal"],
            source=spec["source"],
            action=steps[0],
            remaining=steps,
            phase="executing",
            last_commit=tick,
            attempts=t["attempts"] + 1,
            last_anchors=plan["anchors"],
            request_id=plan["request_id"],
        )
        if direct:
            t.update(direct=True, program=copy.deepcopy(spec), observed=False)
            # 不让上一窗口的反馈与结束原因冒充当前动作的执行证据。
            for key in ("feedback", "last_window_end", "rejection"):
                t.pop(key, None)
        self.window = dict(
            tick=tick, anchors=plan["anchors"], hits=0, misses=0, confirmed=False
        )
        # 成功执行后按阶段完成信号触发，空闲冷却不延误动作衔接。
        self.next_query = tick + max(1, round(1 / float(env.dt)))
        return t["plan_id"]
