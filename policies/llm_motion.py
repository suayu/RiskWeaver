"""D3 闭环。模型在一次回复中提出、选择并参数化动作，程序负责物理量与执行身份。"""
import hashlib
import json
import math
import uuid

import numpy as np

from policies.action_progress import measure
from policies.ego_profile import clean_json
from policies.intent_validation import canonical_hash
from policies.llm_adversarial_planner import ModelOutputError


def observations(env, state):
    # 运行时编号跨周期稳定。数组下标只在本帧映射，不让模型猜测。
    states = env.data_dict["agent"][-1]
    ids = getattr(env, "rw_actor_ids", range(len(states)))
    caps = getattr(env, "lane_speed_caps", None)
    cars = {}
    for a in state["agents"]:
        i = int(a["id"])
        if (
            a.get("type", "vehicle") != "vehicle"
            or not 0 <= i < len(states)
            or not env.agent_active[i]
        ):
            continue
        car = np.asarray(states[i], float)
        cap = (
            float(caps[i])
            if caps is not None and i < len(caps) and caps[i] is not None
            else 25.0
        )
        if not np.isfinite(cap) or cap <= 0:
            cap = 25.0
        speed = math.hypot(*car[2:4])
        obs = dict(
            actor_id=int(ids[i]),
            state=car[:7].tolist(),
            relative=measure(car, env.ego_state),
            speed_ceiling_mps=min(35.0, max(cap, speed)),
            history=[h for h in a.get("history", []) if h.get("valid")][-11::5],
        )
        cars[int(ids[i])] = (i, obs)
    return cars


def anchors_for(obs, delta):
    """三段恒加速度积分。首点与初速来自回读，不引入车道投影或目标距离约束。"""
    if (
        not isinstance(delta, list)
        or len(delta) != 3
        or any(
            not isinstance(row, list)
            or len(row) != 2
            or any(type(x) not in (int, float) or abs(x) > 1e6 for x in row)
            for row in delta
        )
    ):
        raise ValueError("delta_v: expected three numeric pairs")
    dv = np.asarray(delta, float)
    car = np.asarray(obs["state"], float)
    c, s = math.cos(car[4]), math.sin(car[4])
    v = np.vstack([car[2:4], car[2:4] + np.cumsum(dv @ [[c, s], [-s, c]], axis=0)])
    speeds = np.linalg.norm(v, axis=1)
    # 合并动力学检查。每秒增量有界时，梯形积分也保证首段及相邻弦速度之差有界。
    if not np.isfinite(v).all() or np.max(np.linalg.norm(dv, axis=1)) > 4.0 + 1e-8:
        raise ValueError("dynamics: acceleration exceeds 4 m/s^2 or nonfinite")
    if np.max(speeds[1:]) > obs["speed_ceiling_mps"] + 0.05:
        raise ValueError("dynamics: reduce resultant speed to speed_ceiling_mps")
    # 弯道只依据速度方向与车身朝向，忽略静止时未定义的速度方向。
    heading = np.arctan2(v[:, 1], v[:, 0])
    bending = (speeds > 0.05) & (np.cos(heading - car[4]) < math.cos(math.radians(25)))
    if np.any((bending[:-1] | bending[1:]) & (np.diff(speeds) > 0.05)):
        raise ValueError("dynamics: no acceleration in turns over 25 degrees")
    points = np.vstack([car[:2], car[:2] + np.cumsum((v[1:] + v[:-1]) * 0.5, axis=0)])
    return points.tolist(), [
        dict(t_s=j, xy_m=p.tolist(), v_mps=float(speeds[j]), yaw_rad=float(heading[j]))
        for j, p in enumerate(points)
    ]


def compile_selected(reply, cars, dt, request_id):
    # 仅校验被选方案的协议与对象，不用未选方案、动机词表或动作词表否决它。
    if not isinstance(reply, dict):
        raise ValueError("expected JSON object")
    decision = reply.get("decision")
    if decision in ("WAIT", "ABORT", "COMPLETE"):
        return None
    if decision not in ("NEW", "REVISE", "CONTINUE"):
        raise ValueError("decision required")
    options = reply.get("strategies")
    k = reply.get("selected")
    if (
        not isinstance(options, list)
        or type(k) != int
        or not 0 <= k < len(options)
        or not isinstance(options[k], dict)
    ):
        raise ValueError("selected must index strategies")
    option = options[k]
    steps = option.get("action_sequence")
    if (
        not isinstance(steps, list)
        or not steps
        or not all(isinstance(x, str) and x.strip() for x in steps)
    ):
        raise ValueError("action_sequence must contain action strings")
    fields = (
        "actor_goal",
        "traffic_evidence",
        "ego_test_objective",
        "expected_relation",
    )
    for key in fields:
        if not isinstance(reply.get(key), str) or not reply[key].strip():
            raise ValueError(key + " required")
    actor, ref = option.get("actor_id"), reply.get("reference_id")
    if (
        type(actor) != int
        or actor not in cars
        or (ref != "ego" and (type(ref) != int or ref not in cars or ref == actor))
    ):
        raise ValueError("use observed actor_id and a different reference_id or ego")
    i, obs = cars[actor]
    anchors, timed = anchors_for(obs, reply.get("delta_v"))
    program = dict(
        source="llm",
        actor_id=actor,
        reference_id=ref,
        goal=reply["actor_goal"],
        steps=steps,
        decision=decision,
        **{k: reply[k] for k in fields},
        completion_condition="observed_progress_then_model_review",
        abort_condition="actor_lost_or_execution_rejected_or_model_abort",
    )
    strategy = option.get("strategy")
    plan = dict(
        attack=True,
        attack_target_id=i,
        strategy=strategy
        if isinstance(strategy, str) and strategy.strip()
        else steps[0],
        attack_family="interaction",
        anchors=anchors,
        duration=round(3.0 / dt),
        reason=reply["traffic_evidence"],
        program=program,
        request_id=request_id,
        candidate_id=f"llm_{k}",
    )
    return plan, timed


def decision(engine, planner, env, state, instruction, trace, scene_image):
    mem = engine.memory
    tick = int(env.current_step)
    mem.next_query = tick + max(1, round(1.0 / float(env.dt)))
    cars = observations(env, state)
    request_id = uuid.uuid4().hex
    context = dict(candidates=[])
    trace.update(
        mode="D3",
        stage="observe",
        context=context,
        request_id=request_id,
        task_before=mem.context(),
    )

    def idle(reason):
        trace.update(plan_validation=reason, stage="idle")
        return dict(
            attack=False,
            attack_target_id=-1,
            anchors=[],
            strategy="none",
            reason=reason,
            request_id=request_id,
        )

    if not cars:
        return idle("no_visible_vehicle")
    path = "rw-d3/SKILL.md"
    raw = (engine.registry.root / path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != engine.registry.manifest["files"][path]:
        raise ValueError("skill_hash_mismatch")
    trace["skill_manifest"] = dict(
        version="D3", documents=[dict(path=path, sha256=digest)]
    )
    rag = getattr(engine, "rag_runtime", None)
    if rag is not None:
        try:
            context = rag.prepare_context(state, context, env)
            trace["context"] = context
        except Exception as error:
            trace["rag_failure"] = dict(error_type=type(error).__name__)
    payload = clean_json(
        dict(
            ego_state=state["ego_state"],
            vehicles=[o for _, o in cars.values()],
            task=mem.context(),
            instruction=instruction,
            knowledge=dict(documents=[]),
            context=context,
        )
    )
    trace["program_input"] = payload
    snapshot = canonical_hash(state)
    for attempt in range(engine.repairs + 1):
        if engine.calls >= engine.budget:
            return idle("skills_api_budget_exhausted")
        prompt = (
            raw.decode("utf8").strip()
            + "\n"
            + json.dumps(payload, ensure_ascii=False, allow_nan=False)
        )
        request = dict(repair=attempt, prompt=prompt)
        trace.setdefault("requests", []).append(request)
        trace["stage"] = "request"
        engine.calls += 1
        try:
            _, reply = planner._request_attack_plan(prompt, scene_image=scene_image)
            request["response"] = reply
            if (
                snapshot != canonical_hash(env.get_state_for_planning())
                or request_id in engine.seen
            ):
                return idle("duplicate_or_stale_response")
            result = compile_selected(reply, cars, float(env.dt), request_id)
        except (ValueError, ModelOutputError) as error:
            msg = str(error)[:160]
            trace.setdefault("repair_errors", []).append(msg)
            if attempt == engine.repairs:
                return idle("invalid_program")
            payload["repair_feedback"] = msg
            continue
        engine.seen.add(request_id)
        op = reply["decision"]
        trace.update(transition=op, response_summary=reply)
        if result is None:
            # 未实际执行的动作不能因模型判断而被记为已完成。
            if op == "ABORT":
                mem.close("aborted")
            if op == "COMPLETE" and mem.task and mem.task.get("observed"):
                mem.close("complete")
            return idle("no_attack")
        plan, timed = result
        context["candidates"] = [
            dict(
                candidate_id=plan["candidate_id"],
                target_id=plan["attack_target_id"],
                anchors=plan["anchors"],
                timed_anchors=timed,
                maneuver=plan["strategy"],
            )
        ]
        trace.update(
            plan_validation="accepted",
            stage="accepted",
            selected_candidate=plan["candidate_id"],
        )
        return plan
