"""动态多周期协议；模型自由选择目的及步骤，执行端只接受已核验的运动原语。"""
import json
import uuid
import hashlib
import numpy as np
from policies.intent_validation import canonical_hash
from policies.ego_profile import clean_json
from policies.action_template import RECIPES, OPS, parse
from policies.action_progress import measure
from policies.intent_compiler import lane_reference, offer
from policies.llm_adversarial_planner import ModelOutputError


def blank(reason):
    return dict(
        attack=False, attack_target_id=-1, strategy="none", anchors=[], reason=reason
    )


def decision(engine, planner, env, state, instruction, trace, scene_image):
    mem = engine.memory
    mode = engine.program_mode
    tick = int(env.current_step)
    task = mem.task
    trace.update(mode="multicycle_" + mode, task_before=mem.context())

    def idle(reason):
        trace.update(plan_validation=reason)
        return blank(reason)

    if tick < mem.next_query:
        return idle("waiting_for_evidence")
    if planner.use_obstacles or not getattr(planner, "allow_trajectory", True):
        raise ValueError("dynamic_program_requires_trajectory_only")
    # 对可见车辆做动作可用性预检，不将排序 ID 和运行时身份混用。
    actors, options, proofs, checks, refs = [], {}, {}, [], {}
    ids = getattr(env, "rw_actor_ids", range(len(env.agent_active)))
    for a in state["agents"]:
        i = int(a["id"])
        if a.get("type", "vehicle") != "vehicle" or not env.agent_active[i]:
            continue
        car = np.asarray(env.data_dict["agent"][-1][i], float)
        refs[i] = lane_reference(env, car)
        row = dict(
            index=i,
            runtime_id=int(ids[i]),
            state=a["state"],
            history=[x for x in a.get("history", []) if x.get("valid")][-11::5],
            speed_limit_mps=float(env.lane_speed_caps[i])
            if hasattr(env, "lane_speed_caps")
            else None,
            relative=measure(car, env.ego_state),
        )
        actors.append(row)
        options[str(i)] = []
        for op in OPS:
            cand, reason = offer(engine, planner, env, state, i, op, refs[i])
            if reason:
                checks.append(dict(id=i, op=op, reason=reason))
                continue
            options[str(i)].append(op)
            proofs[f"{i}/{op}"] = dict(
                terminal=cand["anchors"][-1], margin=cand["background_safety_margin_m"]
            )
    trace["context"] = dict(candidates=[], timed_checks=checks, options=options)
    if not actors:
        mem.next_query = tick + round(1 / env.dt)
        return idle("no_visible_actor")
    # 冷却重复空帧。当前环境没有参考候选时，仍可做一次等待、修订、终止判断。
    signature = canonical_hash(
        [
            (
                a["index"],
                round(a["relative"]["s"] / 3),
                round(a["relative"]["d"] / 2),
                round(a["relative"]["speed"] / 2),
                options[str(a["index"])],
            )
            for a in actors
        ]
    )
    if mem.last_signature == signature and not any(options.values()):
        mem.next_query = tick + round(1 / env.dt)
        return idle("waiting_for_evidence")
    mem.last_signature = signature
    mode_knowledge = engine.registry
    path = "rw-multicycle/SKILL.md"
    raw = (mode_knowledge.root / path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != mode_knowledge.manifest["files"][path]:
        raise ValueError("skill_hash_mismatch")
    trace["skill_manifest"] = dict(
        version=mode_knowledge.manifest["version"] + "+multicycle-v1",
        documents=[dict(path=path, sha256=digest)],
    )
    request_id = uuid.uuid4().hex
    payload = clean_json(
        dict(
            mode=mode,
            instruction=instruction,
            actors=actors,
            ego=state["ego_state"],
            route=state.get("route", [])[:24],
            task=mem.context(),
            offers=options,
            unavailable=checks,
            # 附带可计算动作语义，便于模型按已验收阶段重排剩余动作。
            progress_contract=dict(
                speed_change_mps=0.5,
                match_tolerance_mps=0.6,
                lateral_change_m=2.5,
                stop_below_mps=0.3,
                confirm_frames=3,
                window_seconds=3,
                max_windows_per_step=3,
                wait_timeout_seconds=6,
            ),
            evidence=proofs,
            actions=OPS,
            templates=RECIPES,
            custom_allowed=mode == "D",
        )
    )
    identity = dict(
        request_id=request_id,
        state_hash=canonical_hash(state),
        catalog_hash=canonical_hash(payload),
    )
    trace.update(**identity)
    payload.update(identity)
    trace["program_input"] = payload
    # 一次输出完整任务，修复与正常请求共享预算。过期响应不可执行。
    for attempt in range(engine.repairs + 1):
        if engine.calls >= engine.budget:
            return idle("skills_api_budget_exhausted")
        prompt = (
            raw.decode("utf8")
            + "\n"
            + json.dumps(payload, ensure_ascii=False, allow_nan=False)
        )
        request = dict(repair=attempt, prompt=prompt)
        trace.setdefault("requests", []).append(request)
        engine.calls += 1
        mem.next_query = tick + max(1, round(1.5 / env.dt))
        try:
            _, reply = planner._request_attack_plan(prompt, scene_image=scene_image)
            request["response"] = reply
            if not isinstance(reply, dict) or any(
                reply.get(k) != v for k, v in identity.items()
            ):
                raise ValueError("wrong_identity")
            if (
                request_id in engine.seen
                or canonical_hash(env.get_state_for_planning())
                != identity["state_hash"]
            ):
                return idle("duplicate_or_stale_response")
            spec = parse(reply, mode, task, options)
            if spec:
                i = reply["actor"]
                row, reason = offer(
                    engine, planner, env, state, i, spec["steps"][0], refs[i]
                )
                if reason:
                    raise ValueError(reason)
        except (ValueError, ModelOutputError) as error:
            trace.setdefault("repair_errors", []).append(str(error)[:160])
            if attempt == engine.repairs:
                return idle("invalid_program")
            payload["repair_feedback"] = str(error)[:160]
            continue
        engine.seen.add(request_id)
        trace.update(response_summary=reply, transition=reply["decision"])
        if not spec:
            if reply["decision"] == "ABORT":
                mem.close("aborted: " + reply["reason"][:120])
            if not any(options.values()):
                mem.next_query = tick + round(3 / env.dt)
            return idle("no_attack")
        row["candidate_id"] = "program_0"
        trace["context"]["candidates"] = [row]
        trace.update(
            plan_validation="accepted",
            selected_candidate=row["candidate_id"],
            stage="accepted",
        )
        return dict(
            attack=True,
            attack_target_id=i,
            strategy=row["strategy"],
            attack_family=row["attack_family"],
            anchors=row["anchors"],
            duration=row["duration"],
            reason=reply["reason"],
            program=spec,
            request_id=request_id,
            candidate_id=row["candidate_id"],
        )
