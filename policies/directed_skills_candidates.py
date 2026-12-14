"""在仿真规划中用原始文本补充定向候选。"""
import json
import uuid

import numpy as np

from policies.intent_validation import canonical_hash, validate_world_intent
from policies.llm_adversarial_planner import ModelOutputError


def add_directed_candidates(engine, planner, env, state, context, instruction, image, trace):
    # 至少保留一次终选机会。生成失败时仍可使用原通用组。
    general = context["candidates"]
    for row in general:
        row["candidate_origin"] = "general"
    groups = context["candidate_groups"] = {"general": [c["candidate_id"] for c in general], "directed": []}
    audit = trace["directed_generation"] = {"offered": 0, "accepted": 0, "checks": []}
    if engine.calls + 1 >= engine.budget:
        audit["status"] = "reserved_final_selection_budget"
        return
    request_id = uuid.uuid4().hex
    snapshot_hash = canonical_hash(state)
    payload = dict(request_id=request_id, state_hash=snapshot_hash, instruction=instruction,
                   ego_state=state["ego_state"],
                   agents=[{"id": a["id"], "state": a["state"]} for a in state["agents"] if a.get("type") == "vehicle"],
                   route=state.get("route", []))
    prompt = (
        "Propose up to four distinct trajectory candidates for this closed-loop driving simulator, "
        "guided by the original instruction as a scenario preference. Return JSON only with "
        "request_id, state_hash, proposals. Copy both identity fields. Each proposal must include "
        "target_id, strategy, anchors. Use only listed existing agent IDs. Use global xy coordinates "
        "at 0, 1, 2, and 3 seconds, starting exactly at the listed vehicle position. "
        "Use cut_in, hard_brake, slow_down, lane_change, or speed_up. "
        "Honor feasible dynamics and background traffic separation. Return an empty list if infeasible.\n"
        + json.dumps(payload, ensure_ascii=False, allow_nan=False)
    )
    engine.calls += 1
    try:
        _, response = planner._request_attack_plan(prompt, scene_image=image)
    except ModelOutputError:
        audit["status"] = "invalid_json"
        return
    if (not isinstance(response, dict) or response.get("request_id") != request_id
            or response.get("state_hash") != snapshot_hash or not isinstance(response.get("proposals"), list)):
        audit["status"] = "invalid_generation_response"
        return

    audit["status"] = "validated"
    proposals = response["proposals"][:4]
    audit["offered"] = len(proposals)
    allowed = {"cut_in":"merge_conflict", "hard_brake":"forward_pressure",
               "slow_down":"forward_pressure", "lane_change":"merge_conflict", "speed_up":"forward_pressure"}
    visible = {a["id"] for a in payload["agents"]}
    lanes = [np.asarray(l)[:,:2] for l in env.scenario_dict.get("lanes",[]) if len(l)>1]
    duration = int(round(3./float(env.dt)))
    for index, proposal in enumerate(proposals):
        cid = f"nl{index}"
        verdict = {"candidate_id": cid, "accepted": False, "reason": "invalid_schema"}
        audit["checks"].append(verdict)
        if not isinstance(proposal, dict):
            continue
        target, strategy = proposal.get("target_id"), proposal.get("strategy")
        if type(target) is not int or target not in visible or not env.agent_active[target]:
            continue
        if not isinstance(strategy,str) or strategy not in allowed:
            continue
        try:
            anchors = np.asarray(proposal.get("anchors"), dtype=float)
        except (TypeError, ValueError):
            continue
        estimate, reason = engine.builder.screen(env,target,anchors,lanes)
        if reason:
            verdict["reason"] = reason
            continue
        row = dict(candidate_id=cid,target_id=target,strategy=strategy,attack_family=allowed[strategy],
                   anchors=anchors.tolist(),duration=duration,candidate_origin="directed",
                   recipe="nl_raw_text_proposal",**estimate)
        result = validate_world_intent(planner,state,row)
        verdict.update(result)
        if not result["accepted"]:
            continue
        # 按量化的几何意图跨组去重，保留已确认的通用候选。
        if any(c["target_id"]==target and np.allclose(c["anchors"],anchors,rtol=0,atol=.01)
               for c in context["candidates"]):
            verdict.update(accepted=False,reason="duplicate_geometry")
            continue
        row["semantic_evidence"] = result["metrics"]
        context["candidates"].append(row)
        groups["directed"].append(cid)
        audit["accepted"] += 1
