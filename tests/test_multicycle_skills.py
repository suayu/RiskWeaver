"""固定合成观测与模拟模型回复；不消耗真实推理预算。"""
from types import SimpleNamespace as NS
import json
import pytest
from policies.skills_planner import SkillsAttackPlanner
from policies.attack_plan_memory import PlanMemory
from policies.action_template import parse
from test_ego_profile import environment, planner
from test_generator_wiring_unit import fixture


def make_case(mode="D", budget=8):
    e = environment()
    e.data_dict["agent"][-1][0, 0] = 9
    e.rw_actor_ids = [820]
    p = planner()
    p.use_obstacles = False
    cfg = NS(ego_profile=NS(), llm=NS(skills=NS(program_mode=mode, max_repairs=1)))
    return e, p, SkillsAttackPlanner(cfg, budget)


def install(p, mode, modify=None):
    p.requests = []

    def request(prompt, scene_image=None):
        data = json.loads(prompt.splitlines()[-1])
        p.requests.append(data)
        task = data["task"]["active"]
        reply = {k: data[k] for k in ("request_id", "catalog_hash", "state_hash")}
        reply.update(
            actor=0,
            goal="变化后稳速",
            reason="observed speed difference",
            decision="NEW"
            if not task
            else "ADVANCE"
            if task["phase"] == "advance"
            else "CONTINUE",
            template="custom" if mode == "D" else "speed_change",
            steps=task["remaining"] if task else ["speed_up", "hold"],
        )
        if modify:
            modify(reply)
        return "", reply

    p._request_attack_plan = request


@pytest.mark.parametrize("mode", ["C", "D"])
def test_active_progress_reaches_second_call(mode):
    e, p, x = make_case(mode)
    install(p, mode)
    d = x.plan(p, e, e.get_state_for_planning(), [])
    assert d and d["attack"], p.last_trace.get("validation_reason")
    key = x.memory.commit(e, d)
    for k in range(1, 31):
        e.current_step = k
        e.data_dict["agent"][-1][0, 2] = 9
        x.memory.observe_env(e)
    x.memory.settle("expired")
    second = x.plan(p, e, e.get_state_for_planning(), [])
    assert second["program"]["steps"] == ["hold"]
    assert x.memory.commit(e, second) == key
    assert p.requests[-1]["task"]["active"]["actor"] == 820
    assert len(second["anchors"]) == 4
    x.reset_episode()
    assert x.memory.task is None and x.calls == 0


def test_unfinished_stays_with_actor():
    e, p, x = make_case()
    install(p, "D")
    first = x.plan(p, e, e.get_state_for_planning(), [])
    x.memory.commit(e, first)
    e.current_step += 30
    x.memory.observe_env(e)
    x.memory.settle("expired")
    d = x.plan(p, e, e.get_state_for_planning(), [])
    assert d["program"]["steps"] == first["program"]["steps"]
    e.rw_actor_ids = [899]
    e.current_step += 1
    assert x.memory.observe_env(e) == "actor_lost"
    assert not x.memory.task
    e.current_scene_id = "other"
    x.memory.observe_env(e)
    assert not x.memory.history


@pytest.mark.parametrize(
    "fields",
    [
        {"request_id": "wrong"},
        {"actor": True},
        {"steps": ["drive_code"]},
        {"controls": 1},
        {"decision": "CONTINUE"},
    ],
)
def test_invalid(fields):
    e, p, x = make_case()
    install(p, "D", lambda d: d.update(fields))
    d = x.plan(p, e, e.get_state_for_planning(), [])
    assert not d["attack"] and x.calls == 2 and not x.memory.task


def test_empty_offers_get_one_reasoned_wait():
    e, p, x = make_case()
    x.builder.screen = lambda *a: (None, "unavailable")
    install(
        p,
        "D",
        lambda d: d.update(decision="WAIT", actor=-1, steps=[], goal="", template=""),
    )
    assert not x.plan(p, e, e.get_state_for_planning(), [])["attack"]
    e.current_step = 32
    assert not x.plan(p, e, e.get_state_for_planning(), [])["attack"]
    assert x.calls == 1


def test_no_repair_beyond_budget():
    e, p, x = make_case("C", 1)
    install(p, "D")
    assert not x.plan(p, e, e.get_state_for_planning(), [])["attack"]
    assert x.calls == 1


def test_bev_wiring():
    e, p, x = make_case()
    install(p, "D")
    g = fixture()
    g.llm_planner = p
    g.skills_planner = x
    g.profile_enabled = False
    g.profile_pipeline = None
    g.difficulty_mode = "off"
    g.plan_and_inject(e)
    assert e.attack_intent["plan_id"] == x.memory.task["plan_id"]


def test_b_context():
    from test_skills_planner import install as ranking

    e, p, x = make_case("B")
    ranking(p)
    d = x.plan(p, e, e.get_state_for_planning(), [])
    assert d["attack"]
    x.memory.commit(e, d)
    e.current_step += 30
    x.memory.observe_env(e)
    x.memory.settle("expired")
    x.plan(p, e, e.get_state_for_planning(), [])
    assert "820" in p.prompts[-1] and "active_task_memory" in p.prompts[-1]
