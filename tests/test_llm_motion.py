"""D3 自由规划、统一物理校验、回退与真实生成器调度的最小回归。"""
from types import SimpleNamespace as NS
import json
import numpy as np
import pytest
from policies.attack_recovery import cancel_attempt
from policies.llm_motion import anchors_for
from test_multicycle_skills import make_case
from test_generator_wiring_unit import fixture


def response(**kw):
    reply = dict(
        decision="NEW",
        strategies=[
            {},
            dict(actor_id=820, strategy="自由设计", action_sequence=["试探空隙", "逐渐放缓"]),
        ],
        selected=1,
        reference_id="ego",
        actor_goal="任意新动机",
        traffic_evidence="对向静止",
        ego_test_objective="观察响应",
        expected_relation="拉开间距",
        delta_v=[[0, 0]] * 3,
    )
    return dict(reply, **kw)


def first_plan(extra=None):
    e, p, x = make_case("D3")
    # 远距、无道路、静止且不平行，不应阻止同一请求里的自由方案。
    e.scenario_dict = {}
    e.data_dict["agent"][-1][0, :5] = [-30, 14, 0, 0, 1.7]
    p._request_attack_plan = lambda prompt, **k: ("", response(**(extra or {})))
    d = x.plan(p, e, e.get_state_for_planning(), [])
    return e, p, x, d


def test_free_form_no_catalog_or_road():
    e, p, x, d = first_plan()
    assert d and d["attack"] and d["attack_target_id"] == 0
    assert d["anchors"] == [[-30, 14]] * 4
    assert d["program"]["actor_id"] == 820 and d["duration"] == 30
    req = json.loads(p.last_trace["requests"][0]["prompt"].splitlines()[-1])
    assert "strategies" not in req and x.calls == 1
    x.memory.commit(e, d)
    e.current_step = 30
    x.memory.observe_env(e)
    x.memory.settle("expired")
    assert x.memory.task["phase"] == "review" and x.memory.task["observed"]


@pytest.mark.parametrize(
    "args",
    [
        dict(reference_id=820),
        dict(selected=True),
        dict(actor_goal=None),
        dict(delta_v=[[False, 0]] * 3),
        dict(delta_v=[[0, 0]]),
    ],
)
def test_invalid_selected_only(args):
    _, p, x, d = first_plan(args)
    assert (
        not d["attack"]
        and p.last_trace["plan_validation"] == "invalid_program"
        and x.calls == 2
    )


@pytest.mark.parametrize(
    "delta,limit,reason",
    [
        ([5, 0], 25, "acceleration"),
        ([2, 0], 9, "speed_ceiling"),
        ([0, 4], 25, "turns"),
        ([float("nan"), 0], 25, "nonfinite"),
    ],
)
def test_motion_limits(delta, limit, reason):
    with pytest.raises(ValueError, match=reason):
        anchors_for(
            dict(state=[0, 0, 8, 0, 0], speed_ceiling_mps=limit),
            [delta, [0, 0], [0, 0]],
        )


def test_fixed_vehicle_frame_and_integration():
    xy, _ = anchors_for(
        dict(state=[1, 2, 0, 4, np.pi / 2], speed_ceiling_mps=10),
        [[1, 1], [0, 0], [0, -1]],
    )
    assert np.allclose(xy, [[1, 2], [0.5, 6.5], [-0.5, 11.5], [-1, 16.5]])


@pytest.mark.parametrize("delay,status", [(0, "not_executed"), (1, "interrupted")])
def test_rejection_cannot_expire(delay, status):
    e, p, x, d = first_plan()
    x.memory.commit(e, d)
    e.current_step += delay
    x.memory.observe_env(e)
    e.attack_intent = dict(target_id=0, request_id=d["request_id"])
    e.clear_attack_intent = lambda: setattr(e, "attack_intent", None)
    assert x.memory.reject("stale", 0, "bad") is None
    event = cancel_attempt(e, NS(skills_planner=x), [], "denied")
    x.memory.settle("expired")
    assert event["execution_status"] == status == x.memory.task["last_window_end"]
    assert x.memory.task["attempts"] == delay and not x.memory.window
    assert not x.memory.task["completed"]


def test_empty_observation_does_not_consume_first_query():
    e, p, x = make_case("D3")
    g = fixture()
    g.skills_planner = x
    g.min_planning_step = 0
    g.planning_trigger_mode = "fixed"
    g.attack_duration = 30
    g._ignore_call_times = 0
    g._max_call_times = 5
    g.plan_and_inject = lambda env: x.plan(p, env, env.get_state_for_planning(), [])
    p._request_attack_plan = lambda *a, **k: ("", response())
    e.agent_active[0] = False
    g.step(e, 0)
    assert x.calls == g._llm_call_times == 0
    e.current_step = 10
    e.agent_active[0] = True
    g.step(e, 10)
    assert x.calls == g._llm_call_times == 1


def test_changes_during_inference_cannot_inject():
    e, p, x = make_case("D3")

    def stale(*args, **kw):
        e.current_step += 1
        return "", response()

    p._request_attack_plan = stale
    result = x.plan(p, e, e.get_state_for_planning(), [])
    assert not result["attack"] and x.calls == 1
    assert p.last_trace["plan_validation"] == "duplicate_or_stale_response"


def test_never_executed_cannot_be_completed_by_model():
    e, p, x, d = first_plan()
    x.memory.commit(e, d)
    x.memory.reject(d["request_id"], 0, "no trajectory")
    p._request_attack_plan = lambda *a, **k: ("", dict(decision="COMPLETE"))
    e.current_step = 10
    x.plan(p, e, e.get_state_for_planning(), [])
    assert x.memory.task["last_window_end"] == "not_executed"
    assert not x.memory.history


def test_free_action_is_reviewed_across_windows():
    e, p, x, d = first_plan()
    key = x.memory.commit(e, d)
    e.current_step = 30
    x.memory.observe_env(e)
    x.memory.settle("expired")
    p._request_attack_plan = lambda *a, **k: ("", response(decision="CONTINUE"))
    new = x.plan(p, e, e.get_state_for_planning(), [])
    prev = p.last_trace["program_input"]["task"]["active"]
    assert prev["observed"] and prev["feedback"]["frame"] == 30
    assert prev["program"]["expected_relation"] == "拉开间距"
    assert x.memory.commit(e, new) == key
    assert not x.memory.task["observed"] and "feedback" not in x.memory.task
