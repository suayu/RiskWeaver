"""通用动作协议。参考库不绑定场景、车辆或路线。"""
RECIPES = {
    "pace": ["match", "hold"],
    "speed_change": ["speed_up", "hold"],
    "yield": ["slow_down", "match"],
    "pause": ["slow_down", "stop"],
    "parallel": ["hold", "match"],
    "shift_left": ["left", "hold"],
    "shift_right": ["right", "hold"],
    "merge": ["cut_in", "match"],
    "pass_then_merge": ["pass", "cut_in", "match"],
    "resume": ["speed_up", "match"],
    "stabilize": ["hold"],
}
OPS = sorted({op for steps in RECIPES.values() for op in steps})


def parse(response, mode, task, offers):
    # 强类型协议。LLM 只表达意图和顺序，不能注入未登记运算或执行代码。
    if not isinstance(response, dict):
        raise ValueError("object_required")
    keys = {
        "request_id",
        "state_hash",
        "catalog_hash",
        "decision",
        "actor",
        "goal",
        "template",
        "steps",
        "reason",
    }
    if set(response) != keys:
        raise ValueError("fields_mismatch")
    for k in ("goal", "reason", "template", "decision"):
        if not isinstance(response[k], str) or len(response[k]) > 400:
            raise ValueError("bad_text")
    op = response["decision"]
    actor = response["actor"]
    if type(actor) != int or not response["reason"].strip():
        raise ValueError("actor_or_reason")
    if op in ("WAIT", "ABORT", "COMPLETE"):
        if response["steps"] != [] or actor != -1:
            raise ValueError("idle_fields")
        if op == "COMPLETE" and task:
            raise ValueError("completion_needs_observed_evidence")
        return None
    if (
        op not in ("NEW", "CONTINUE", "ADVANCE", "REVISE")
        or not response["goal"].strip()
    ):
        raise ValueError("unknown_transition_or_empty_goal")
    if not task and op != "NEW":
        raise ValueError("need_new")
    if task:
        if op == "NEW":
            raise ValueError("abort_before_replacing_active_task")
        if actor != task["index"]:
            raise ValueError("actor_switch_requires_abort")
        if op != "REVISE" and (op == "ADVANCE") != (task["phase"] == "advance"):
            raise ValueError("wrong_phase")
    steps = response["steps"]
    if (
        not isinstance(steps, list)
        or not 1 <= len(steps) <= 5
        or not all(x in OPS for x in steps)
    ):
        raise ValueError("invalid_steps")
    name = response["template"]
    if op in ("ADVANCE", "CONTINUE"):
        if steps != task["remaining"]:
            raise ValueError("remaining_steps_changed")
        name = task["source"]
    elif name == "custom":
        if mode != "D":
            raise ValueError("custom_disabled")
    elif RECIPES.get(name) != steps:
        raise ValueError("template_mismatch")
    if steps[0] not in offers.get(str(actor), []):
        raise ValueError("unavailable_first_step")
    return dict(
        goal=task["goal"] if task else response["goal"], source=name, steps=steps
    )
