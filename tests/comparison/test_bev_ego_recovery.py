"""回归初始偏置、停车后占用与带符号轨迹跟踪。"""
from types import SimpleNamespace

import numpy as np

from policies.ego_planners import (
    DrivingEnvelope,
    Occupancy,
    Route,
    brake_tail,
    guarded_motion,
    track_diffusion,
)


def make_frame(y=0., objects=(), actors=()):
    # 短直路夹具无地图服务、模型权重或付费依赖。
    route = Route(np.column_stack((np.arange(30.), np.zeros(30))))
    actors = np.asarray(actors, dtype=float).reshape(-1, 8)
    frame = SimpleNamespace(
        dt=.1,
        ego_state_global=np.array([0., y, 0., 0., 0., 4.6, 2., 1.]),
        states_global=actors,
        active_mask=np.ones(len(actors), dtype=bool),
        static_obstacles_global=np.asarray(objects, dtype=float).reshape(-1, 5),
    )
    return frame, route


def make_envelope(frame, route, **kwargs):
    return DrivingEnvelope(frame, route, Occupancy(frame), **kwargs)


def test_center_inside_corridor_can_recover_from_footprint_offset():
    frame, route = make_frame(y=1.49)
    envelope = make_envelope(frame, route)
    assert envelope.start_margin < 0
    assert envelope.recovery
    action, mode = guarded_motion(envelope, 5.)
    assert mode == 'guarded_progress'
    assert action[0] > 0 and action[1] < 1.49
    assert not envelope.feasible(np.array([[.1, 1.65, 0., .5]]))


def test_blocked_ego_restarts_after_obstacle_clears():
    frame, route = make_frame(objects=[[2.89, 0., 0., 1., 3.]])
    action, _ = guarded_motion(make_envelope(frame, route), 5.)
    assert action[3] == 0
    frame.static_obstacles_global = np.empty((0, 5))
    action, mode = guarded_motion(make_envelope(frame, route), 5.)
    assert mode == 'guarded_progress'
    assert action[3] > 0


def test_stop_preview_rejects_future_crossing_of_parked_footprint():
    frame, route = make_frame(actors=[[0., 12., 0., -5., -np.pi/2, 4.6, 2., 1.]])
    parked = np.zeros((1, 4))
    short = make_envelope(frame, route)
    with_dwell = make_envelope(frame, route, stop_preview=3.)
    assert short.feasible(brake_tail(short, parked))
    assert not with_dwell.feasible(brake_tail(with_dwell, parked))


def test_step_swept_samples_check_between_separated_endpoints():
    frame, route = make_frame(objects=[[5., 0., 0., .5, 2.]])
    envelope = make_envelope(frame, route)
    after = np.array([[10., 0., 0., 1.]])
    assert envelope.occupancy.clearance(after, np.array([.1]))[0] > 0
    assert not envelope.feasible(after)


def test_backward_diffusion_trajectory_does_not_accelerate_forward():
    frame, route = make_frame()
    envelope = make_envelope(frame, route, stop_preview=3.)
    prediction = np.column_stack((-np.arange(1., 15.)*.1, np.zeros((14, 2))))
    action = track_diffusion(envelope, prediction)
    assert action[3] == 0


def test_crossing_preview_excludes_parallel_traffic_and_static_objects():
    frame, route = make_frame(
        actors=[[-10., 0., 5., 0., 0., 4.6, 2., 1.]],
        objects=[[5., 0., 0., 1., 2.]],
    )
    assert not make_envelope(frame, route).occupancy.has_crossing_traffic(0.)
    frame.states_global[0, 2:4] = [0., -5.]
    assert make_envelope(frame, route).occupancy.has_crossing_traffic(0.)
