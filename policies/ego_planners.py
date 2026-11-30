"""结构化 BEV 自车策略与连续状态动作接口。"""
import os
import time

import numpy as np
from scipy.optimize import minimize

from policies.ego_diffusion import EgoDiffusion, direction, polyline

EGO_POLICIES = ('idm', 'frenet', 'mpc', 'diffusion_planner')
HALF_WIDTH = 1.75
WHEELBASE = 2.8
BRAKE = 6.0


def angle(delta):
    return np.arctan2(np.sin(delta), np.cos(delta))


class Route:
    def __init__(self, route):
        self.points = polyline(route)
        self.delta = np.diff(self.points, axis=0)
        self.length = np.linalg.norm(self.delta, axis=1)
        if not len(self.length):
            raise ValueError('ego planner requires a nondegenerate route')
        self.tangent = self.delta / self.length[:, None]
        self.normal = self.tangent[:, [1, 0]] * [-1, 1]
        self.arc = np.r_[0., np.cumsum(self.length)]

    def project(self, xy):
        relative = np.asarray(xy)[..., None, :] - self.points[:-1]
        along = np.clip(np.sum(relative * self.tangent, axis=-1), 0., self.length)
        error = relative - along[..., None] * self.tangent
        index = np.argmin(np.sum(error * error, axis=-1), axis=-1)
        ix = np.expand_dims(index, -1)
        s = np.take_along_axis(along, ix, axis=-1)[..., 0] + self.arc[index]
        d = np.take_along_axis(np.sum(relative * self.normal, axis=-1), ix, axis=-1)[..., 0]
        return s, d, index

    def at(self, s, d=0.):
        idx = np.clip(np.searchsorted(self.arc, s, side='right') - 1, 0, len(self.length)-1)
        return self.points[idx] + (s-self.arc[idx])[..., None]*self.tangent[idx] + np.asarray(d)[..., None]*self.normal[idx]


class Occupancy:
    def __init__(self, frame):
        states = frame.states_global[frame.active_mask]
        static = frame.static_obstacles_global
        self.xy = np.concatenate((states[:, :2], static[:, :2]))
        self.velocity = np.concatenate((states[:, 2:4], np.zeros((len(static), 2))))
        self.yaw = np.r_[states[:, 4], static[:, 2]]
        self.size = np.concatenate((states[:, 5:7], static[:, 3:5])) / 2
        self.ego_size = frame.ego_state_global[5:7] / 2
        # 距离筛选保留高速迎面和横穿车辆的预测占用。
        keep = np.linalg.norm(self.xy-frame.ego_state_global[:2], axis=1) <= 60 + 3*np.linalg.norm(self.velocity, axis=1)
        self.xy, self.velocity, self.yaw, self.size = (x[keep] for x in (self.xy,self.velocity,self.yaw,self.size))

    def has_crossing_traffic(self,yaw):
        # 区分横穿与同向跟驰，避免为了长期停车清空条件而停在后车路径上。
        speed = np.linalg.norm(self.velocity,axis=1)
        across = np.abs(self.velocity @ direction(yaw+np.pi/2))
        return bool(np.any((speed>.3) & (across>.6*speed)))

    def clearance(self, path, times):
        if not len(self.xy):
            return np.full(len(path), 100.)
        diff = self.xy[None] + times[:, None, None]*self.velocity - path[:, None, :2]
        ego = direction(path[:, 2])
        obj = direction(self.yaw)
        a = np.stack((ego, ego[:, [1,0]]*[-1,1]), axis=1)
        b = np.stack((obj, obj[:, [1,0]]*[-1,1]), axis=1)
        cross = np.abs(np.einsum('tki,oji->tokj', a, b))
        gap_a = np.abs(np.einsum('toi,tki->tok', diff, a)) - self.ego_size - np.einsum('tokj,oj->tok', cross,self.size)
        gap_b = np.abs(np.einsum('toi,oji->toj', diff, b)) - self.size - np.einsum('tokj,k->toj', cross,self.ego_size)
        return np.min(np.maximum(gap_a.max(axis=-1), gap_b.max(axis=-1)), axis=1) - .1 - .08*times


def road_margin(route, path, ego_width):
    _, lateral, index = route.project(path[:, :2])
    heading = np.arctan2(route.tangent[index, 1], route.tangent[index, 0])
    # 缺少道路边界时使用标称中心线走廊。
    return HALF_WIDTH - ego_width/2 - np.abs(lateral) - .8*np.abs(np.sin(path[:,2]-heading))


class DrivingEnvelope:
    """从名义走廊边缘受限回归，并检查离散步之间的车身占用。"""

    def __init__(self, frame, route, occupancy, initial_lateral=None, stop_preview=0.):
        self.ego = frame.ego_state_global
        self.route = route
        self.occupancy = occupancy
        self.dt = frame.dt
        self.stop_preview = stop_preview
        self.start = self.ego[[0, 1, 4]]
        self.s, self.d, self.index = route.project(self.start[:2])
        self.start_margin = road_margin(route, self.start[None], self.ego[6])[0]
        initial = self.d if initial_lateral is None else initial_lateral
        self.recovery_limit = min(HALF_WIDTH, abs(initial)+.06)
        # 只有中心仍在标称走廊内、且航向支持顺向通行时才启用初始偏置恢复。
        tangent = route.tangent[self.index]
        self.recovery = (self.start_margin < 0 and abs(self.d) <= HALF_WIDTH
                         and direction(self.start[2]) @ tangent > .8)

    def margins(self, path):
        margin = road_margin(self.route, path, self.ego[6])
        if not self.recovery:
            return margin
        _, lateral, _ = self.route.project(path[:, :2])
        # 转向响应允许有限的起步瞬态；上限锚定于初始位姿，且中心不可越出标称走廊。
        same_side = np.sign(self.d) * lateral
        return np.maximum(margin, np.minimum(self.recovery_limit-same_side, same_side))

    def swept(self, path):
        start = np.vstack((self.start, path[:-1, :3]))
        end = path[:, :3]
        fractions = np.array([.25, .5, .75, 1.])
        mids = start[:, None] + (end-start)[:, None] * fractions[None, :, None]
        mids[:, :, 2] = start[:, 2, None] + angle(end[:, 2]-start[:, 2])[:, None]*fractions
        times = (np.arange(len(path))[:, None] + fractions)*self.dt
        return mids.reshape(-1, 3), times.ravel()

    def feasible(self, path, *, require_recovery=True):
        swept, times = self.swept(path)
        if np.min(self.margins(swept)) < -1e-5 or np.min(self.occupancy.clearance(swept,times)) < 0:
            return False
        if self.recovery and require_recovery and np.linalg.norm(path[-1,:2]-self.start[:2])>.05:
            _,d,_ = self.route.project(path[-1,:2])
            return abs(d) < abs(self.d)-1e-3
        return True


def advance(state, acceleration, steering, dt):
    # 同一个车辆模型用于控制执行和制动尾段预测。
    x,y,yaw,speed = state
    next_speed = max(0., speed + acceleration*dt)
    average = (next_speed + speed)*.5
    next_yaw = yaw + average*np.tan(steering)*dt/WHEELBASE
    xy = np.array([x,y]) + average*dt*direction((yaw + next_yaw)*.5)
    return np.r_[xy,next_yaw,next_speed]


def start_state(envelope):
    return np.r_[envelope.start,np.linalg.norm(envelope.ego[2:4])]


def rollout(envelope, accelerations, steerings):
    state = start_state(envelope)
    path = []
    for a, steer in zip(accelerations,steerings):
        state = advance(state,a,steer,envelope.dt)
        path.append(state)
    return np.asarray(path)


def brake_tail(envelope,path):
    # 短时前进必须有经过相同道路与碰撞约束复核的停车尾段。
    state = path[-1]
    tail = []
    while state[3] > 1e-6:
        state = advance(state,-BRAKE,0.,envelope.dt)
        tail.append(state)
    # 学习式短前视还要验证停留到预测窗末端时不会挡在横穿车路径上。
    remaining = max(0, round(envelope.stop_preview/envelope.dt)-len(path)-len(tail))
    tail.extend([state]*remaining)
    return np.vstack((path,tail)) if tail else path


def center_steering(envelope,state):
    s,_,_ = envelope.route.project(state[:2])
    lookahead = max(3., 1.5*state[3])
    point = envelope.route.at(s+lookahead)
    error = angle(np.arctan2(*(point-state[:2])[::-1])-state[2])
    return np.clip(np.arctan2(2*WHEELBASE*np.sin(error),lookahead),-.42,.42)


def guarded_motion(envelope,target):
    # 低速恢复候选从同一当前位姿积分，并保留可制动余量。
    start = start_state(envelope)
    n = max(1, round(.8/envelope.dt))
    if target > .05:
        for desired in (min(1.2,target),min(.5,target)):
            state = start
            path=[]
            for _ in range(n):
                a = np.clip((desired-state[3])/envelope.dt,-BRAKE,1.5)
                state = advance(state,a,center_steering(envelope,state),envelope.dt)
                path.append(state)
            path = np.asarray(path)
            if envelope.feasible(brake_tail(envelope,path)) and path[-1,3]>.05:
                return path[0],'guarded_progress'
    action = advance(start,-BRAKE,0.,envelope.dt)
    mode = 'safe_wait' if envelope.feasible(brake_tail(envelope,action[None]),require_recovery=False) else 'emergency_brake'
    return action,mode


def choose_frenet(frame, route, occupancy, target, envelope=None):
    envelope = envelope or DrivingEnvelope(frame,route,occupancy)
    ego = frame.ego_state_global
    v = np.linalg.norm(ego[2:4])
    s,d,index = route.project(ego[:2])
    h = angle(ego[4]-np.arctan2(*route.tangent[index][::-1]))
    dt = frame.dt
    best = None
    allowed = max(0., HALF_WIDTH - ego[6]/2 - .1)
    longitudinal = max(0.,v*np.cos(h))
    for horizon in (1., 2., 3., 4.):
        t = np.arange(1, round(horizon/dt)+1)*dt
        n = t/horizon
        # 横向五次边值轨迹保持初始横向速度，末端速度和加速度归零。
        blend = 10*n**3-15*n**4+6*n**5
        initial = (n-6*n**3+8*n**4-3*n**5)*horizon*v*np.sin(h)
        # 纵向首步保留明确的加速或制动，避免滚动重规划反复从零加速度起步。
        desired = np.clip((target-longitudinal)/horizon,-BRAKE,2.0)
        # 以前方占用留下的停车距离生成额外制动档，包含可保持当前横偏的让行候选。
        delta = occupancy.xy-ego[:2]
        along = delta @ route.tangent[index]
        across = delta @ route.normal[index]
        near = (along>0) & (np.abs(across)<ego[6]/2 + occupancy.size[:,1]+.3)
        stopping_space = along[near]-ego[5]/2-occupancy.size[near,0]-.5
        stop_accel = -longitudinal**2/(2*max(.1,min(stopping_space,default=np.inf)))
        accelerations = {-BRAKE,-3.,-1.5,0.,float(desired),1.,2.,float(np.clip(stop_accel,-BRAKE,0))}
        for accel in sorted(accelerations):
            speed = np.clip(longitudinal+accel*t,0.,max(target,longitudinal))
            forward = s+dt*np.cumsum((np.r_[longitudinal,speed[:-1]]+speed)/2)
            for final_d in sorted({-allowed,0.,allowed,float(d)}):
                xy = route.at(forward,d+(final_d-d)*blend+initial)
                delta = np.diff(np.vstack((ego[:2],xy)),axis=0)
                moving = np.linalg.norm(delta,axis=1)>1e-5
                yaw = np.where(moving,np.arctan2(delta[:,1],delta[:,0]),ego[4])
                lateral_speed = np.gradient(d+(final_d-d)*blend+initial,dt)
                actual = np.hypot(speed,lateral_speed)
                acceleration = np.diff(np.r_[v,actual])/dt
                dyaw = angle(np.diff(np.r_[ego[4],yaw]))
                path = np.column_stack((xy,yaw,actual))
                if (np.any(acceleration < -BRAKE) or np.any(acceleration>2.5)
                        or np.any(np.abs(dyaw)>np.maximum(.03,.20*actual*dt))
                        or np.any(envelope.margins(path)<-1e-5)):
                    continue
                gap = occupancy.clearance(path,t)
                if np.any(gap<0) or not envelope.feasible(brake_tail(envelope,path)):
                    continue
                cost = (-.25*(forward[-1]-s) - np.mean(speed) + .35*np.mean(acceleration**2)
                        + .4*abs(final_d) + .25*np.mean(np.maximum(0,1-gap)**2))
                if best is None or cost < best[0]:
                    best = cost,path[0]
    return None if best is None else best[1]


def choose_mpc(frame, route, occupancy, target, warm, envelope=None):
    envelope = envelope or DrivingEnvelope(frame,route,occupancy)
    dt = frame.dt
    blocks = 6
    steps = round(3./dt)
    times = np.arange(1,steps+1)*dt
    block_index = np.arange(steps)*blocks//steps
    speed = start_state(envelope)[3]
    steer = center_steering(envelope,start_state(envelope))

    def path_for(control):
        acceleration,steering = control.reshape(2,blocks)[:,block_index]
        # 等价于逐步截断负速度，并用区间平均速度积分。
        raw = speed + np.cumsum(dt*acceleration)
        velocity = raw - np.minimum.accumulate(np.r_[0.,np.minimum(raw,0.)])[1:]
        average = (np.r_[speed,velocity[:-1]]+velocity)*.5
        yaw = envelope.start[2]+np.cumsum(average*np.tan(steering)*dt/WHEELBASE)
        mid = (np.r_[envelope.start[2],yaw[:-1]]+yaw)*.5
        xy = envelope.start[:2]+np.cumsum(direction(mid)*average[:,None]*dt,axis=0)
        return np.column_stack((xy,yaw,velocity))

    def cost(control):
        path = path_for(control)
        s,d,_ = route.project(path[:, :2])
        u = control.reshape(2,blocks)
        return (np.mean((path[:,3]-target)**2) + 2*np.mean(d*d)
                + .2*np.mean(u*u) + .5*np.mean(np.diff(u,axis=1)**2)
                - .8*(s[-1]-envelope.s))

    def constraints(control):
        path = path_for(control)
        return np.r_[envelope.margins(path),occupancy.clearance(path,times)]

    braking = np.r_[np.full(blocks,-BRAKE),np.zeros(blocks)]
    creeping = np.r_[np.clip((min(1.,target)-speed)/.5,-BRAKE,1.5),
                    np.zeros(blocks-1),np.full(blocks,steer)]
    pursuit = np.r_[np.full(blocks,np.clip((target-speed)/3.,-BRAKE,2.5)),
                    np.full(blocks,steer)]
    seeds = [braking,creeping,pursuit]
    if warm is not None:
        seeds.append(warm)
    best = None
    for seed in sorted(seeds,key=cost):
        path = path_for(seed)
        if envelope.feasible(brake_tail(envelope,path)):
            best = seed
            break
    # 低预算求解，保留已验证种子作为备选，避免求解失败覆盖可执行动作。
    initial = best if best is not None and path_for(best)[0,3]>.05 else min(seeds[1:],key=cost)
    result = minimize(cost,initial,method='SLSQP',bounds=[(-BRAKE,2.5)]*blocks+[(-.42,.42)]*blocks,
                      constraints={'type':'ineq','fun':constraints},options={'maxiter':12,'ftol':.02})
    if np.isfinite(result.x).all():
        path = path_for(result.x)
        if envelope.feasible(brake_tail(envelope,path)) and (best is None or cost(result.x)<cost(best)):
            best = result.x
    if best is None:
        return None,None
    # 按控制序列时间平移一帧，再平均到当前控制块。
    u = best.reshape(2,blocks)[:,block_index]
    shifted = np.c_[u[:,1:],u[:,-1]]
    warm = np.stack([shifted[:,block_index==i].mean(axis=1) for i in range(blocks)],axis=1)
    return path_for(best)[0],warm.ravel()


def track_diffusion(envelope,prediction):
    # 前几步的带符号速度和前视方向用于跟踪，禁止把横移或倒退解释为加速。
    state = start_state(envelope)
    dt = envelope.dt
    path = []
    for index in range(min(8,len(prediction)-3)):
        points = prediction[index:index+4]
        tangent = direction(points[0,2])
        speed = max(0.,(points[-1,:2]-points[0,:2]) @ tangent/(3*dt))
        a = np.clip((speed-state[3])/dt,-BRAKE,2.5)
        goal = points[-1,:2]-state[:2]
        forward = goal @ direction(state[2])
        bearing = angle(np.arctan2(*goal[::-1])-state[2]) if forward>.05 else 0.
        steer = np.clip(np.arctan2(2*WHEELBASE*np.sin(bearing),max(2.,np.linalg.norm(goal))),-.42,.42)
        state = advance(state,a,steer,dt)
        path.append(state)
    path = np.asarray(path)
    return path[0] if len(path) and envelope.feasible(brake_tail(envelope,path)) else None


class BEVEgoPolicy:
    def __init__(self, name, cfg, env):
        self.name,self.cfg,self.env = name,cfg,env
        self.diffusion = EgoDiffusion(os.environ.get('RW_EGO_DIFFUSION_DEVICE','cuda')) if name=='diffusion_planner' else None

    def reset(self, obs):
        self.route = Route(self.env.scenario_dict['route'])
        self.previous = self.warm = None
        self.initial_lateral = None
        self.telemetry = []

    def act(self, obs):
        started = time.perf_counter()
        frame = self.env.get_scenario_frame(21 if self.diffusion else 1)
        ego = frame.ego_state_global
        speed = np.linalg.norm(ego[2:4])
        s,lateral,_ = self.route.project(ego[:2])
        if self.initial_lateral is None:
            self.initial_lateral = float(lateral)
        target = min(10.,np.sqrt(4*max(0,self.route.arc[-1]-s)))
        occupancy = Occupancy(frame)
        stop_preview = 3.0 if self.diffusion is not None and occupancy.has_crossing_traffic(ego[4]) else 0.
        envelope = DrivingEnvelope(frame,self.route,occupancy,self.initial_lateral,stop_preview)
        mode = 'planned'
        model_trace = {}
        if self.name == 'frenet':
            action = choose_frenet(frame,self.route,occupancy,target,envelope)
        elif self.name == 'mpc':
            action,self.warm = choose_mpc(frame,self.route,occupancy,target,self.warm,envelope)
        else:
            path = self.diffusion.predict(frame,self.previous,int(self.cfg.sim.seed)+frame.step)
            action = track_diffusion(envelope,path)
            # 同时保留模型预测和首步执行，便于定位轨迹生成与跟踪偏差。
            model_trace = {'model_trajectory':path.tolist(),'model_track_accepted':action is not None}
        self.previous = ego.copy()
        fallback = action is None
        # 停车解可接受；有更安全且能推进的低速动作时重新起步。
        if fallback or (speed<.10 and action[3]<.05 and target>.1):
            alternate,alternate_mode = guarded_motion(envelope,target)
            if fallback or alternate_mode == 'guarded_progress':
                action,mode = alternate,alternate_mode
                fallback = True
        self.telemetry.append({'step':int(frame.step),'fallback':fallback,'mode':mode,
                               'recovery':bool(envelope.recovery),'route_s':float(s),
                               'speed':float(action[3]),'action':action.tolist(),**model_trace,
                               'latency_ms':(time.perf_counter()-started)*1000})
        return action


def build_policy(name,cfg,env):
    # 基线保持原实现和 reset/act 协议。
    if name == 'idm':
        from policies.idm_policy import IDMPolicy
        return IDMPolicy(cfg,env)
    if name == 'rl':
        from policies.rl_policy import RLPolicy
        return RLPolicy(cfg.sim)
    if name not in EGO_POLICIES:
        raise ValueError(f'unsupported ego policy: {name}')
    return BEVEgoPolicy(name,cfg,env)
