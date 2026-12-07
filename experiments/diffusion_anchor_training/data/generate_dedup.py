"""生成与现有时空锚点和运动学插值后端兼容的仿真轨迹窗口。"""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import csv
import hashlib
import html
import json
import sys

import numpy as np
from omegaconf import OmegaConf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT), str(ROOT/'work/skills_anchor_execution_20261109')]
from anchor_execution import interpolate_joint,check_dynamics,forward_headings
from policies.ego_profile import JointTrajectorySafetyGate
from policies.joint_safety import NoSafeJointCandidate,obb_clearance

DT = .1
STEPS = 32
TIMES = np.arange(1, STEPS+1)*DT
ANCHOR_TIMES = [0.,1.,2.,3.]
BEHAVIORS = ('accelerate','decelerate','straight','stop','cut_in','turn','overtake')
SPLITS = {'train':96,'validation':16,'test':16}


def propose(kind,rng):
    # 用若干可解析的驾驶运动产生稀疏锚点，稠密标签只来自正式插值后端。
    sign = rng.choice((-1,1))
    v = rng.uniform(4.,15.)
    t = np.arange(4.)
    peer = None
    if kind=='accelerate':
        acceleration = rng.uniform(.45,1.7)
        x = v*t + .5*acceleration*t*t
        y = t*0
    elif kind=='decelerate':
        v = rng.uniform(5.,16.)
        acceleration = rng.uniform(-1.75,-.48)
        x = v*t + .5*acceleration*t*t
        y = t*0
    elif kind=='stop':
        v = rng.uniform(.45,2.5)
        stop = rng.uniform(1.6,2.24)
        u = np.minimum(t,stop)
        x = v*u - .5*v/stop*u*u
        y = t*0
    elif kind=='turn':
        v = rng.uniform(5.,11.)
        angle = rng.uniform(.39,1.38)
        radius = 3*v/angle
        x = radius*np.sin(t*v/radius)
        y = sign*radius*(1-np.cos(t*v/radius))
    elif kind in ('cut_in','overtake'):
        v = rng.uniform(9.,16.) if kind=='cut_in' else rng.uniform(13.,19.)
        shift = rng.uniform(2.9,3.9)
        # 侧移先建立足够间距，随后收束航向，所有候选均保留完整占用复核。
        blend = (1-np.cos(np.pi*t/3))*.5
        x,y = v*t, sign*shift*blend
        if kind=='cut_in':
            peer = np.array([-rng.uniform(7.,16.),y[-1],rng.uniform(max(1.,v-3),v+1.),0.,0.,4.5,1.9,1.])
        else:
            peer = np.array([rng.uniform(16.,22.),0.,rng.uniform(2.5,5.),0.,0.,4.5,1.9,1.])
    else:
        x,y = v*t,t*0
    initial=np.array([0.,0.,v,0.,0.,4.7,1.9,1.])
    return initial,np.column_stack((x,y)),peer


def physical_labels(kind,initial,peer,teacher):
    positions,vel,yaw=teacher[:,:2],teacher[:,2:4],teacher[:,4]
    speed=np.linalg.norm(vel,axis=1)
    v0=initial[2]
    if kind=='accelerate':
        return speed[29]-v0>=1. and np.max(np.abs(positions[:,1]))<.15
    if kind=='decelerate':
        return v0-speed[29]>=1. and speed[29]>.4 and np.max(np.abs(positions[:,1]))<.15
    if kind=='straight':
        return np.max(np.abs(positions[:,1]))<.05 and np.max(np.abs(speed-v0))<.2
    if kind=='stop':
        return v0>=.4 and speed[-3:].max()<=.12 and positions[29,0]>.25
    if kind=='turn':
        return .35<=abs(yaw[29])<=1.5
    if kind=='cut_in':
        return abs(positions[29,1]-peer[1])<=.25 and abs(positions[29,1])>=2.7 and abs(yaw[29])<=.22 and positions[29,0]-(peer[0]+3*peer[2])>4.5
    return positions[29,0]-(peer[0]+3*peer[2])>4.5 and abs(positions[29,1])>=2.7 and abs(yaw[29])<=.22


def peer_margin(initial,peer,teacher):
    if peer is None:
        return None
    t=np.arange(65)*.05
    known=np.r_[0.,TIMES]
    samples = np.vstack((initial[[0,1,4]],teacher[:,[0,1,4]]))
    pose = np.column_stack([np.interp(t,known,samples[:,j]) for j in range(3)])
    ours = np.column_stack((pose,np.broadcast_to(initial[5:7],(len(t),2))))
    theirs = np.column_stack((peer[:2]+t[:,None]*peer[2:4],np.broadcast_to(peer[4:7],(len(t),3))))
    return float(np.min(obb_clearance(ours,theirs)))


def generate(config,kind,rng):
    initial,anchors,peer = propose(kind,rng)
    rows=np.stack((initial,peer)) if peer is not None else initial[None]
    env=SimpleNamespace(cfg=config,dt=DT,current_step=0,data_dict={'agent':[rows]},
        agent_active=np.ones(len(rows),bool),attack_intent=dict(target_id=0,source_step=0,
        anchors=anchors.tolist(),duration=30,anchor_times_s=ANCHOR_TIMES),
        get_scenario_frame=lambda:SimpleNamespace(static_obstacles_global=np.empty((0,5))),
        inject_joint_trajectory=lambda joint:None)
    j=interpolate_joint(env)
    audit=j.metadata['interpolation']
    if not audit['within_anchor_budget']:
        raise NoSafeJointCandidate('outside_anchor_budget')
    teacher=np.column_stack((j.positions_global[0],j.velocities_global[0],j.yaws_global[0,:,0]))
    if not physical_labels(kind,initial,peer,teacher):
        raise NoSafeJointCandidate('behavior_label_mismatch')
    margin=peer_margin(initial,peer,teacher)
    if margin is not None and margin<.15:
        raise NoSafeJointCandidate('peer_clearance_under_0.15m')
    return initial,anchors,peer,teacher,audit,margin


def views(out,rows,anchors,teacher,peers,initial):
    fig,axs=plt.subplots(4,2,figsize=(12,11),layout='constrained')
    for kind,ax in zip(BEHAVIORS,axs.ravel()):
        k=next(i for i,r in enumerate(rows) if r['behavior']==kind and r['split']=='test')
        p=teacher[k]
        ax.plot(np.r_[0,p[:,0]],np.r_[0,p[:,1]],color='#087d80',lw=2,label='Kinematic teacher')
        ax.scatter(anchors[k,:,0],anchors[k,:,1],facecolors='white',edgecolors='#bc4d36',s=32,zorder=5,label='Anchors')
        for t,(x,y) in enumerate(anchors[k]):
            offset=(3,-10) if kind=='stop' and t==3 else (3,4)
            ax.annotate(f'{t}s',(x,y),xytext=offset,textcoords='offset points',fontsize=7)
        if rows[k]['has_peer']:
            t=np.r_[0.,TIMES]
            q=peers[k,:2]+t[:,None]*peers[k,2:4]
            ax.plot(q[:,0],q[:,1],color='#855fb0',ls='--',lw=1.5,label='Peer (constant velocity)')
        if kind=='stop':
            ax.text(.04,.13,'Terminal speed ≤ 0.12 m/s',transform=ax.transAxes,fontsize=8)
        ax.set(title=kind.replace('_',' ').title(),xlabel='Forward (m)',ylabel='Left (m)')
        ax.set_aspect('equal',adjustable='datalim')
        ax.grid(alpha=.2)
        ax.legend(loc='best',fontsize=7)
    ax=axs.ravel()[-1]
    for kind in ('accelerate','decelerate','straight','stop'):
        k=next(i for i,r in enumerate(rows) if r['behavior']==kind and r['split']=='test')
        ax.plot(np.r_[0.,TIMES],np.r_[initial[k,2],np.linalg.norm(teacher[k,:,2:4],axis=-1)],label=kind)
    ax.set(title='Longitudinal behavior',xlabel='Time (s)',ylabel='Speed (m/s)')
    ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('Synthetic anchor library · independently rechecked teacher tracks',fontsize=14)
    fig.savefig(out/'behavior_atlas.png',dpi=150)
    plt.close(fig)


def main(out):
    out.mkdir()
    cfg_file=ROOT/'cfgs/sim/base.yaml'
    config=OmegaConf.create({'sim':OmegaConf.load(cfg_file)})
    config.sim.joint_trajectory_gate_enabled=True
    limits=JointTrajectorySafetyGate(config.sim).dynamic_limits
    seed=20261201
    rng=np.random.default_rng(seed)
    records=[]; initials=[]; anchors_all=[]; peers=[]; teachers=[]; hist=[]
    rejects={kind:Counter() for kind in BEHAVIORS}
    seen=set()
    for kind in BEHAVIORS:
        for label,count in SPLITS.items():
            accepted=0
            for _ in range(count*35):
                if accepted==count:
                    break
                try:
                    e,a,b,p,quality,margin=generate(config,kind,rng)
                except NoSafeJointCandidate as error:
                    rejects[kind][str(error)]+=1
                    continue
                # 对保存精度下的锚点坐标作全库厘米级去重，防止跨划分重复。
                token=tuple(np.rint(np.asarray(a,np.float32).ravel()*100).astype(np.int64))
                if token in seen:
                    rejects[kind]['duplicate_anchor_sequence']+=1
                    continue
                seen.add(token)
                # 从教师最终输出独立重算动力学、锚点对应帧和标签。
                _,_,valid=check_dynamics(p[:,:2],e,DT,limits)
                anchor_errors=np.linalg.norm(p[[9,19,29],:2]-a[1:],axis=-1)
                assert valid and np.isfinite(p).all() and np.max(anchor_errors)<=.25+1e-6
                assert forward_headings(p[:,2:4],e,DT) is not None
                sample_id=f'{kind}-{label}-{accepted:03d}'
                records.append(dict(id=sample_id,behavior=kind,split=label,has_peer=b is not None,
                    anchor_error_1s_m=float(anchor_errors[0]),anchor_error_2s_m=float(anchor_errors[1]),
                    anchor_error_3s_m=float(anchor_errors[2]),final_speed_mps=float(np.linalg.norm(p[29,2:4])),
                    end_lateral_m=float(p[29,1]),final_yaw_rad=float(p[29,4]),
                    projected=quality['projected'],follow_mode=quality['follow_mode'],
                    peer_min_gap_m=margin,**quality['peaks']))
                initials.append(e);anchors_all.append(a);peers.append(np.zeros(8) if b is None else b);teachers.append(p)
                tt=np.arange(-10,1)*DT
                observed=np.repeat(e[None],11,axis=0)
                observed[:,:2]+=tt[:,None]*e[2:4]
                hist.append(observed)
                accepted+=1
            print(kind,label,accepted,flush=True)
            if accepted!=count:
                raise RuntimeError(f'insufficient {kind}/{label}: {rejects[kind].most_common(6)}')
    teacher=np.asarray(teachers,np.float32)
    anchors=np.asarray(anchors_all,np.float32)
    e=np.asarray(initials,np.float32)
    peer=np.asarray(peers,np.float32)
    stored_error=np.linalg.norm(teacher[:,[9,19,29],:2]-anchors[:,1:],axis=-1)
    assert np.max(stored_error)<=.250001
    np.savez_compressed(out/'anchor_teachers.npz',sample_id=[r['id'] for r in records],
        behavior=[r['behavior'] for r in records],split=[r['split'] for r in records],
        anchor_times_s=ANCHOR_TIMES,anchors_xy=anchors,teacher=teacher,target_current=e,
        target_history=np.asarray(hist,np.float32),peer_current=peer,
        has_peer=[r['has_peer'] for r in records],dt=DT)
    with (out/'sample_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    result=dict(synthetic=True,seed=seed,total=len(records),per_behavior=dict(Counter(r['behavior'] for r in records)),
        per_split=dict(Counter(r['split'] for r in records)),dt=DT,steps=STEPS,anchor_times_s=ANCHOR_TIMES,
        centerline_filter=False,anchor_dedup_m=.01,limits=limits,anchor_threshold_m=.25,nominal_anchor_max_m=float(stored_error.max()),
        anchor_mae_m=stored_error.mean(axis=0).tolist(),
        peer_checked=sum(r['has_peer'] for r in records),
        min_peer_sat_separation_m=min(r['peer_min_gap_m'] for r in records if r['has_peer']),
        ref_kind='distinct held-out seeds share procedural maneuver families',
        rejection_counts={k:dict(v) for k,v in rejects.items()},
        interpolation_source_sha256=hashlib.sha256((ROOT/'work/skills_anchor_execution_20261109/anchor_execution.py').read_bytes()).hexdigest(),
        npz_sha256=hashlib.sha256((out/'anchor_teachers.npz').read_bytes()).hexdigest())
    (out/'manifest.json').write_text(json.dumps(result,indent=2))
    views(out,records,anchors,teacher,peer,e)
    (out/'README.md').write_text('''# 程序化锚点教师库

本数据为 BEV 仿真局部运动片段。锚点由程序生成，教师由 RiskWeaver 原运动学插值执行后端生成。包含按类别平衡的训练、验证和测试划分。真实 Skills 归档教师另存于阶段 A 数据，未混入本库。

`anchor_teachers.npz` 可用 `numpy.load(path, allow_pickle=False)` 读取。每条数据采用目标车起点为原点、初始航向为 x 轴的局部坐标。长度单位米，时间秒。速度 m/s，航向弧度。

- `anchors_xy` 是四个稀疏锚点，时间 `anchor_times_s` 为 0、1、2、3 秒
- `teacher` 是未来 32 步，列为 x、y、vx、vy、yaw，第 0 行对应 0.1 秒
- `target_current`、`target_history`、`peer_current` 的列为 x、y、vx、vy、yaw、长、宽、存在标志
- `target_history` 是 11 帧程序构造的恒速前史，包含 t=0 当前帧
- `has_peer` 指示是否存在参考车辆。参考车用当前速度作恒速预测。测试仅验证该假设下的包围盒分离，每 0.05 秒采样
- `sample_id`、`behavior`、`split` 分别指示样本编号、行为及划分

本库不按车道中心线筛选。没有真实道路拓扑、传感器栅格或反应式交通。程序划分用于检查运动和锚点学习，泛化评估需使用独立原始场景。教师经插值锚点验收，可以监督显式锚点条件分支。若同一条轨迹同时作为残差模型的输入参考和标签，应另构造合理的非零参考扰动。

`sample_audit.csv` 包含逐样本误差和行为检查结果，`manifest.json` 保存来源哈希、统计和拒绝原因。
''',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
