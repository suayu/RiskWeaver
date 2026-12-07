"""扩充合成锚点库，保留原样本并验收新的时空轨迹。"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import cumulative_trapezoid
from omegaconf import OmegaConf

ROOT=Path.cwd()
sys.path[:0]=[str(ROOT),str(ROOT/'work/skills_anchor_execution_20261109')]
from anchor_execution import check_dynamics, forward_headings
from policies.ego_profile import JointTrajectorySafetyGate
from policies.joint_safety import obb_clearance

CATEGORIES=('mid_speed_stop','hard_brake','cut_in_brake','merge_accel',
            'overtake_return','reactive_follow_brake','curve_brake','stop_go')
SPLITS={'train':100,'validation':50,'test':50}
PROFILE={'train':'quintic','validation':'cosine','test':'cubic'}
DT=.1
RES=.05
TIME=np.arange(-20,181)*RES
ANCHOR=[0.,1.,2.,3.]
LIMITS=dict(JointTrajectorySafetyGate(OmegaConf.load(ROOT/'cfgs/sim/base.yaml')).dynamic_limits)


class Reject(Exception):
    pass


def transition(t, start, end, family):
    u=np.clip((t-start)/(end-start),0.,1.)
    if family=='quintic':
        return u**3*(10-15*u+6*u*u)
    if family=='cosine':
        return (1-np.cos(np.pi*u))*.5
    return u*u*(3-2*u)


def integral(v):
    curve=cumulative_trapezoid(v,TIME,initial=0)
    return curve-curve[20]


def track(v,y=None,offset=0.,curve=None):
    # 通过速度和航向积分生成曲线，侧移使用独立平滑位移函数。
    if curve is not None:
        x,y=integral(v*np.cos(curve)),integral(v*np.sin(curve))
    else:
        x=integral(v)+offset
        y=np.zeros(len(TIME)) if y is None else np.broadcast_to(y,(len(TIME),)).copy()
    vx=np.gradient(x,RES)
    vy=np.gradient(y,RES)
    yaw=np.arctan2(vy,vx)
    if curve is not None:
        yaw=curve.copy()
    return np.column_stack((x,y,vx,vy,yaw))


def proposal(kind,part,rng):
    fam=PROFILE[part]
    t=TIME
    side=rng.choice((-1.,1.))
    shift=side*rng.uniform(3.2,3.9)
    mix=lambda start,end: transition(t,start,end,fam)
    constant=lambda v: np.full(len(t),v)
    peers=[]
    offset=0.
    if kind=='mid_speed_stop':
        v=constant(rng.uniform(5.,9.5))*(1-mix(rng.uniform(0,.15),rng.uniform(2.65,2.93)))
    elif kind=='hard_brake':
        v0=rng.uniform(13.5,19.)
        v=v0-rng.uniform(6.8,10.2)*mix(rng.uniform(.04,.24),rng.uniform(2.35,2.72))
    elif kind=='cut_in_brake':
        v0=rng.uniform(10.5,15.8)
        v=v0-rng.uniform(1.7,4.1)*mix(.15,2.85)
        y=shift*mix(.05,rng.uniform(2.55,2.92))
        # 参考车在目标车进入相邻横向区间后按脚本平滑减速。
        trigger=t[np.flatnonzero(np.abs(y)>=abs(shift)*.55)[0]]+.15
        rear=v0-rng.uniform(1.1,3.)-rng.uniform(.8,2.)*mix(trigger,trigger+1.4)
        peers=[track(rear,y=shift,offset=-rng.uniform(10.,18.))]
        return track(v,y=y),peers,offset,'merge_and_brake'
    elif kind=='merge_accel':
        v0=rng.uniform(7.5,12.5)
        v=v0+rng.uniform(1.5,4.0)*mix(.05,2.85)
        shift=side*rng.uniform(2.95,3.30)
        y=shift*mix(-.04,3.06)
        rear=v0-.5-rng.uniform(.5,1.5)*mix(1.2,2.75)
        front=v0+rng.uniform(1.8,3.5)+rng.uniform(0.,1.)*mix(.6,2.8)
        peers=[track(rear,y=shift,offset=-rng.uniform(13.,20.)),
               track(front,y=shift,offset=rng.uniform(16.,24.))]
        return track(v,y=y),peers,offset,'merge_into_gap'
    elif kind=='overtake_return':
        v0=rng.uniform(14.,18.5)
        relative=rng.uniform(5.8,7.3)
        shift=side*rng.uniform(3.25,3.55)
        finish=rng.uniform(7.04,7.35)
        offset=np.ceil((finish-2.78)/.1)*.1
        peers=[track(constant(v0-relative)+rng.uniform(.0,.6)*mix(1.3,3.8),
                     offset=rng.uniform(16.2,18.2))]
        y=shift*(mix(.0,3.15)-mix(rng.uniform(3.95,4.10),finish))
        return track(constant(v0),y=y),peers,offset,'return_after_pass'
    elif kind=='reactive_follow_brake':
        v0=rng.uniform(10.,16.5)
        loss=rng.uniform(3.0,5.5)
        v=v0-loss*mix(.52,2.96)
        peers=[track(v0+rng.uniform(-.5,.7)-(loss+.45)*mix(.15,2.44),
                     offset=rng.uniform(12.2,20.5))]
    elif kind=='curve_brake':
        v0=rng.uniform(8.5,13.8)
        v=v0-rng.uniform(2.2,4.2)*mix(.1,2.93)
        curve=side*rng.uniform(.30,.62)*mix(.0,3.1)
        return track(v,curve=curve),peers,offset,'bend_and_brake'
    else:
        v0=rng.uniform(1.0,3.7)
        v=v0*(1-mix(0.,1.12))+rng.uniform(1.6,4.2)*mix(1.7,3.13)
    return track(v),peers,offset,kind


def localize(states, origin):
    x,y,_,_,yaw=origin
    rot=np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])
    result=states.copy()
    result[:,:2]=(states[:,:2]-[x,y])@rot.T
    result[:,2:4]=states[:,2:4]@rot.T
    result[:,4]=(states[:,4]-yaw+np.pi)%(2*np.pi)-np.pi
    return result


def with_size(states,length=4.7,width=1.9):
    return np.column_stack((states,np.broadcast_to([length,width,1.],(len(states),3))))


def boxes(states,length=4.7,width=1.9):
    return np.column_stack((states[:,[0,1,4]],np.broadcast_to([length,width],(len(states),2))))


def audit_teacher(kind,teacher,initial,ego,peers,at):
    speed=np.linalg.norm(teacher[:,2:4],axis=1)
    v0=np.linalg.norm(initial[2:4])
    first=speed[0]
    v3=speed[29]
    delta=v3-v0
    acceleration=np.diff(np.r_[v0,speed])/DT
    decel=np.convolve(acceleration,np.ones(3)/3,mode='valid').min()
    lateral=abs(teacher[29,1])
    behavior={
        'mid_speed_stop':v0>=5 and speed[-3:].max()<=.12,
        'hard_brake':v3>2 and delta<=-5 and decel<=-4,
        'cut_in_brake':lateral>=2.8 and delta<=-1.5,
        'merge_accel':lateral>=2.8 and delta>=1.3,
        'overtake_return':abs(ego[at,1])>=2.55 and abs(ego[at+60,1])<=.4
            and ego[at+60,0]>peers[0][at+60,0]+5,
        'reactive_follow_brake':delta<=-2.2 and peers[0][at+60,0]>ego[at+60,0]+5 if peers else False,
        'curve_brake':abs(teacher[29,4])>=.27 and delta<=-1.9,
        'stop_go':v0>=.9 and speed[11:16].max()<=.12 and v3>=1.3,
    }[kind]
    if not behavior:
        raise Reject('behavior_mismatch')
    return float(v0),float(v3),float(decel)


def build(kind,part,rng):
    ego,peers,offset,phase=proposal(kind,part,rng)
    at=int(round((offset+1)/RES))
    ix=at+np.arange(1,33)*2
    origin=ego[at]
    initial=with_size(localize(ego[at:at+1],origin))[0]
    curve=localize(ego,origin)
    p=curve[ix].copy()
    anchor=curve[at+np.arange(4)*20,:2]
    v,peaks,valid=check_dynamics(p[:,:2],initial,DT,LIMITS)
    headings=forward_headings(v,initial,DT)
    if not valid or headings is None:
        raise Reject('dynamics_or_forward')
    p[:,2:4]=v
    p[:,4]=headings
    ae=np.linalg.norm(p[[9,19,29],:2]-anchor[1:],axis=-1)
    if ae.max()>.25:
        raise Reject('anchor_budget')
    v0,v3,decel=audit_teacher(kind,p,initial,ego,peers,at)
    checks=slice(20,at+65) if kind=='overtake_return' else slice(at,at+65)
    occupied=[boxes(ego[checks]),*[boxes(x[checks],4.5,1.9) for x in peers]]
    min_gap=None
    for i,a in enumerate(occupied):
        for b in occupied[:i]:
            # 复核记录内车辆对，间距要求与旧数据一致。
            gap=float(np.min(obb_clearance(a,b)))
            min_gap=gap if min_gap is None else min(gap,min_gap)
    if min_gap is not None and min_gap<.15:
        raise Reject('peer_clearance')
    if kind=='overtake_return':
        vf,_,ok=check_dynamics(ego[22::2,:2],with_size(ego[20:21])[0],DT,LIMITS)
        if not ok or forward_headings(vf,ego[20],DT) is None:
            raise Reject('full_maneuver_dynamics')
        ahead=ego[20:,0]-peers[0][20:,0]
        if ahead[0]>=-5 or not np.any(ahead>5):
            raise Reject('full_maneuver_not_overtake')
    if kind in ('cut_in_brake','merge_accel'):
        if (abs(ego[at+60,1]-peers[0][at+60,1])>.3
                or ego[at+60,0]-peers[0][at+60,0]<=4.6):
            raise Reject('merge_spacing')
    history=with_size(curve[at-20:at+1:2])
    ps=np.zeros((2,33,8),np.float32)
    pmask=np.zeros(2,dtype=bool)
    fullp=np.zeros((2,91,5),np.float32)
    for i,peer in enumerate(peers):
        ps[i]=with_size(localize(peer,origin)[at:at+65:2],4.5,1.9)
        fullp[i]=peer[20::2]
        pmask[i]=True
    return dict(anchors_xy=anchor,teacher=p,target_current=initial,target_history=history,
                peer_current=ps[0,0],has_peer=bool(peers),peer_trajectories=ps,peer_valid=pmask,
                full_target=ego[20::2],full_peers=fullp,window_offset_s=offset,
                phase=phase,initial_speed_mps=v0,terminal_speed_mps=v3,
                min_sustained_accel_mps2=decel,peer_min_gap_m=min_gap,**peaks)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def generate(old,out):
    out.mkdir()
    old_manifest=json.loads((old.parent/'manifest.json').read_text())
    assert digest(old)==old_manifest['npz_sha256']
    with np.load(old,allow_pickle=False) as f:
        prior={key:f[key] for key in f.files}
    seen=set(map(tuple,np.rint(prior['anchors_xy'].reshape(-1,8)*100).astype(int)))
    rng=np.random.default_rng(20261205)
    records=[]
    rejection={}
    for kind in CATEGORIES:
        rejection[kind]={}
        for split,count in SPLITS.items():
            reasons=Counter()
            rejection[kind][split]=reasons
            done=0
            for _ in range(3000):
                if done==count:
                    break
                try:
                    record=build(kind,split,rng)
                    key=tuple(np.rint(np.asarray(record['anchors_xy'],dtype=np.float32).ravel()*100).astype(int))
                    if key in seen:
                        raise Reject('duplicate_anchor')
                    seen.add(key)
                except Reject as error:
                    reasons[str(error)]+=1
                    continue
                done+=1
                scene=f'exp_{kind}_{PROFILE[split]}_{done:03d}'
                records.append(dict(record,behavior=kind,split=split,sample_id=scene,scene_id=scene,
                                    template_family=f'{kind}/{PROFILE[split]}'))
            print(kind,split,done,dict(reasons),flush=True)
            if done<count:
                raise RuntimeError(f'insufficient {kind}/{split}')
    new={}
    legacy_keys=set(prior)-{'dt','anchor_times_s'}
    arrays=('peer_trajectories','peer_valid','full_target','full_peers','window_offset_s',
            'phase','scene_id','template_family')
    for k in sorted(legacy_keys|set(arrays)):
        new[k]=np.asarray([r[k] for r in records],dtype=np.float32 if k in
                         {'anchors_xy','teacher','target_current','target_history','peer_current',
                          'peer_trajectories','full_target','full_peers','window_offset_s'} else None)
    new.update(dt=DT,anchor_times_s=ANCHOR,origin=np.full(len(records),'synthetic_v2'))
    np.savez_compressed(out/'synthetic_expansion.npz',**new)
    # 默认训练包仅合并现有通用字段，扩展场景数据另存，缺失状态不会误标成真实观测。
    combo={k:np.concatenate((prior[k],new[k])) for k in sorted(legacy_keys)}
    combo.update(dt=DT,anchor_times_s=ANCHOR,origin=np.r_[np.full(len(prior['teacher']),'synthetic_v1'),new['origin']])
    assert len(set(combo['sample_id']))==len(combo['sample_id'])
    assert len(np.unique(np.rint(combo['anchors_xy'].reshape(-1,8)*100).astype(int),axis=0))==len(combo['sample_id'])
    assert np.isfinite(combo['teacher']).all()
    np.savez_compressed(out/'anchor_teachers.npz',**combo)
    fields=['sample_id','behavior','split','template_family','phase','window_offset_s','initial_speed_mps',
            'terminal_speed_mps','min_sustained_accel_mps2','peer_min_gap_m',*LIMITS]
    with (out/'expansion_audit.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    manifest={'legacy':len(prior['sample_id']),'added':len(new['sample_id']),'total':len(combo['sample_id']),
              'split':dict(Counter(combo['split'])),'new_split':dict(Counter(new['split'])),
              'behavior':dict(Counter(combo['behavior'])),'families':PROFILE,
              'peer_windows':int(new['has_peer'].sum()),'limit_m':.25,'limits':LIMITS,
              'rejections':rejection,'legacy_npz_sha256':digest(old),
              'combined_sha256':digest(out/'anchor_teachers.npz'),
              'expansion_sha256':digest(out/'synthetic_expansion.npz')}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    generate(*map(Path,sys.argv[1:]))
