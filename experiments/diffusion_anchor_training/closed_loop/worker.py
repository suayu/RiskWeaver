"""在既有联合候选选择之前，用训练的短程扩散替换 Skills 目标行。"""
from pathlib import Path
import hashlib
import json
import os
import runpy
import sys
from functools import wraps

import numpy as np
from scipy.interpolate import CubicHermiteSpline
import torch

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from policies.diffusion_model_wrapper import DiffusionModelWrapper
from policies.safe_sim_adapter import _transform_points
from policies.joint_safety import NoSafeJointCandidate
from training_kernel import AnchorAdapter, as_control, sample_short

W = HERE/'stage2_step035000.pt'
RECEIPT = torch.load(W, map_location='cpu')
assert RECEIPT['step'] == 35000 and (RECEIPT['start'], RECEIPT['stride']) == (20, 7)
SHA = hashlib.sha256(W.read_bytes()).hexdigest()
predict = DiffusionModelWrapper.predict
select = DiffusionModelWrapper._select_joint_guided_action


def audit(**record):
    with Path(os.environ['RW_TRAINED_ADAPTER_TRACE']).open('a') as stream:
        stream.write(json.dumps(record)+'\n')


@wraps(predict)
def wrapped_predict(self, frame, attack_intent=None):
    if not hasattr(self, '_trained_condition'):
        if hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest() != RECEIPT['parent_sha256']:
            raise RuntimeError('official Diffusion backbone hash does not match the trained adapter')
        dim = RECEIPT['adapter']['to_context.2.bias'].numel()
        self._trained_condition = AnchorAdapter(dim).to(self.device)
        self._trained_condition.load_state_dict(RECEIPT['adapter'], strict=True)
        self._trained_condition.eval()
        audit(kind='loaded', scene=str(frame.scene_id), checkpoint_step=35000, sha256=SHA)
    self._trained_request = (frame, attack_intent)
    self._trained_current_audit = None
    try:
        result = predict(self, frame, attack_intent)
        result.metadata['trained_anchor_adapter'] = self._trained_current_audit
        return result
    finally:
        self._trained_request = None


def controls(points, times, speed, dt, horizon):
    nodes = np.r_[0., times]
    values = np.vstack((np.zeros(2), points))
    secants = np.diff(values, axis=0)/np.diff(nodes)[:, None]
    tangents = np.vstack(([speed, 0.], (secants[:-1]+secants[1:])*.5, secants[-1]))
    clock = (np.arange(horizon)+1)*dt
    ref = CubicHermiteSpline(nodes, values, tangents)(np.minimum(clock, nodes[-1]))
    ref += np.maximum(clock-nodes[-1], 0)[:,None]*tangents[-1]
    vectors = np.diff(np.vstack((np.zeros(2), ref)), axis=0)/dt
    velocity = np.linalg.norm(vectors, axis=1)
    yaw = np.arctan2(vectors[:,1], vectors[:,0])
    for index in range(len(yaw)):
        if velocity[index] < .15:
            yaw[index] = yaw[index-1] if index else 0.
    return as_control(velocity, yaw, speed, 0.)


@wraps(select)
@torch.no_grad()
def wrapped_select(self, net, model_batch, action, info, anchor_tensors=None):
    request = getattr(self,'_trained_request',None)
    if request is None or request[1] is None:
        return select(self, net, model_batch, action, info, anchor_tensors)
    from tbsim.utils.batch_utils import batch_utils

    frame, intent = request
    samples = info.get('action_samples')
    if samples is None:
        raise NoSafeJointCandidate('trained_adapter_requires_joint_candidates')
    positions, yaws = samples['positions'].clone(), samples['yaws'].clone()
    rows = torch.nonzero(model_batch['guidance_target_mask'], as_tuple=False).flatten()
    if len(rows)!=1 or positions.shape[-2]!=32 or abs(frame.dt-.1)>1e-6:
        raise NoSafeJointCandidate('trained_adapter_input_mismatch')
    row = int(rows[0])
    dt = float(frame.dt)
    times = np.asarray(intent['anchor_times_s'],dtype=float)[1:]-dt*(frame.step-int(intent['source_step']))
    active = (times >= dt-1e-6) & (times <= 32*dt+1e-6)
    if not active.any():
        return select(self, net, model_batch, action, info, anchor_tensors)
    safe = self.adapter.build(frame, controlled_agent_ids=[int(intent['target_id'])])
    anchors = _transform_points(np.asarray(intent['anchors'],dtype=np.float32)[1:],safe.agent_from_world[0])
    obs = {key:model_batch[key][row:row+1] for key in ('image','agent_hist','neigh_hist','curr_speed')}
    initial = batch_utils().get_current_states(obs,net.diffnet.dyn.type())
    n = positions.shape[1]
    device = positions.device
    module = self._trained_condition
    saved_times = module.times.clone()
    try:
        # 保持三个原始锚点槽位，并按重规划年龄更新相对时间。
        module.times.copy_(torch.as_tensor(times.clip(0),dtype=torch.float32,device=device))
        pts = torch.as_tensor(anchors,dtype=torch.float32,device=device).expand(n,-1,-1)
        mask = torch.as_tensor(active,dtype=torch.float32,device=device).expand(n,-1)
        context, temporal = module(net._encode_history(obs).float().expand(n,-1),pts,mask)
        proposal = controls(anchors[active], times[active], float(initial[0,2]), dt, 32)
        batch=dict(state=initial.expand(n,-1),proposal=torch.from_numpy(proposal).to(device).expand(n,-1,-1))
        noise = torch.randn((3,n,32,2),device=device)
        _, state = sample_short(net,context,temporal,batch,noise,20,7)
    finally:
        module.times.copy_(saved_times)
    if not torch.isfinite(state).all():
        raise NoSafeJointCandidate('trained_adapter_nonfinite')
    positions[row] = state[...,:2]
    yaws[row] = state[...,3:4]
    info['action_samples'] = dict(samples,positions=positions,yaws=yaws)
    action = type(action)(positions=positions[:,0],yaws=yaws[:,0])
    audit(kind='sampled',scene=str(frame.scene_id),step=int(frame.step),target=int(intent['target_id']),
          active_anchors=int(active.sum()),candidates=n)
    selected, index = select(self,net,model_batch,action,info,anchor_tensors)
    idx = np.rint(times[active]/dt).astype(int)-1
    error = np.linalg.norm(selected.positions[row,idx].cpu().numpy()-anchors[active],axis=-1)
    detail=dict(checkpoint_step=35000,sha256=SHA,active_anchor_count=int(active.sum()),
                relative_times_s=times[active].tolist(),anchor_errors_m=error.tolist(),
                max_error_m=float(error.max()))
    self._trained_current_audit=detail
    audit(kind='selected',scene=str(frame.scene_id),step=int(frame.step),target=int(intent['target_id']),**detail)
    return selected,index


DiffusionModelWrapper.predict = wrapped_predict
DiffusionModelWrapper._select_joint_guided_action = wrapped_select
if __name__ == '__main__':
    entry = ROOT/'work/comparison_scoring_coverage_20261123/worker_skills_diffusion.py'
    # runpy 需要显式加入历史评分模块目录。
    sys.path.insert(0, str(entry.parent))
    sys.argv[0] = str(entry)
    runpy.run_path(str(entry),run_name='__main__')
