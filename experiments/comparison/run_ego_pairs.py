"""用冻结的 RiskWeaver 交通证据运行四策略配对实验。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for folder in ('comparison_scoring_coverage_20261123', 'dual_track_20261105', 'skills_incremental_evidence_20261025', 'skills_natural_rollback_20261121'):
    sys.path.append(str(ROOT / 'work' / folder))

from experiments.comparison import run_e1_group as runner
from policies.attack_recovery import passive_joint
from policies.ego_planners import EGO_POLICIES, build_policy
from policies.obstacles import StaticObstacle
from dual_track_evaluation import apply_result
from json_safe import plain
from scoring_pressure import DualObserver
from scene_fault_policy import is_fault


class TraceReplay:
    def __init__(self,path,remove_added_static=False):
        self.states = {}
        self.predictions = {}
        self.dynamic_steps = set()
        self.remove_added_static = remove_added_static
        self.substituted_rows = 0
        with path.open() as stream:
            for line in stream:
                item = json.loads(line)
                if item['kind'] == 'state':
                    self.states[item['step']] = item
                elif item['kind'] == 'execution_prediction' and item['joint'] is not None:
                    self.predictions[item['step']] = item['joint']
                elif item['kind'] == 'attack_execution' and item.get('executed'):
                    self.dynamic_steps.add(item['step'])
        self.initial_static = {o['id'] for o in self.states[0]['static_obstacles']}
        self.length = 0
        while self.length in self.predictions and self.length+1 in self.states:
            self.length += 1
        if not self.length:
            raise ValueError('trace has no contiguous executed prediction prefix')
        self.first_added_static_step = next((step for step,row in sorted(self.states.items())
            if any(o['id'] not in self.initial_static for o in row['static_obstacles'])),None)

    def prepare_obstacles(self,env):
        step = env.current_step
        if step == 0:
            original = np.asarray(self.states[0]['agents'])
            actual = env.data_dict['agent'][-1]
            if original.shape != actual.shape or not np.allclose(original,actual,atol=1e-3) or not np.allclose(
                    self.states[0]['ego'][:7],env.ego_state[:7],atol=1e-3):
                raise ValueError('trace initial state does not match manifest')
        keep = {o['id']:o for o in self.states[step+1]['static_obstacles']
                if not self.remove_added_static or o['id'] in self.initial_static}
        existing = {o['id']:o for o in env.get_static_obstacles()}
        for key,row in existing.items():
            if keep.get(key) != row:
                env.obstacle_wrapper.delete(key)
        for key,row in keep.items():
            if existing.get(key) != row:
                env.obstacle_wrapper.create(StaticObstacle(key,row['type'],row['object_kind'],
                    tuple(row['center']),row['yaw'],row['length'],row['width'],row.get('height',1.0)))

    def inject(self,env):
        # 有记录的参与者执行存档预测。因视野差异新增的参与者走 CV，并单独计数。
        step = env.current_step
        record = self.predictions[step]
        saved = {agent:i for i,agent in enumerate(record['agent_ids'])}
        joint = passive_joint(env)
        for row, agent in enumerate(joint.agent_ids):
            idx = saved.get(int(agent))
            if idx is None or not record['valid_mask'][idx][0]:
                self.substituted_rows += 1
                continue
            count = min(joint.valid_mask.shape[1],len(record['valid_mask'][idx]))
            mask = np.asarray(record['valid_mask'][idx][:count],bool)
            for field in ('positions_global','velocities_global','yaws_global'):
                values = np.asarray(record[field][idx][:count])
                getattr(joint,field)[row,:count][mask] = values[mask]
            # 观测器可见冻结预测的有效区间，不能把缺失远期当成记录。
            joint.valid_mask[row,:] = False
            joint.valid_mask[row,:count] = mask
        env.inject_joint_trajectory(joint)
        return joint


def run(args):
    manifest,files = runner.validate_manifest(args.manifest)
    if len(files) != 1 or len(manifest['original_scenario_indices']) != 1:
        raise ValueError('each pair requires a single-scene manifest')
    trace_paths = {'danger':args.danger_trace,'control':args.control_trace or args.danger_trace}
    checks = {k:TraceReplay(v) for k,v in trace_paths.items()}
    steps = min(args.steps,*(r.length for r in checks.values()))
    if args.control_trace is None and (checks['danger'].first_added_static_step is None
                                       or checks['danger'].first_added_static_step > steps):
        raise ValueError('static ablation requires an added obstacle inside the evaluated prefix')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    root = args.output_dir
    index = manifest['original_scenario_indices'][0]
    runner.dump_json(root/'protocol.json',dict(scenario=index,seed=args.seed,steps=steps,
        control='matched_trace' if args.control_trace else 'remove_added_static_only',
        trace_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in trace_paths.items()},
        scoring='shared_DualObserver_stationary_v1',
        diffusion_feature_basis='nominal_bounds_unknown_signal_masked_speed_limit'))
    records = []
    for name in args.policies:
        for condition,path in trace_paths.items():
            replay = TraceReplay(path,condition=='control' and args.control_trace is None)
            out = root/name/condition
            out.mkdir(parents=True,exist_ok=False)
            options = argparse.Namespace(group='riskweaver_profile_off',policy=name,
                seed=args.seed,steps=steps,output_dir=out)
            overrides = runner.group_overrides(options.group,name,args.seed,steps)
            overrides += ['sim.llm.skills.enabled=false','sim.traffic_model.backend=external_joint','sim.traffic_model.guidance.mode=unguided',
                'sim.rag.enabled=false','sim.evaluation.ea.enabled=false','sim.evaluation.reachability.backend=commonroad',
                'sim.reachable_area_gate_enabled=false','sim.joint_trajectory_gate_enabled=false',
                f'sim.movie_path={out / "movies"}',f'sim.scenario_data_output_path={out / "carla"}']
            env = None
            try:
                with runner.initialize(version_base=None,config_path='../../cfgs'):
                    cfg = runner.compose(config_name='config',overrides=overrides)
                (out/'resolved_config.yaml').write_text(runner.OmegaConf.to_yaml(cfg,resolve=True))
                env = runner.Simulator(cfg, initialize_llm=False)
                env.test_files = [str(files[0])]
                policy = build_policy(name,cfg,env)
                observer = DualObserver(cfg.sim.evaluation)
                original_observer, original_dump = runner.FormalRiskObserver, runner.dump_json
                runner.FormalRiskObserver = lambda _: observer
                runner.dump_json = lambda path,value: original_dump(path,plain(value))
                try:
                    result = runner.run_episode(env,policy,0,index,options,traffic_replay=replay)
                finally:
                    runner.FormalRiskObserver, runner.dump_json = original_observer, original_dump
                result = apply_result(result,observer.challenge_result())
            except Exception as error:
                saved = out/'movies'/f'scenario_{index:03d}'/'attempt_result.json'
                result = json.loads(saved.read_text()) if saved.exists() else {'executed_steps':0}
                result.update(runtime_failure=True,runtime_failure_reason=f'{type(error).__name__}: {error}')
            result.update(policy=name,condition=condition,scenario_index=index,
                          observed_prefix_steps=steps, reached_prefix_limit=result['executed_steps']==steps,
                          replay_cv_substitution_rows=replay.substituted_rows,
                          recorded_dynamic_steps_in_prefix=sum(step<=result['executed_steps'] for step in replay.dynamic_steps))
            add_replay_ttc(result)
            result = plain(result)
            runner.dump_json(out/'result.json',result)
            records.append(result)
            runner.dump_json(root/'results.json',records)
            if env is not None and callable(getattr(env,'close',None)):
                env.close()
    runner.dump_json(root/'paired_metrics.json', summarize(records))
    return records


def add_replay_ttc(result):
    # 双轨观察器含静态物体 TTC，公共 E1 动态 TTC 原字段保留。
    windows = result.get('danger_windows', ())
    values = [row['outcome_obb_ttc_s'] for row in windows if row.get('outcome_obb_ttc_s') is not None]
    result['min_combined_ttc_s'] = min(values,default=None)
    result['min_combined_ttc_capped_7s'] = min(values,default=7.) if windows else None


def summarize(records):
    # 同一场景同时具备危险和对照结果才进入配对差值，逐指标保留有效分母。
    metrics = ('collision','min_combined_ttc_capped_7s','mean_evasive_acceleration_mps2',
               'geometric_drivable_area_m2','mean_reachable_area_m2','scene_challenge_score','outcome_severity_score')
    grouped = defaultdict(dict)
    for record in records:
        key = record['policy'],record['scenario_index']
        if record['condition'] in grouped[key]:
            raise ValueError(f'duplicate paired attempt: {key}')
        grouped[key][record['condition']] = record
    report = {}
    for name in sorted({key[0] for key in grouped}):
        pairs = [pair for key,pair in grouped.items() if key[0]==name]
        row = {'planned_pairs':len(pairs),'conditions':{},'paired_delta':{}}
        for condition in ('danger','control'):
            attempted = [p[condition] for p in pairs if condition in p]
            valid = [r for r in attempted if not is_fault(r) and r['executed_steps']>0]
            row['conditions'][condition] = {'attempted':len(attempted),'valid':len(valid)}
            for key in metrics:
                values = [float(r[key]) for r in valid if r.get(key) is not None]
                label = 'collision_rate' if key == 'collision' else key
                row['conditions'][condition][label] = {
                    'mean':float(np.mean(values)) if values else None,'observed':len(values)}
        for key in metrics:
            values = []
            for pair in pairs:
                if len(pair)!=2 or any(is_fault(r) or not r['executed_steps'] or r.get(key) is None for r in pair.values()):
                    continue
                values.append(float(pair['danger'][key])-float(pair['control'][key]))
            label = 'collision_rate' if key == 'collision' else key
            row['paired_delta'][label] = {'mean':float(np.mean(values)) if values else None,'observed':len(values)}
        report[name] = row
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manifest',type=Path)
    mode.add_argument('--case-list',type=Path,help='JSON list of manifest, danger_trace and optional control_trace')
    parser.add_argument('--danger-trace',type=Path)
    parser.add_argument('--control-trace',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--steps',type=int,choices=range(1,401),default=400,metavar='1..400')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--policies',nargs='+',choices=EGO_POLICIES,default=EGO_POLICIES)
    args = parser.parse_args()
    if args.manifest:
        if args.danger_trace is None:
            parser.error('--manifest requires --danger-trace')
        run(args)
    else:
        if args.danger_trace or args.control_trace:
            parser.error('--case-list provides its own traces')
        cases = json.loads(args.case_list.read_text())
        if not cases:
            parser.error('--case-list must contain at least one pair')
        args.output_dir.mkdir(parents=True,exist_ok=False)
        records = []
        for i,case in enumerate(cases):
            paths = {key:(args.case_list.parent / case[key]).resolve() if case.get(key) else None
                     for key in ('manifest','danger_trace','control_trace')}
            options = vars(args) | paths | {'output_dir':args.output_dir/f'case_{i:03d}'}
            records.extend(run(argparse.Namespace(**options)))
        runner.dump_json(args.output_dir/'results.json',records)
        runner.dump_json(args.output_dir/'paired_metrics.json',summarize(records))
