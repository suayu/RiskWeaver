# RiskWeaver BEV 自车策略

策略名为 `idm`、`frenet`、`mpc` 和 `diffusion_planner`。所有策略通过 `reset(obs)` 和 `act(obs)` 接入 E1 仿真，并输出全局车身中心 `[x, y, yaw, speed]`。共用 Scenario Dreamer 的 Python 3.10 环境与现有 CommonRoad 子进程。Frenet 和 MPC 用结构化 BEV、短时恒速占用和标称路线走廊。自车 Diffusion Planner 使用官方 EMA 权重，边界偏移按标称半宽构建，信号灯编码为未知，限速用无数据掩码。

## 运行

在远端仓库根目录执行。官方模型及推理依赖放到实验资产目录，并保留现有仿真环境中的包版本。

```bash
export RISKWEAVER_PYTHON=/home2/zhaoyx/miniconda3/envs/scenario-dreamer/bin/python
bash scripts/prepare_ego_diffusion_assets.sh
export RW_EGO_DIFFUSION_DEVICE=cuda
```

历史 RiskWeaver 存档的冻结轨迹配对例子如下。输出目录需是新路径。

```bash
case=experiments/comparison_skills_diffusion70_20261124_r1/runs/skills/scenario_028
"$RISKWEAVER_PYTHON" experiments/comparison/run_ego_pairs.py \
  --manifest "$case/manifest.json" \
  --danger-trace "$case/run/movies/scenario_028/execution_trace.jsonl" \
  --output-dir work/ego_pair_028 --steps 41
```

省略 `--control-trace` 时，仅移除危险轨迹中的新增静态障碍，存档动态交通在两组中共享。提供同源无攻击的 `--control-trace` 则比较两份冻结交通。多场可使用 `--case-list`，传入由 `manifest`、`danger_trace` 和可选 `control_trace` 组成的 JSON 对象列表。每场运行到碰撞、路线自然终止或共同可用轨迹前缀结束。遇到存档缺少新视野车辆的预测时，以当前状态恒速推进该车辆，并记录替代行数。

逐场的 `result.json` 含接触、TTC、EA、几何车道走廊面积和动力学可达面积、I/R、视频及有效帧。汇总 `paired_metrics.json` 对每种策略列出碰撞率、各指标的有效分母和危险减对照的配对差值。有限前缀未发生碰撞只描述该前缀。Scoring 的预测输入可使用冻结交通未来，自车层仅接触当前和历史观测。

实时生成路径仍使用 E1 或 Skills + Diffusion 比较入口，`--policy` 选择上述策略。冻结交通回放与实时生成实验分别报告。

## 恢复与执行检查

Frenet 与 MPC 在中心线地图上仍使用标称走廊。若初始自车中心在走廊内且顺向、但车身越过近似边界，允许在固定的初始偏置包络内低速向参考线恢复。预测给出推进轨迹时检查制动尾段，可用动作每步复核车身的步间扫掠采样。阻塞期间可停车，后续帧重新尝试低速恢复。真实车道边界缺失时，这仍是近似几何。

Diffusion Planner 使用多点带符号速度和单轨车辆跟踪，记录原始模型轨迹、执行动作和安全兜底。观测到横穿交通时，短时跟踪和兜底动作还会检查停车后到 3 秒预测窗末端的占用，避免停在即将被横穿的区域。报告时标为 Diffusion Planner 加安全执行层。`ego_planning.json` 逐帧记录动作、路线坐标、初始偏置恢复状态以及计划执行、受约束推进、安全等待或紧急制动等模式。
