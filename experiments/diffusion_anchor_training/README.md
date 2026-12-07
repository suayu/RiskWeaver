# RiskWeaver 扩散锚点适配器实验

本目录保存 2026 年 12 月配对实验使用的数据生成、训练和闭环加载入口。命令从 RiskWeaver 仓库根目录运行，对照组、验证划分和源码版本由同一份实验清单记录。

| 文件 | 用途 |
|---|---|
| data/generate_dedup.py | 使用原运动学插值后端生成 896 条初始教师数据 |
| data/generate.py | 生成 8 类扩展教师数据 |
| data/build_balanced.py | 将 v2 构建为 15 类各 150/25/25 条的主库 |
| formal_train.py、stage2_train.py | Waymo 预热和主训练 |
| paired_train.py、anchor_aux.py | 使用原 896 条或 v3 训练划分执行配对续训 |
| run_training.sh | 四 GPU 冒烟、三组同预算对照及有门槛的追加训练 |
| closed_loop/worker.py、closed_loop/training_kernel.py | 复现实验中阶段 2 第 35,000 步权重的闭环加载 |

先运行各训练入口的 `--help` 查看参数。训练需要自行准备有授权的 Waymo 片段及特征缓存，以及与哈希清单匹配的官方 Safe-Sim 配置和权重。v3 各实验目录还需各自的 `anchor_teachers.npz` 和 `manifest.json`。后台编排从实验根目录读取 `frozen/stage2_best.pt`，以独立的 `v3`、`waymo`、`legacy`、`extended` 子目录写入运行结果。可用 `PYTHON` 指定解释器。闭环实验入口读取同目录下的 `stage2_step035000.pt`，并沿用历史比较运行器要求的参数及日志配置。

权重、数据、缓存和运行日志由实验环境管理。固定时间锚点为 1、2、3 秒。Waymo 使用密集轨迹与运动分布监督，合成数据用于锚点辅助监督。
