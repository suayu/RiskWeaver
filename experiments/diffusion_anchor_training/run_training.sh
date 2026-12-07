#!/usr/bin/env bash
set -Eeuo pipefail
job=$(realpath "$1")
python=${PYTHON:-python}
parent="$job/frozen/stage2_best.pt"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1,2,3
trap 'code=$?; printf "%s\n" "$code" > "$job/exit_code"; (cd "$job/frozen" && sha256sum -c SHA256SUMS) > "$job/frozen_after.log"; sha256sum -c "$job/official.sha256" > "$job/original_official_after.log"; exit "$code"' EXIT
launch() {
  local arm=$1 name=$2 log=$3
  shift 3
  "$python" -u -m torch.distributed.run --standalone --nproc_per_node=4 "$job/paired_train.py" \
    --job "$job/$arm" --data "$job/$arm/data" --name "$name" --noise-start 20 --stride 7 \
    --batch 8 --accum 4 --amp --eval-count 256 "$@" >> "$job/$log.log" 2>&1
}
launch v3 waymo_plus smoke --steps 5000 --pause-after 200 --interval 200 --full-interval 5000 --parent "$parent"
# 在短程对照前复核冒烟结果，再从同一学习率日程的断点继续。
"$python" - "$job" <<'PY'
from pathlib import Path
import json, sys
p = Path(sys.argv[1])
log = (p/'smoke.log').read_text()
v = json.loads((p/'v3/waymo_plus_000200_metrics.json').read_text())
assert 'ANCHOR_AUX 200' in log and log.count('AMP skipped step') < 20
assert v['refiner']['n'] == 256 and v['synthetic_validation']['all']['n'] == 375
assert (p/'v3/waymo_plus_latest.pt').is_file()
PY
launch v3 waymo_plus v3 --steps 5000 --interval 1000 --full-interval 5000 --parent "$parent" --resume "$job/v3/waymo_plus_latest.pt"
launch waymo waymo_only waymo --steps 5000 --interval 1000 --full-interval 5000 --parent "$parent"
launch legacy waymo_plus legacy --steps 5000 --interval 1000 --full-interval 5000 --parent "$parent" --validation-job "$job/v3"

# 只凭配对验证开启下一段，封存测试始终留在训练流程之外。
"$python" - "$job" <<'PY'
from pathlib import Path
import json, sys
p = Path(sys.argv[1])
v3 = json.loads((p/'v3/waymo_plus_005000_metrics.json').read_text())
waymo = json.loads((p/'waymo/waymo_only_005000_metrics.json').read_text())
legacy = json.loads((p/'legacy/waymo_plus_005000_metrics.json').read_text())
base = json.loads((p/'v3/synthetic_baseline.json').read_text())
real, control = v3['refiner'], waymo['refiner']
sim = v3['synthetic_validation']['all']
assert real['n'] == control['n'] == legacy['refiner']['n'] == 4000
assert sim['n'] == base['all']['n'] == waymo['synthetic_validation']['all']['n'] == legacy['synthetic_validation']['all']['n'] == 375
checks = {
    'waymo_p95': real['terminal_p95_m'] <= control['terminal_p95_m'] + .03,
    'waymo_all_anchor_rate': real['all_within_025'] >= control['all_within_025'] - .02,
    'waymo_motion': all(v <= max(1.2 * waymo['motion_w1_refiner'][k], waymo['motion_w1_refiner'][k] + .005)
                        for k, v in v3['motion_w1_refiner'].items()),
    'synthetic_p95': sim['terminal_p95_m'] < min(base['all']['terminal_p95_m'],
        waymo['synthetic_validation']['all']['terminal_p95_m'], legacy['synthetic_validation']['all']['terminal_p95_m']),
}
(p/'decision.json').write_text(json.dumps(dict(continue_training=all(checks.values()), checks=checks), indent=2))
PY
if "$python" -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["continue_training"])' "$job/decision.json"; then
  launch extended waymo_plus extended --steps 10000 --interval 1000 --full-interval 2000 --lr 1e-5 \
    --parent "$job/v3/waymo_plus_step005000.pt"
fi
