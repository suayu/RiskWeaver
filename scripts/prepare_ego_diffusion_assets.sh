#!/usr/bin/env bash
# 在实验资产目录安装推理依赖，复用已有仿真 Python，不升级其依赖。
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
assets=${RW_EGO_DIFFUSION_ASSETS:-"$root/work/ego_planner_assets"}
python=${RISKWEAVER_PYTHON:-python}
mkdir -p "$assets"
cd "$assets"
checkout() {
    local url=$1 name=$2 rev=$3
    if [[ ! -d "$name/.git" ]]; then
        git init -q "$name"
        git -C "$name" fetch --depth 1 "$url" "$rev"
        git -C "$name" checkout --detach FETCH_HEAD
    fi
    [[ $(git -C "$name" rev-parse HEAD) == "$rev" ]]
}
checkout https://github.com/ZhengYinan-AIR/Diffusion-Planner.git Diffusion-Planner a3a621f0b724c5fa6447f7a2fbaf9e0387bd35df
checkout https://github.com/motional/nuplan-devkit.git nuplan-devkit e9241677997dd86bfc0bcd44817ab04fe631405b
download() {
    local file=$1 digest=$2
    if [[ ! -f "$file" ]]; then
        curl -fLsS --retry 2 "${RW_HF_BASE:-https://huggingface.co}/ZhengYinan2001/Diffusion-Planner/resolve/main/$file?download=true" -o "$file.partial"
        echo "$digest  $file.partial" | sha256sum --check
        mv "$file.partial" "$file"
    fi
    echo "$digest  $file" | sha256sum --check
}
download args.json 7e62b89a50953f133d55484777e54490f7f24e58feec1efcf696bcc7b91bdf10
download model.pth 7a441df91ebe1c912d8262010c40486da24f425f757e2b4228072e251ab67d45
"$python" -m pip install --no-deps --target "$assets/vendor" timm==1.0.15 mmengine==0.10.7 addict==2.4.0 yapf==0.43.0 rich==13.9.4 markdown-it-py==3.0.0 mdurl==0.1.2
