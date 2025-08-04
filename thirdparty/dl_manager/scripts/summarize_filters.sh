#!/bin/bash
set -e           # Exit immediately if any command fails
set -o pipefail  # Capture errors in piped commands

# ====== Version Info ======
version_info_data_closing="v1.1.3"
echo "[INFO] 🔧 DataClosing Version: ${version_info_data_closing}"
echo "[INFO] 🕒 Start Time: $(date '+%F %T')"

# ====== Activate Conda Environment ======
ENV_PATH="/root/miniforge3/bin/activate"
ENV_NAME="dinov2"

if [ -f "$ENV_PATH" ]; then
    source "$ENV_PATH" "$ENV_NAME"
    echo "[INFO] ✅ Conda environment '${ENV_NAME}' activated."
else
    echo "[ERROR] ❌ Conda activation script not found at $ENV_PATH"
    exit 1
fi

# ====== Summary Message ======
REPS_PATH=/defaultShare/data_closing/reps/data_closing
# REPS_PATH=/qsjiang/dataclosing/data_closing_feature/data_closing

pushd $REPS_PATH

# Setting PYTHONPATH
ROOT_PATH=$PWD
pushd ${ROOT_PATH}
export PYTHONPATH=`${ROOT_PATH}`:$PYTHONPATH

# python thirdparty/dl_manager/analysis/summarize_videos_by_filters.py \
#     --input /path/to/videos \ # 输入路径，闭环的输出路径
#     --output /path/to/output \ # 归档路径，视频归类拷贝存放路径
#     --exts .mp4 \ # 归档哪些格式，支持filters.json等数据闭环标准数据基格式

python thirdparty/dl_manager/analysis/summarize_videos_by_filters.py \
    --input /defaultShare/data_closing/videos/dl_aebs/taix_aeb/shenzheng_20250522-20250523_test \
    --output /defaultShare/data_closing/scenes/aebs/shenzheng_20250522-20250523_test \
    --exts .mp4 \

# ====== Completion Message ======
echo "[INFO] ✅ Script completed successfully."
echo "[INFO] 🕒 End Time: $(date '+%F %T')"
