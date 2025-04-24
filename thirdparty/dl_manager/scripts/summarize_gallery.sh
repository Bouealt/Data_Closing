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
CUDA_VISIBLE_DEVICES=1 python analysis/summarize_gallery.py

# ====== Completion Message ======
echo "[INFO] ✅ Script completed successfully."
echo "[INFO] 🕒 End Time: $(date '+%F %T')"
