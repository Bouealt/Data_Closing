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

# ====== Define Arguments ======
DATABASE_ROOT="/defaultShare/data_closing/database"
TASK_ID="aebs"

FASTDUP_SIMILARITY_THRESHOLD=0.9
CHROMADB_SIMILARITY_THRESHOLD=0.9
RETRIEVAL_SIMILARITY_THRESHOLD=0.5

IS_OVERWRITE=true
MODEL_EMBEDDING_NAME="dinov2b"
COLLECTION_TYPE="rm"

CONFIG_PATH="two_step_config.yaml"

# ====== Run Python Script ======
echo "[INFO] 🚀 Running two_step_insert.py..."

python two_step_insert.py \
    --config_path "$CONFIG_PATH" \
    --path_database_root "$DATABASE_ROOT" \
    --task_id "$TASK_ID" \
    --fastdup_similarity_threshold "$FASTDUP_SIMILARITY_THRESHOLD" \
    --chromadb_similarity_threshold "$CHROMADB_SIMILARITY_THRESHOLD" \
    --retrieval_similarity_threshold "$RETRIEVAL_SIMILARITY_THRESHOLD" \
    --is_overwrite "$IS_OVERWRITE" \
    --model_embedding_name "$MODEL_EMBEDDING_NAME" \
    --collection_type "$COLLECTION_TYPE"

# ====== Completion Message ======
echo "[INFO] ✅ Script completed successfully."
echo "[INFO] 🕒 End Time: $(date '+%F %T')"
