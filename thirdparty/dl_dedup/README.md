# 数据检索使用指南

📘 **完整文档参考**：数据去重和检索操作手册  
💻 **技术支持**：联系算法工程师【@胡洪】

> ⚠️ **使用系统默认素材库**，参考【一】  
> ⚠️ **不使用系统默认素材库**，参考【二】
> ⚠️ **数据插入(管理员)**，参考【三】

---

## 一、图检图（特征库存在）极简使用指南

### 1. 使用场景

适用于以下场景：

- ✅ 直接使用已构建好的特征库（无需重新构建）
- ✅ 执行 AEB 等场景的全局图像检索
- ✅ 通过调整阈值控制检索结果严格度

---

### 2. 三步快速上手

#### 2.1 步骤 1：准备执行环境

```bash
# 1. 启动适配镜像
192.168.80.66:5000/other/data_closing_v1.1.4.2-qsjiang:data_closing

# 2. 复制示例脚本到工作目录
cp /defaultShare/data_closing/reps/frames_deduplicator/scripts/scripts_example_aeb.sh ~/my_retrieval.sh
```
![使用默认素材库](imgs/dl_dedup_setting.png)

#### 2.2 步骤 2：配置核心参数

编辑 `~/my_retrieval.sh`：

```bash
# >>>>>【必填参数】<<<<<
sences_names=case_chassis_trailer
query_images_path=/defaultShare/data_closing/scenes/aebs/${sences_names}/JPEGImages_select
query_images_path_results=/defaultShare/data_closing/scenes/aebs/${sences_names}/output_retrieval_img2img
RETRIEVAL_SIMILARITY_THRESHOLD=0.35

# >>>>>【保持默认】<<<<<
DATABASE_ROOT="/defaultShare/data_closing/database"
TASK_ID="aebs"
MODEL_EMBEDDING_NAME="dinov2b"
FASTDUP_SIMILARITY_THRESHOLD=0.9
CHROMADB_SIMILARITY_THRESHOLD=0.9
IS_OVERWRITE=true
COLLECTION_TYPE="rm"
```

#### 2.3 步骤 3：执行检索任务

```bash
bash ~/my_retrieval.sh
```

#### 2.4 完整脚本内容

```bash
# NOTE: Define variables for your script's arguments
# 配置源数据路径和挖掘结果保存路径，以及相似度调整，值越大，表示检出值越高
sences_names=case_chassis_trailer
query_images_path=/defaultShare/data_closing/scenes/aebs/${sences_names}/JPEGImages_select
query_images_path_results=/defaultShare/data_closing/scenes/aebs/${sences_names}/output_retrieval_img2img
RETRIEVAL_SIMILARITY_THRESHOLD=0.35


# NOTE: aebs使用默认参数
DATABASE_ROOT="/defaultShare/data_closing/database"
TASK_ID="aebs"
FASTDUP_SIMILARITY_THRESHOLD=0.9
CHROMADB_SIMILARITY_THRESHOLD=0.9
IS_OVERWRITE=true
MODEL_EMBEDDING_NAME="dinov2b"
COLLECTION_TYPE="rm"

# activate envs
ENV_PATH="/root/miniforge3/bin/activate"
ENV_NAME="dinov2"

if [ -f "$ENV_PATH" ]; then
    source "$ENV_PATH" "$ENV_NAME"
    echo "[INFO] ✅ Conda environment '${ENV_NAME}' activated."
else
    echo "[ERROR] ❌ Conda activation script not found at $ENV_PATH"
    exit 1
fi

pushd /defaultShare/data_closing/reps/frames_deduplicator

python two_step_dedup.py 1 \
    /defaultShare/data_closing/output/log/${TASK_ID} \
    /defaultShare/data_closing/database/${TASK_ID} \
    --query_images_path ${query_images_path} \
    --query_images_path_results ${query_images_path_results} \
    --fastdup_similarity_threshold $FASTDUP_SIMILARITY_THRESHOLD \
    --chromadb_similarity_threshold $CHROMADB_SIMILARITY_THRESHOLD \
    --retrieval_similarity_threshold $RETRIEVAL_SIMILARITY_THRESHOLD \
    --model_embedding_name $MODEL_EMBEDDING_NAME \
    --is_overwrite  \
    --collection_type $COLLECTION_TYPE \
    --method_process_raw_data "" \


popd

rm *core.*

```

---

### 3. 关键参数说明

| 参数名                       | 推荐值   | 说明                                                     |
|----------------------------|----------|----------------------------------------------------------|
| RETRIEVAL_SIMILARITY_THRESHOLD | 0.3~0.6  | 核心参数，越大越严格：0.3（宽松），0.6（严格）          |
| FASTDUP_SIMILARITY_THRESHOLD   | 0.9      | 快速去重阈值（保持默认）                                 |
| CHROMADB_SIMILARITY_THRESHOLD | 0.9      | 特征库匹配阈值（保持默认）                               |

---

### 4. 结果验证

- 输出目录结构应如下：

```
output_retrieval_img2img/
├── query_results       # 检索结果
└── work_dir/           # 运行日志
```

---

### 5. 常见问题速查

- **Q1：路径权限错误**
  ```bash
  chmod 755 ~/my_retrieval.sh
  ls -ld ${query_images_path}
  ```

- **Q2：调整检出严格度**
  ```bash
  sed -i 's/RETRIEVAL_SIMILARITY_THRESHOLD=.*/RETRIEVAL_SIMILARITY_THRESHOLD=0.45/' ~/my_retrieval.sh
  ```

- **Q3：数据库连接失败**
  ```bash
  ls /defaultShare/data_closing/database/aebs
  ```

---

### 6. 高级功能

- **启用增量更新模式（保留已有特征）**

```bash
export IS_OVERWRITE=false
```

- **使用不同特征提取模型**

```bash
export MODEL_EMBEDDING_NAME="resnet50"
```

---

## 二、图检图（特征库不存在）使用指南

### 1. 使用场景

适用于以下任务：

- ✅ 特征库不存在，需使用自定义数据构建特征库
- ✅ 需按需调整检索结果阈值严格度

---

### 2. 三步快速上手

#### 2.1 步骤 1：准备执行环境

```bash
# 1. 启动适配镜像
192.168.80.66:5000/other/data_closing_v1.1.4.2-qsjiang:data_closing

# 2. 复制示例脚本到工作目录
cp /defaultShare/data_closing/reps/frames_deduplicator/scripts/scripts_example_aeb.sh ~/my_retrieval.sh
```

#### 2.2 步骤 2：配置核心参数

- （1）DATABASE_ROOT和TASK_ID需要修改，不能用默认的；
- （2）gallery_images_path必须提供，用来指向素材库；
- （3）其他配置和【一】类似

```bash
# >>>>>【必填参数】<<<<<
sences_names=case_chassis_trailer  # 场景名称
query_images_path=/defaultShare/data_closing/scenes/aebs/${sences_names}/JPEGImages_select  # 待检索图片目录
query_images_path_results=/defaultShare/data_closing/scenes/aebs/${sences_names}/output_retrieval_img2img  # 结果输出目录
gallery_images_path=/defaultShare/data_closing/scenes/aebs/case_tricycle_special_20250415/tricycle

# >>>>>【必须修改】<<<<<
DATABASE_ROOT="/defaultShare/data_closing/myself_path"
TASK_ID="myself_task_id"  # 任务标识符


RETRIEVAL_SIMILARITY_THRESHOLD=0.35  # 相似度阈值（0-1，越大越严格）
MODEL_EMBEDDING_NAME="dinov2b"  # 特征提取模型
```

#### 2.3 步骤 3：执行检索任务

```bash
bash ~/my_retrieval.sh
```

#### 2.4 完整脚本内容
![不适用默认素材库](imgs/dl_dedup_gallery_setting.png)
```bash

pushd /defaultShare/data_closing/reps/frames_deduplicator
conda activate dinov2
pip list|grep fast


# NOTE:retrieval images by images.
# sences_names=barricade_vehicle
# query_images_path=/defaultShare/data_closing/scenes/aebs/case_barricade_vehicle/JPEGImages_Cut
# query_images_path_results=/defaultShare/data_closing/scenes/aebs/case_barricade_vehicle/output_retrieval_img2img


sences_names=case_tricycle_special_20250415
query_images_path=/defaultShare/data_closing/scenes/aebs/case_tricycle_special_20250415/target
query_images_path_results=/defaultShare/data_closing/scenes/aebs/case_tricycle_special_20250415/output_retrieval_img2img
gallery_images_path=/defaultShare/data_closing/scenes/aebs/case_tricycle_special_20250415/tricycle


ENV_PATH="/root/miniforge3/bin/activate"
ENV_NAME="dinov2"

if [ -f "$ENV_PATH" ]; then
    source "$ENV_PATH" "$ENV_NAME"
    echo "[INFO] ✅ Conda environment '${ENV_NAME}' activated."
else
    echo "[ERROR] ❌ Conda activation script not found at $ENV_PATH"
    exit 1
fi

pushd /defaultShare/data_closing/reps/frames_deduplicator

# Define variables for your script's arguments
DATABASE_ROOT="/defaultShare/data_closing/database"
TASK_ID="case_tricycle_special_20250415"
FASTDUP_SIMILARITY_THRESHOLD=0.9
CHROMADB_SIMILARITY_THRESHOLD=0.9
RETRIEVAL_SIMILARITY_THRESHOLD=0.20
# NOTE:
IS_OVERWRITE=true
MODEL_EMBEDDING_NAME="dinov2b"
COLLECTION_TYPE="rm"

python two_step_dedup.py 1 \
    /defaultShare/data_closing/output/log/${TASK_ID} \
    /defaultShare/data_closing/scenes/aebs/case_tricycle_special_20250415/${TASK_ID} \
    --query_images_path ${query_images_path} \
    --query_images_path_results ${query_images_path_results} \
    --fastdup_similarity_threshold $FASTDUP_SIMILARITY_THRESHOLD \
    --chromadb_similarity_threshold $CHROMADB_SIMILARITY_THRESHOLD \
    --retrieval_similarity_threshold $RETRIEVAL_SIMILARITY_THRESHOLD \
    --model_embedding_name $MODEL_EMBEDDING_NAME \
    --is_overwrite  \
    --collection_type $COLLECTION_TYPE \
    --method_process_raw_data "" \
    --gallery_images_path ${gallery_images_path} \


popd

rm *core.*

```

--- 

如果需要我帮你生成 `.md` 文件格式或按项目规范格式进一步整理，也可以告诉我！

## 三、数据插入操作（管理员）
```bash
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

```