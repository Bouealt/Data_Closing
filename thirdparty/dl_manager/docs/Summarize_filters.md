# 视频筛选和复制工具

## 功能描述

这个工具用于根据预定义的过滤条件筛选视频文件并复制到指定目录。主要功能包括：

- 📊 **数据统计**: 分析视频数据的分布情况
- 🎯 **智能筛选**: 根据多种场景条件筛选视频
- 📁 **文件复制**: 将筛选出的视频及相关文件复制到目标目录
- 🔧 **灵活配置**: 支持多种命令行参数和配置选项

## 支持的筛选条件

### 基础场景筛选

- 行人横穿场景
- 骑行者横穿场景
- 斑马线场景
- 行人密度场景
- 对向车转弯/掉头场景

### 路段和时段筛选

- 城市道路/高速道路/乡村道路
- 白天/夜晚/黎明/黄昏时段
- 停车场/加油站/地下停车场

### 天气和光照条件

- 晴天/多云/雨天/雪天/雾天
- 强光/弱光/街灯照明

### 特殊场景

- 隧道场景
- 收费站场景
- 公交站场景
- 施工区域
- 载货三轮车
- 异形车或工程车辆
- 视频异常检测
- Cut-in/Cut-out 场景

## 安装依赖

```bash
pip install loguru tqdm
```

## 使用方法

### 基本用法

```bash
# 筛选并复制视频文件
python summarize_videos_by_filters.py --input /path/to/videos --output /path/to/output

# 只显示统计信息
python summarize_videos_by_filters.py --input /path/to/videos --stats-only

# 只筛选不复制
python summarize_videos_by_filters.py --input /path/to/videos --output /path/to/output --no-copy
```

### 高级用法

```bash
# 指定要复制的文件类型
python summarize_videos_by_filters.py --input /path/to/videos --output /path/to/output --exts .mp4 .filters.json

# 显示详细日志
python summarize_videos_by_filters.py --input /path/to/videos --output /path/to/output --verbose

# 设置日志级别
python summarize_videos_by_filters.py --input /path/to/videos --output /path/to/output --log-level DEBUG
```

### 命令行参数

| 参数           | 简写 | 必需 | 说明                                 |
| -------------- | ---- | ---- | ------------------------------------ |
| `--input`      | `-i` | ✅   | 包含 filters.json 文件的输入目录路径 |
| `--output`     | `-o` | ❌   | 输出目录路径（不指定则只统计）       |
| `--exts`       | -    | ❌   | 要复制的文件扩展名列表（默认: .mp4） |
| `--no-copy`    | -    | ❌   | 只筛选不复制文件                     |
| `--stats-only` | -    | ❌   | 只显示统计信息                       |
| `--verbose`    | `-v` | ❌   | 显示详细日志信息                     |
| `--log-level`  | -    | ❌   | 日志级别（DEBUG/INFO/WARNING/ERROR） |

## 使用示例

### 示例 1: 查看数据统计

```bash
python summarize_videos_by_filters.py \
  --input /defaultShare/data_closing/videos/dl_aebs/taix_aeb/shenzheng_20250703-20250704 \
  --stats-only
```

### 示例 2: 筛选行人横穿场景

```bash
python summarize_videos_by_filters.py \
  --input /defaultShare/data_closing/videos/dl_aebs/taix_aeb/shenzheng_20250703-20250704 \
  --output /tmp/pedestrian_crossing_videos \
  --exts .mp4 .filters.json \
  --verbose
```

### 示例 3: 筛选夜间隧道场景

```bash
python summarize_videos_by_filters.py \
  --input /defaultShare/data_closing/videos/dl_aebs/taix_aeb/shenzheng_20250703-20250704 \
  --output /tmp/night_tunnel_videos \
  --exts .mp4
```

### 示例 4: 批量处理多个目录

```bash
#!/bin/bash
# 批量处理脚本示例

input_dirs=(
  "/path/to/videos_20250101"
  "/path/to/videos_20250102"
  "/path/to/videos_20250103"
)

for input_dir in "${input_dirs[@]}"; do
  output_dir="/tmp/output/$(basename $input_dir)"

  echo "处理目录: $input_dir"
  python summarize_videos_by_filters.py \
    --input "$input_dir" \
    --output "$output_dir" \
    --exts .mp4 .filters.json
done
```

## 输出结构

工具会在输出目录中按筛选条件创建子目录：

```
output/
├── 行人横穿场景/
│   ├── video_001.mp4
│   ├── video_001.filters.json
│   └── ...
├── 路段/城市道路/
│   ├── video_002.mp4
│   └── ...
├── 时段/夜晚/
│   ├── video_003.mp4
│   └── ...
└── ...
```

## 配置文件

筛选规则在 `RULE_FILTER_NAMES_DOCS` 中定义，包括：

- `zh_name`: 中文名称
- `accuracy`: 准确率
- `support_day`: 支持日期
- `values`: 可能的值
- `zh_values`: 对应的中文值
- `select_values`: 要筛选的值
- `zh_select_values`: 对应的中文筛选值

## 注意事项

1. **文件格式**: 输入目录必须包含 `.filters.json` 文件
2. **路径格式**: 支持相对路径和绝对路径
3. **权限要求**: 确保对输入和输出目录有读写权限
4. **磁盘空间**: 复制大量视频文件时注意磁盘空间
5. **网络存储**: 处理网络存储上的文件时注意网络稳定性

## 故障排除

### 常见问题

1. **输入路径不存在**

   ```
   ❌ 输入路径不存在: /path/to/videos
   ```

   解决：检查路径是否正确，确保目录存在

2. **权限不足**

   ```
   ❌ Permission denied
   ```

   解决：检查文件和目录权限

3. **内存不足**
   ```
   ❌ MemoryError
   ```
   解决：分批处理或增加系统内存

### 调试模式

使用 `--verbose` 参数获取详细日志：

```bash
python summarize_videos_by_filters.py --input /path/to/videos --output /path/to/output --verbose
```

## 开发信息

- **版本**: 1.0.0
- **作者**: Data Closing Team
- **更新时间**: 2025-01-XX
- **依赖**: Python 3.7+, loguru, tqdm

## 许可证

内部使用工具，请勿外传。
