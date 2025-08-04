# 数据闭环项目 Cursor 规则文档

本文档为数据闭环（Data Closing for AEB）项目定义了适配的 Cursor 开发规则，涵盖 Python 开发、Git 版本控制和通用开发规范。

## 📋 目录

- [Python 开发规则](#python-开发规则)
- [Git 版本控制规则](#git-版本控制规则)
- [通用开发规则](#通用开发规则)
- [项目特定规则](#项目特定规则)

---

## 🐍 Python 开发规则

### 代码风格与规范

#### 1. 命名规范
```python
# ✅ 推荐
class AEBFilter(ABCFilter):
    def apply_filter_logic(self, video_data):
        pass

# ❌ 避免
class aeb_filter(ABCFilter):
    def applyFilterLogic(self, videoData):
        pass
```

#### 2. 类型注解
```python
# ✅ 推荐：使用完整的类型注解
from typing import Dict, Any, Optional, List, Union
import numpy as np

def process_video_frames(
    frames: List[np.ndarray],
    config: Dict[str, Any],
    threshold: Optional[float] = None
) -> Dict[str, Union[bool, float]]:
    pass
```

#### 3. 文档字符串
```python
def extract_aeb_features(video_path: str, model_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    从AEB视频中提取特征信息。
    
    Args:
        video_path (str): 视频文件路径
        model_config (Dict[str, Any]): 模型配置参数
        
    Returns:
        Dict[str, Any]: 包含提取特征的字典
        
    Raises:
        FileNotFoundError: 当视频文件不存在时
        ValueError: 当配置参数无效时
        
    Example:
        >>> config = {"model_type": "gdino", "confidence_threshold": 0.5}
        >>> features = extract_aeb_features("video.mp4", config)
    """
    pass
```

#### 4. 异常处理
```python
# ✅ 推荐：具体的异常处理
try:
    result = process_video_data(video_path)
except FileNotFoundError:
    logger.error(f"视频文件不存在: {video_path}")
    raise
except ValueError as e:
    logger.error(f"视频数据格式错误: {e}")
    raise
except Exception as e:
    logger.error(f"处理视频时发生未知错误: {e}")
    raise
```

### 项目结构规范

#### 1. 模块组织
```
data_closing/
├── filters/           # 过滤器模块
│   ├── aeb/          # AEB相关过滤器
│   ├── common/       # 通用过滤器
│   └── abc_filter.py # 抽象基类
├── extractor/        # 特征提取器
├── loader/           # 数据加载器
├── saver/            # 数据保存器
└── utils/            # 工具函数
```

#### 2. 导入规范
```python
# ✅ 推荐：标准库 -> 第三方库 -> 本地模块
import os
import sys
from typing import Dict, Any, Optional

import numpy as np
import torch
from loguru import logger

from .abc_filter import ABCFilter
from ..utils import video_utils
```

### 性能优化

#### 1. 内存管理
```python
# ✅ 推荐：使用生成器处理大文件
def process_video_stream(video_path: str):
    """逐帧处理视频，避免内存溢出"""
    for frame in video_utils.frame_generator(video_path):
        yield process_frame(frame)

# ❌ 避免：一次性加载所有帧
def process_video_all_frames(video_path: str):
    frames = video_utils.load_all_frames(video_path)  # 可能导致OOM
    return [process_frame(frame) for frame in frames]
```

#### 2. GPU 使用
```python
# ✅ 推荐：检查GPU可用性
from data_closing import cuda_device_count

def setup_model():
    if cuda_device_count() > 0:
        device = torch.device("cuda")
        logger.info(f"使用GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device("cpu")
        logger.warning("未检测到GPU，使用CPU模式")
    return device
```

---

## 🔄 Git 版本控制规则

### 分支管理

#### 1. 分支命名规范
```bash
# 功能分支
feature/aeb-filter-optimization
feature/video-loader-enhancement

# 修复分支
fix/memory-leak-in-processor
fix/config-parsing-error

# 发布分支
release/v1.2.0
hotfix/critical-bug-fix
```

#### 2. 提交信息规范
```bash
# ✅ 推荐：使用约定式提交
feat(filters): 添加AEB场景回归过滤器
fix(loader): 修复视频解码内存泄漏问题
docs(readme): 更新安装说明
test(filters): 添加过滤器单元测试
refactor(utils): 重构视频处理工具函数
```

#### 3. 提交频率
- 每个功能点完成后立即提交
- 避免大量代码一次性提交
- 提交前进行代码自检

### 代码审查

#### 1. 审查清单
- [ ] 代码符合项目编码规范
- [ ] 添加了必要的测试用例
- [ ] 更新了相关文档
- [ ] 性能影响评估
- [ ] 向后兼容性检查

#### 2. 审查重点
```python
# 重点关注以下代码模式
class NewFilter(ABCFilter):
    def apply(self, data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        # 检查是否正确继承和实现抽象方法
        pass

# 检查配置文件的正确性
def validate_config(config: Dict[str, Any]) -> bool:
    # 确保配置验证逻辑完整
    pass
```

---

## 🛠️ 通用开发规则

### 开发环境

#### 1. 环境配置
```bash
# 推荐Python版本
Python >= 3.9, <= 3.10

# 推荐GPU配置
A30以上GPU，显存不低于12GB
```

#### 2. 依赖管理
```python
# requirements.txt 格式规范
# 核心依赖
PyYAML>=4.0.0
opencv-python-headless>=4.4,<5.0
torch>=2.0.0

# 开发依赖
pytest>=7.4.0
black>=22.0.0
flake8>=4.0.0
```

### 测试规范

#### 1. 测试结构
```
tests/
├── filters/          # 过滤器测试
├── extractor/        # 提取器测试
├── loader/           # 加载器测试
└── integration/      # 集成测试
```

#### 2. 测试编写
```python
# ✅ 推荐：使用pytest和参数化测试
import pytest
from data_closing.filters.aeb import AEBFilter

class TestAEBFilter:
    @pytest.fixture
    def filter_instance(self):
        return AEBFilter(confidence_threshold=0.5)
    
    @pytest.mark.parametrize("input_data,expected", [
        ({"confidence": 0.8}, True),
        ({"confidence": 0.3}, False),
    ])
    def test_confidence_filtering(self, filter_instance, input_data, expected):
        result = filter_instance.apply(input_data)
        assert result["passed"] == expected
```

### 日志规范

#### 1. 日志级别使用
```python
from loguru import logger

# DEBUG: 详细的调试信息
logger.debug(f"处理视频帧: {frame_id}")

# INFO: 一般信息
logger.info(f"开始处理视频: {video_path}")

# WARNING: 警告信息
logger.warning(f"GPU内存不足，切换到CPU模式")

# ERROR: 错误信息
logger.error(f"视频解码失败: {video_path}")

# CRITICAL: 严重错误
logger.critical(f"系统资源耗尽，无法继续处理")
```

#### 2. 日志格式
```python
# 推荐日志格式
logger.add(
    "logs/data_closing_{time:YYYY-MM-DD}.log",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}",
    rotation="1 day",
    retention="30 days"
)
```

---

## 🎯 项目特定规则

### 数据闭环上下文

#### 1. 视频处理规范
```python
# ✅ 推荐：支持多种视频格式
SUPPORTED_FORMATS = ['.mp4', '.avi', '.264', '.h264']

def validate_video_format(video_path: str) -> bool:
    """验证视频格式是否支持"""
    return any(video_path.lower().endswith(fmt) for fmt in SUPPORTED_FORMATS)
```

#### 2. 配置管理
```yaml
# config/example/example_pipeline_video_bs_all.yaml
runner:
  type: SimpleRunner
  loader:
    type: SimplePipelineLoader
    video_path: "sampleclips/Data_closed_loop/raw_uploads"
  filters:
    - type: AEBFilter
      confidence_threshold: 0.5
  saver:
    type: JSONSaver
    output_path: "output/results"
```

#### 3. 性能监控
```python
# 推荐：添加性能监控
import time
from functools import wraps

def performance_monitor(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        logger.info(f"{func.__name__} 执行时间: {end_time - start_time:.2f}秒")
        return result
    return wrapper
```

### 代码质量检查

#### 1. 预提交检查
```bash
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/psf/black
    rev: 22.3.0
    hooks:
      - id: black
        language_version: python3.9
  
  - repo: https://github.com/pycqa/flake8
    rev: 4.0.1
    hooks:
      - id: flake8
```

#### 2. 代码覆盖率
```python
# pytest.ini
[tool:pytest]
addopts = --cov=data_closing --cov-report=html --cov-report=term-missing
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
```

---

## 📝 总结

本规则文档为数据闭环项目提供了全面的开发指导，包括：

1. **Python开发规范**：确保代码质量和可维护性
2. **Git版本控制**：规范团队协作流程
3. **通用开发规则**：提升开发效率和代码质量
4. **项目特定规则**：适配数据闭环业务场景

遵循这些规则将有助于：
- 提高代码质量和可读性
- 减少bug和维护成本
- 提升团队协作效率
- 确保项目长期可维护性

---

*最后更新：2025年1月*
*适用版本：data_closing >= 1.0.0* 