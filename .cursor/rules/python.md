# Python 开发规则

## 项目概述

数据闭环项目基于 Python 3.8-3.10，使用 PyTorch 进行深度学习处理，主要用于 AEB 视频数据处理、特征提取和场景回归。

## 编码规范

### 命名规范

- **类名**: 使用 PascalCase，如 `AEBFilter`, `VideoProcessor`, `SimpleRunner`
- **函数和变量**: 使用 snake_case，如 `process_video_frames`, `confidence_threshold`
- **常量**: 使用 UPPER_SNAKE_CASE，如 `SUPPORTED_FORMATS`, `DEFAULT_CONFIG`
- **私有方法**: 以下划线开头，如 `_validate_input`, `_process_frame`
- **模块名**: 使用小写字母和下划线，如 `abc_filter`, `video_utils`

### 类型注解

始终使用完整的类型注解，特别是函数参数和返回值：

```python
from typing import Dict, Any, Optional, List, Union, Tuple
import numpy as np
import torch

def extract_aeb_features(
    video_path: str,
    model_config: Dict[str, Any],
    threshold: Optional[float] = None,
    device: Optional[torch.device] = None
) -> Dict[str, Union[bool, float, np.ndarray]]:
    """
    从AEB视频中提取特征信息。

    Args:
        video_path: 视频文件路径
        model_config: 模型配置参数
        threshold: 置信度阈值
        device: 计算设备

    Returns:
        包含提取特征的字典
    """
    pass
```

### 文档字符串

使用 Google 风格的文档字符串，包含完整的参数说明、返回值和异常：

```python
def process_video_data(
    video_path: str,
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """
    处理视频数据，提取关键特征和元信息。

    Args:
        video_path (str): 视频文件路径，支持mp4、avi、264格式
        config (Dict[str, Any]): 处理配置参数
            - model_type (str): 模型类型，如'gdino', 'yolo'
            - confidence_threshold (float): 置信度阈值
            - batch_size (int): 批处理大小

    Returns:
        Dict[str, Any]: 处理结果字典
            - frames (List[np.ndarray]): 处理后的帧序列
            - features (Dict[str, np.ndarray]): 提取的特征
            - metadata (Dict[str, Any]): 元数据信息

    Raises:
        FileNotFoundError: 当视频文件不存在时
        ValueError: 当配置参数无效时
        RuntimeError: 当GPU内存不足时

    Example:
        >>> config = {"model_type": "gdino", "confidence_threshold": 0.5}
        >>> result = process_video_data("video.mp4", config)
        >>> print(result["features"].keys())
    """
    pass
```

### 异常处理

使用具体的异常类型，提供有意义的错误信息：

```python
import os
from loguru import logger

def load_video_file(video_path: str) -> np.ndarray:
    """加载视频文件"""
    try:
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        if not video_path.lower().endswith(('.mp4', '.avi', '.264')):
            raise ValueError(f"不支持的视频格式: {video_path}")

        # 视频加载逻辑
        return video_data

    except FileNotFoundError:
        logger.error(f"视频文件不存在: {video_path}")
        raise
    except ValueError as e:
        logger.error(f"视频格式错误: {e}")
        raise
    except Exception as e:
        logger.error(f"加载视频时发生未知错误: {e}")
        raise
```

### 导入规范

按以下顺序组织导入，每组之间用空行分隔：

```python
# 1. 标准库
import os
import sys
import time
from typing import Dict, Any, Optional, List, Union
from pathlib import Path
from functools import wraps

# 2. 第三方库
import numpy as np
import torch
import cv2
from loguru import logger
import yaml

# 3. 本地模块
from .abc_filter import ABCFilter
from ..utils import video_utils, config_utils
from ..core.registry import register_filter
```

## 项目架构规范

### 模块结构

```
data_closing/
├── filters/           # 过滤器模块
│   ├── aeb/          # AEB相关过滤器
│   ├── common/       # 通用过滤器
│   └── abc_filter.py # 抽象基类
├── extractor/        # 特征提取器
├── loader/           # 数据加载器
├── saver/            # 数据保存器
├── utils/            # 工具函数
├── core/             # 核心组件
│   ├── cmd/          # 命令行工具
│   ├── registry/     # 注册机制
│   └── utils/        # 核心工具
└── runner/           # 运行器
```

### 过滤器开发规范

所有过滤器必须继承 `ABCFilter` 并实现 `apply` 方法：

```python
from data_closing.filters.abc_filter import ABCFilter
from typing import Dict, Any

class AEBSceneFilter(ABCFilter):
    """
    AEB场景回归过滤器

    用于识别和过滤AEB触发场景，基于视频内容和帧头信息进行判断。
    """

    def __init__(
        self,
        confidence_threshold: float = 0.5,
        min_duration: float = 1.0,
        **kwargs
    ):
        """
        初始化AEB场景过滤器

        Args:
            confidence_threshold: 置信度阈值
            min_duration: 最小持续时间（秒）
        """
        super().__init__(filter_key="aeb_scene", task_id="aeb")
        self.confidence_threshold = confidence_threshold
        self.min_duration = min_duration
        self.print_init_info()

    def apply(self, data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """
        应用过滤逻辑

        Args:
            data: 输入数据字典，包含视频帧和元信息

        Returns:
            过滤结果字典
        """
        try:
            # 提取视频帧
            frames = data.get("frames", [])
            metadata = data.get("metadata", {})

            # 执行过滤逻辑
            is_aeb_scene = self._detect_aeb_scene(frames, metadata)
            confidence = self._calculate_confidence(frames, metadata)

            result = {
                "passed": is_aeb_scene and confidence >= self.confidence_threshold,
                "confidence": confidence,
                "duration": metadata.get("duration", 0.0),
                "frame_count": len(frames)
            }

            return {"aeb_scene": result}

        except Exception as e:
            logger.error(f"AEB场景过滤失败: {e}")
            return {"aeb_scene": {"passed": False, "error": str(e)}}

    def _detect_aeb_scene(self, frames: List[np.ndarray], metadata: Dict[str, Any]) -> bool:
        """检测是否为AEB场景"""
        # 实现具体的检测逻辑
        pass

    def _calculate_confidence(self, frames: List[np.ndarray], metadata: Dict[str, Any]) -> float:
        """计算置信度"""
        # 实现置信度计算逻辑
        pass
```

### 配置管理规范

使用 YAML 配置文件，遵循项目配置结构：

```yaml
# config/example/aeb_pipeline.yaml
runner:
  type: SimpleRunner
  loader:
    type: SimplePipelineLoader
    video_path: "sampleclips/Data_closed_loop/raw_uploads"
    batch_size: 1
    num_workers: 4
  filters:
    - type: AEBSceneFilter
      confidence_threshold: 0.7
      min_duration: 1.5
    - type: QualityFilter
      min_resolution: [640, 480]
      max_noise_level: 0.1
  saver:
    type: JSONSaver
    output_path: "output/results"
    save_metadata: true
```

## 性能优化规范

### 内存管理

- 使用生成器处理大文件，避免内存溢出
- 及时释放不需要的变量和 GPU 内存
- 使用 `del` 语句清理大对象

```python
def process_video_stream(video_path: str):
    """逐帧处理视频，避免内存溢出"""
    for frame in video_utils.frame_generator(video_path):
        processed_frame = process_frame(frame)
        yield processed_frame
        # 及时清理
        del frame
        del processed_frame

# 避免一次性加载所有帧
def process_video_all_frames(video_path: str):
    frames = video_utils.load_all_frames(video_path)  # 可能导致OOM
    return [process_frame(frame) for frame in frames]
```

### GPU 使用规范

- 检查 GPU 可用性
- 设置合适的设备
- 监控 GPU 内存使用

```python
from data_closing import cuda_device_count
import torch

def setup_computing_device():
    """设置计算设备"""
    if cuda_device_count() > 0:
        device = torch.device("cuda")
        logger.info(f"使用GPU: {torch.cuda.get_device_name()}")
        # 设置GPU内存分配策略
        torch.cuda.set_per_process_memory_fraction(0.8)
    else:
        device = torch.device("cpu")
        logger.warning("未检测到GPU，使用CPU模式")
    return device

def monitor_gpu_memory():
    """监控GPU内存使用"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        cached = torch.cuda.memory_reserved() / 1024**3
        logger.info(f"GPU内存使用: {allocated:.2f}GB / {cached:.2f}GB")
```

### 视频处理优化

- 支持多种格式：`.mp4`, `.avi`, `.264`, `.h264`
- 逐帧处理，避免一次性加载所有帧
- 使用多进程处理大量视频

```python
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

def process_videos_parallel(video_paths: List[str], max_workers: int = None):
    """并行处理多个视频"""
    if max_workers is None:
        max_workers = min(mp.cpu_count(), len(video_paths))

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(process_single_video, video_paths))

    return results
```

## 日志规范

### 日志级别使用

```python
from loguru import logger

# DEBUG: 详细的调试信息
logger.debug(f"处理视频帧: {frame_id}, 尺寸: {frame.shape}")

# INFO: 一般信息
logger.info(f"开始处理视频: {video_path}")

# WARNING: 警告信息
logger.warning(f"GPU内存不足，切换到CPU模式")

# ERROR: 错误信息
logger.error(f"视频解码失败: {video_path}")

# CRITICAL: 严重错误
logger.critical(f"系统资源耗尽，无法继续处理")
```

### 日志配置

```python
import sys
from loguru import logger

# 配置日志格式和输出
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level="INFO"
)

# 添加文件日志
logger.add(
    "logs/data_closing_{time:YYYY-MM-DD}.log",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}",
    rotation="1 day",
    retention="30 days",
    compression="zip"
)
```

## 测试规范

### 测试结构

```
tests/
├── filters/          # 过滤器测试
│   ├── test_aeb_filter.py
│   └── test_quality_filter.py
├── extractor/        # 提取器测试
├── loader/           # 加载器测试
├── integration/      # 集成测试
└── conftest.py       # 测试配置
```

### 测试编写

使用 pytest，包含参数化测试和 fixture：

```python
import pytest
import numpy as np
from data_closing.filters.aeb import AEBSceneFilter

class TestAEBSceneFilter:
    @pytest.fixture
    def filter_instance(self):
        """创建过滤器实例"""
        return AEBSceneFilter(confidence_threshold=0.5, min_duration=1.0)

    @pytest.fixture
    def sample_video_data(self):
        """创建测试视频数据"""
        return {
            "frames": [np.random.rand(480, 640, 3) for _ in range(30)],
            "metadata": {
                "duration": 1.0,
                "fps": 30,
                "resolution": [640, 480]
            }
        }

    @pytest.mark.parametrize("confidence_threshold,expected", [
        (0.3, True),
        (0.7, False),
        (0.5, True),
    ])
    def test_confidence_filtering(self, filter_instance, sample_video_data, confidence_threshold, expected):
        """测试置信度过滤"""
        filter_instance.confidence_threshold = confidence_threshold
        result = filter_instance.apply(sample_video_data)
        assert result["aeb_scene"]["passed"] == expected

    def test_empty_frames(self, filter_instance):
        """测试空帧处理"""
        data = {"frames": [], "metadata": {}}
        result = filter_instance.apply(data)
        assert result["aeb_scene"]["passed"] == False
        assert result["aeb_scene"]["frame_count"] == 0
```

## 代码质量检查

### 预提交检查配置

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/psf/black
    rev: 22.3.0
    hooks:
      - id: black
        language_version: python3.9
        args: [--line-length=88]

  - repo: https://github.com/pycqa/flake8
    rev: 4.0.1
    hooks:
      - id: flake8
        args: [--max-line-length=88, --ignore=E203, W503]

  - repo: https://github.com/pre-commit/mirrors-mypy
    rev: v0.991
    hooks:
      - id: mypy
        additional_dependencies: [types-PyYAML, types-requests]
```

### 代码覆盖率配置

```ini
# pytest.ini
[tool:pytest]
addopts =
    --cov=data_closing
    --cov-report=html
    --cov-report=term-missing
    --cov-fail-under=80
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
```

## 环境要求

### Python 版本

- Python >= 3.9, <= 3.10

### GPU 要求

- A30 以上 GPU
- 显存不低于 12GB
- CUDA 支持

### 核心依赖

```txt
# requirements.txt
PyYAML>=4.0.0
opencv-python-headless>=4.4,<5.0
torch>=2.0.0
numpy>=1.21.0
loguru>=0.7.0
pytest>=7.4.0
black>=22.0.0
flake8>=4.0.0
mypy>=0.991
```

## 开发建议

### 新功能开发流程

1. 创建功能分支：`git checkout -b feature/new-filter`
2. 实现核心功能，遵循编码规范
3. 添加完整的单元测试
4. 更新相关文档
5. 运行代码质量检查
6. 提交代码审查

### 性能优化建议

1. 使用性能监控装饰器
2. 分析内存使用情况
3. 优化 GPU 利用率
4. 考虑多进程处理
5. 使用性能分析工具（cProfile, line_profiler）

### 调试技巧

1. 使用 `loguru` 进行详细日志记录
2. 设置断点进行调试
3. 使用 `pdb` 进行交互式调试
4. 监控系统资源使用
5. 使用 `torch.profiler` 分析 GPU 性能
