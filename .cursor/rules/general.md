# 通用开发规则

## 开发环境配置

### 环境要求

#### Python 环境

```bash
# 推荐Python版本
Python >= 3.9, <= 3.10

# 虚拟环境管理
python -m venv data_closing_env
source data_closing_env/bin/activate  # Linux/Mac
# 或
data_closing_env\Scripts\activate  # Windows
```

#### GPU 环境

```bash
# GPU要求
- A30以上GPU
- 显存不低于24GB
- CUDA支持

# 检查GPU状态
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

#### 系统依赖

```bash
# 安装系统依赖
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    libopencv-dev \
    ffmpeg \
    git
```

### 开发工具配置

#### IDE 配置

```json
// .vscode/settings.json
{
  "python.defaultInterpreterPath": "./data_closing_env/bin/python",
  "python.linting.enabled": true,
  "python.linting.flake8Enabled": true,
  "python.formatting.provider": "black",
  "python.testing.pytestEnabled": true,
  "python.testing.pytestArgs": ["tests/"],
  "editor.formatOnSave": true,
  "editor.codeActionsOnSave": {
    "source.organizeImports": true
  }
}
```

#### 代码格式化配置

```toml
# pyproject.toml
[tool.black]
line-length = 88
target-version = ['py39']
include = '\.pyi?$'
extend-exclude = '''
/(
  # directories
  \.eggs
  | \.git
  | \.hg
  | \.mypy_cache
  | \.tox
  | \.venv
  | build
  | dist
)/
'''

[tool.isort]
profile = "black"
multi_line_output = 3
line_length = 88
```

## 依赖管理

### 依赖分类

```txt
# requirements/runtime.txt - 运行时依赖
PyYAML>=4.0.0
opencv-python-headless>=4.4,<5.0
torch>=2.0.0
numpy>=1.21.0
loguru>=0.7.0
tqdm>=4.0.0,<5.0.0
bitstruct>=8.0.0
jsonargparse
filterpy>=1.4.5
transformers>=4.40.0
Jinja2>=3.0.0

# requirements/dev.txt - 开发依赖
pytest>=7.4.0
black>=22.0.0
flake8>=4.0.0
mypy>=0.991
pre-commit>=2.20.0
pytest-cov>=4.0.0
pytest-mock>=3.10.0

# requirements/optional.txt - 可选依赖
pinyin
av
datasets
qwen_vl_utils
peft
timeout_decorator
jsonlines
omegaconf
imgaug
```

### 依赖安装

```bash
# 安装基础依赖
pip install -r requirements/runtime.txt

# 安装开发依赖
pip install -r requirements/dev.txt

# 安装可选依赖
pip install -r requirements/optional.txt

# 开发模式安装
pip install -e .
```

## 项目结构规范

### 目录结构

```
data_closing/
├── data_closing/          # 主包目录
│   ├── __init__.py
│   ├── filters/           # 过滤器模块
│   ├── extractor/         # 特征提取器
│   ├── loader/            # 数据加载器
│   ├── saver/             # 数据保存器
│   ├── utils/             # 工具函数
│   ├── core/              # 核心组件
│   └── runner/            # 运行器
├── config/                # 配置文件
│   ├── example/           # 示例配置
│   └── user/              # 用户配置
├── tests/                 # 测试代码
├── docs/                  # 文档
├── tools/                 # 工具脚本
├── demos/                 # 演示代码
├── setup.py              # 安装配置
├── requirements.txt       # 依赖文件
└── README.md             # 项目说明
```

### 文件命名规范

```
# Python文件
module_name.py              # 模块文件
class_name.py              # 类文件
function_name.py           # 函数文件

# 配置文件
config_name.yaml           # YAML配置
config_name.json           # JSON配置
config_name.ini            # INI配置

# 测试文件
test_module_name.py        # 模块测试
test_class_name.py         # 类测试
test_function_name.py      # 函数测试

# 文档文件
README.md                  # 说明文档
API.md                     # API文档
CHANGELOG.md               # 变更日志
```

## 配置管理

### 配置文件结构

```yaml
# config/example/aeb_pipeline.yaml
runner:
  type: SimpleRunner
  name: "AEB数据处理流水线"
  description: "用于AEB视频数据的完整处理流程"

  loader:
    type: SimplePipelineLoader
    video_path: "sampleclips/Data_closed_loop/raw_uploads"
    batch_size: 1
    num_workers: 4
    supported_formats: [".mp4", ".avi", ".264"]

  filters:
    - type: AEBSceneFilter
      confidence_threshold: 0.7
      min_duration: 1.5
      description: "AEB场景回归过滤器"

    - type: QualityFilter
      min_resolution: [640, 480]
      max_noise_level: 0.1
      description: "视频质量过滤器"

  saver:
    type: JSONSaver
    output_path: "output/results"
    save_metadata: true
    compression: "gzip"
```

### 环境变量配置

```bash
# .env 文件
DATA_CLOSING_HOME=/path/to/data_closing
CUDA_VISIBLE_DEVICES=0
TOKENIZERS_PARALLELISM=false
PYTHONPATH=/path/to/data_closing

# 日志配置
LOG_LEVEL=INFO
LOG_PATH=logs/
LOG_ROTATION=1 day
LOG_RETENTION=30 days

# GPU配置
GPU_MEMORY_FRACTION=0.8
GPU_DEVICE_ID=0
```

## 日志管理

### 日志配置

```python
import sys
from loguru import logger

# 移除默认处理器
logger.remove()

# 控制台输出
logger.add(
    sys.stderr,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level="INFO",
    colorize=True
)

# 文件输出
logger.add(
    "logs/data_closing_{time:YYYY-MM-DD}.log",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}",
    level="DEBUG",
    rotation="1 day",
    retention="30 days",
    compression="zip",
    encoding="utf-8"
)

# 错误日志
logger.add(
    "logs/error_{time:YYYY-MM-DD}.log",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}",
    level="ERROR",
    rotation="1 day",
    retention="7 days",
    compression="zip"
)
```

### 日志使用规范

```python
from loguru import logger

class VideoProcessor:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        logger.info(f"初始化视频处理器: {config.get('name', 'unknown')}")

    def process_video(self, video_path: str):
        logger.info(f"开始处理视频: {video_path}")

        try:
            # 处理逻辑
            result = self._process(video_path)
            logger.info(f"视频处理完成: {video_path}, 结果: {result}")
            return result

        except FileNotFoundError:
            logger.error(f"视频文件不存在: {video_path}")
            raise
        except Exception as e:
            logger.error(f"视频处理失败: {video_path}, 错误: {e}")
            raise
```

## 错误处理

### 异常类型定义

```python
class DataClosingError(Exception):
    """数据闭环基础异常类"""
    pass

class VideoProcessingError(DataClosingError):
    """视频处理异常"""
    pass

class ConfigurationError(DataClosingError):
    """配置错误异常"""
    pass

class GPUError(DataClosingError):
    """GPU相关异常"""
    pass
```

### 错误处理模式

```python
def robust_video_processing(video_path: str, config: Dict[str, Any]):
    """健壮的视频处理函数"""
    try:
        # 验证输入
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        # 处理视频
        processor = VideoProcessor(config)
        result = processor.process_video(video_path)

        return result

    except FileNotFoundError as e:
        logger.error(f"文件不存在: {e}")
        raise VideoProcessingError(f"无法找到视频文件: {video_path}") from e

    except ValueError as e:
        logger.error(f"参数错误: {e}")
        raise ConfigurationError(f"配置参数无效: {e}") from e

    except RuntimeError as e:
        if "CUDA" in str(e):
            logger.error(f"GPU错误: {e}")
            raise GPUError(f"GPU处理失败: {e}") from e
        else:
            logger.error(f"运行时错误: {e}")
            raise VideoProcessingError(f"视频处理失败: {e}") from e

    except Exception as e:
        logger.error(f"未知错误: {e}")
        raise DataClosingError(f"处理过程中发生未知错误: {e}") from e
```

## 性能优化

### 内存管理

```python
import gc
import psutil
from typing import Generator

def memory_monitor():
    """内存监控装饰器"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            process = psutil.Process()
            memory_before = process.memory_info().rss / 1024 / 1024  # MB

            result = func(*args, **kwargs)

            memory_after = process.memory_info().rss / 1024 / 1024  # MB
            memory_diff = memory_after - memory_before

            logger.info(f"{func.__name__} 内存使用: {memory_before:.2f}MB -> {memory_after:.2f}MB (变化: {memory_diff:+.2f}MB)")

            return result
        return wrapper
    return decorator

def process_video_stream(video_path: str) -> Generator[np.ndarray, None, None]:
    """流式处理视频，避免内存溢出"""
    for frame in video_utils.frame_generator(video_path):
        processed_frame = process_frame(frame)
        yield processed_frame

        # 及时清理
        del frame
        del processed_frame

        # 强制垃圾回收
        if gc.collect() > 0:
            logger.debug("执行垃圾回收")
```

### GPU 优化

```python
import torch

def optimize_gpu_usage():
    """优化GPU使用"""
    if torch.cuda.is_available():
        # 设置内存分配策略
        torch.cuda.set_per_process_memory_fraction(0.8)

        # 启用内存缓存
        torch.backends.cudnn.benchmark = True

        # 设置确定性计算（调试时使用）
        # torch.backends.cudnn.deterministic = True

        logger.info(f"GPU优化完成: {torch.cuda.get_device_name()}")

def monitor_gpu_memory():
    """监控GPU内存"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        cached = torch.cuda.memory_reserved() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3

        logger.info(f"GPU内存: {allocated:.2f}GB / {cached:.2f}GB / {total:.2f}GB")

        # 清理缓存
        if cached > total * 0.8:
            torch.cuda.empty_cache()
            logger.warning("GPU内存使用过高，已清理缓存")
```

## 测试规范

### 测试结构

```
tests/
├── conftest.py           # 测试配置
├── filters/              # 过滤器测试
│   ├── test_aeb_filter.py
│   └── test_quality_filter.py
├── extractor/            # 提取器测试
├── loader/               # 加载器测试
├── integration/          # 集成测试
└── utils/                # 工具测试
```

### 测试配置

```python
# tests/conftest.py
import pytest
import numpy as np
from typing import Dict, Any

@pytest.fixture
def sample_video_data():
    """创建测试视频数据"""
    return {
        "frames": [np.random.rand(480, 640, 3) for _ in range(30)],
        "metadata": {
            "duration": 1.0,
            "fps": 30,
            "resolution": [640, 480],
            "format": "mp4"
        }
    }

@pytest.fixture
def sample_config():
    """创建测试配置"""
    return {
        "confidence_threshold": 0.5,
        "min_duration": 1.0,
        "batch_size": 1
    }

@pytest.fixture
def mock_gpu():
    """模拟GPU环境"""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("GPU不可用")
    return torch.device("cuda")
```

### 测试编写

```python
# tests/filters/test_aeb_filter.py
import pytest
import numpy as np
from data_closing.filters.aeb import AEBSceneFilter

class TestAEBSceneFilter:
    def test_initialization(self, sample_config):
        """测试初始化"""
        filter_instance = AEBSceneFilter(**sample_config)
        assert filter_instance.confidence_threshold == 0.5
        assert filter_instance.min_duration == 1.0

    @pytest.mark.parametrize("confidence,expected", [
        (0.8, True),
        (0.3, False),
        (0.5, True),
    ])
    def test_confidence_filtering(self, sample_config, sample_video_data, confidence, expected):
        """测试置信度过滤"""
        sample_config["confidence_threshold"] = confidence
        filter_instance = AEBSceneFilter(**sample_config)

        result = filter_instance.apply(sample_video_data)
        assert result["aeb_scene"]["passed"] == expected

    def test_empty_frames(self, sample_config):
        """测试空帧处理"""
        filter_instance = AEBSceneFilter(**sample_config)
        data = {"frames": [], "metadata": {}}

        result = filter_instance.apply(data)
        assert result["aeb_scene"]["passed"] == False
        assert result["aeb_scene"]["frame_count"] == 0

    @pytest.mark.slow
    def test_large_video(self, sample_config):
        """测试大视频处理（标记为慢速测试）"""
        # 创建大视频数据
        large_data = {
            "frames": [np.random.rand(1080, 1920, 3) for _ in range(300)],
            "metadata": {"duration": 10.0, "fps": 30}
        }

        filter_instance = AEBSceneFilter(**sample_config)
        result = filter_instance.apply(large_data)

        assert "aeb_scene" in result
        assert "passed" in result["aeb_scene"]
```

## 代码质量检查

### 预提交配置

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

  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v4.4.0
    hooks:
      - id: trailing-whitespace
      - id: end-of-file-fixer
      - id: check-yaml
      - id: check-added-large-files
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
    --cov-exclude=tests/*
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
markers =
    slow: marks tests as slow (deselect with '-m "not slow"')
    integration: marks tests as integration tests
    gpu: marks tests that require GPU
```

## 文档规范

### 文档结构

```
docs/
├── README.md              # 项目说明
├── installation.md        # 安装指南
├── quickstart.md          # 快速开始
├── api.md                 # API文档
├── configuration.md       # 配置说明
├── development.md         # 开发指南
├── testing.md             # 测试指南
├── deployment.md          # 部署指南
└── troubleshooting.md     # 故障排除
```

### 文档编写规范

````markdown
# 标题使用层级结构

## 二级标题

### 三级标题

# 代码块使用语法高亮

```python
def example_function():
    """示例函数"""
    return "Hello, World!"
```
````

# 使用表格

| 参数       | 类型 | 说明         |
| ---------- | ---- | ------------ |
| video_path | str  | 视频文件路径 |
| config     | Dict | 配置参数     |

# 使用链接

[安装指南](installation.md)
[API 文档](api.md)

````

## 部署规范

### Docker 配置
```dockerfile
# Dockerfile
FROM python:3.9-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    libopencv-dev \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# 复制依赖文件
COPY requirements.txt .

# 安装Python依赖
RUN pip install --no-cache-dir -r requirements.txt

# 复制源代码
COPY . .

# 安装项目
RUN pip install -e .

# 设置环境变量
ENV PYTHONPATH=/app
ENV CUDA_VISIBLE_DEVICES=0

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["python", "main.py", "--config", "config/demo.yaml"]
````

### 环境配置

```bash
# docker-compose.yml
version: '3.8'

services:
  data-closing:
    build: .
    volumes:
      - ./data:/app/data
      - ./output:/app/output
      - ./logs:/app/logs
    environment:
      - CUDA_VISIBLE_DEVICES=0
      - LOG_LEVEL=INFO
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

## 监控和调试

### 性能监控

```python
import time
import psutil
from functools import wraps

def performance_monitor(func):
    """性能监控装饰器"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        start_memory = psutil.Process().memory_info().rss / 1024 / 1024

        result = func(*args, **kwargs)

        end_time = time.time()
        end_memory = psutil.Process().memory_info().rss / 1024 / 1024

        execution_time = end_time - start_time
        memory_usage = end_memory - start_memory

        logger.info(f"{func.__name__} 执行时间: {execution_time:.2f}秒, 内存变化: {memory_usage:+.2f}MB")

        return result
    return wrapper
```

### 调试工具

```python
import pdb
import traceback
from loguru import logger

def debug_wrapper(func):
    """调试包装器"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.error(f"函数 {func.__name__} 执行失败: {e}")
            logger.error(f"错误堆栈: {traceback.format_exc()}")

            # 在调试模式下进入pdb
            if os.getenv("DEBUG", "false").lower() == "true":
                pdb.set_trace()

            raise
    return wrapper
```

## 最佳实践总结

### 开发流程

1. **环境准备**: 配置开发环境，安装依赖
2. **功能开发**: 遵循编码规范，编写代码
3. **测试验证**: 编写单元测试，确保功能正确
4. **代码审查**: 提交代码审查，获取反馈
5. **集成测试**: 运行集成测试，验证整体功能
6. **文档更新**: 更新相关文档
7. **部署发布**: 部署到测试/生产环境

### 质量保证

- 使用类型注解提高代码可读性
- 编写完整的文档字符串
- 实现全面的错误处理
- 添加详细的日志记录
- 编写充分的测试用例
- 使用代码质量检查工具

### 性能优化

- 合理使用内存，避免内存泄漏
- 优化 GPU 使用，监控 GPU 内存
- 使用多进程处理大量数据
- 实现流式处理，避免一次性加载
- 监控系统资源使用情况
