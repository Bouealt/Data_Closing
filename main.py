import sys
import signal
import atexit
import yaml
from data_closing.runner.abc_runner import ABCRunner
from data_closing.registry import build_runner
from data_closing.core.cmd import parse_args
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def cleanup_resources():
    """程序退出时的资源清理函数"""
    import gc
    import torch

    # 触发垃圾回收
    gc.collect()

    # 清理 GPU 缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("Resources cleaned up successfully.")


def signal_handler(signum, frame):
    """信号处理器，确保程序被中断时也能清理资源"""
    print(f"\nReceived signal {signum}, cleaning up resources...")
    cleanup_resources()
    sys.exit(0)


if __name__ == "__main__":
    import multiprocessing as mp

    # 设置多进程启动方法
    mp.set_start_method("spawn", force=True)

    # 注册清理函数
    atexit.register(cleanup_resources)

    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    args = parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
        assert "runner" in config, "Runner is not defined in the config file"
    runner_cfg = config["runner"]

    runner: ABCRunner = build_runner(runner_cfg)
    try:
        runner.setup()
        runner.run()
    finally:
        # 确保 runner 资源被清理
        if hasattr(runner, 'cleanup'):
            runner.cleanup()
