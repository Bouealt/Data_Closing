import sys
import signal
import atexit
import yaml
from data_closing.runner.abc_runner import ABCRunner
from data_closing.registry import build_runner
from data_closing.core.cmd import parse_args
import os
from loguru import logger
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

    # 覆写 worker 参数并打印日志 - 只有明确指定命令行参数时才覆盖配置文件
    if args.workers is not None:
        old_workers = runner_cfg.get("workers", None)
        runner_cfg["workers"] = args.workers
        logger.info(
            f"[参数覆盖] 使用命令行参数 -w/--workers 覆盖配置文件中的 workers 字段: {old_workers} -> {args.workers}")
    else:
        if runner_cfg.get("workers", None) is None:
            runner_cfg["workers"] = 1  # 确保 runner_cfg 中有 workers 字段
            logger.info(f"[配置使用] 配置文件中未指定 workers 字段，使用默认值: {runner_cfg['workers']}")

    runner: ABCRunner = build_runner(runner_cfg)
    try:
        runner.setup()
        runner.run()
    finally:
        # 确保 runner 资源被清理
        if hasattr(runner, 'cleanup'):
            runner.cleanup()
