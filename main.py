import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from data_closing.core.cmd import parse_args
from data_closing.registry import build_runner
from data_closing.runner.abc_runner import ABCRunner
import yaml

if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    args = parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
        assert "runner" in config, "Runner is not defined in the config file"
    runner_cfg = config["runner"]

    runner: ABCRunner = build_runner(runner_cfg)
    runner.setup()
    runner.run()
