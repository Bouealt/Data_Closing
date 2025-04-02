from unittest import runner
from data_closing.core.cmd import parse_args
from data_closing import build_runner
import yaml

if __name__ == "__main__":
    args = parse_args()
    print(args)
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    runner = build_runner(config, {"workers": args.workers})
    print(runner)
