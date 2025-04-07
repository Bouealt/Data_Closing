from unittest import runner
from data_closing.core.cmd import parse_args
from data_closing import SimpleRunner
import yaml

if __name__ == "__main__":
    args = parse_args()
    print(args)
    runner = SimpleRunner(config_path=args.config)
    print(runner)
    result = runner.run()
