import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Data Closing CLI")
    parser.add_argument(
        "--config", "-c", type=str, required=True, help="Path to the configuration file"
    )
    parser.add_argument(
        "--workers", "-w", type=int, help="Number of workers (覆盖配置文件中的设置)"
    )
    args = parser.parse_args()
    return args
