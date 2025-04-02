import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Data Closing CLI")
    parser.add_argument(
        "--config", "-c", type=str, required=True, help="Path to the configuration file"
    )
    parser.add_argument(
        "--workers", "-w", type=int, default=4, help="Number of workers"
    )
    args = parser.parse_args()
    return args
