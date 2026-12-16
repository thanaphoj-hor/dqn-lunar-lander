import argparse
from pathlib import Path

from dqn_lunar_lander.reporting import generate_report
from dqn_lunar_lander.training import RunDirectory


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify and report a baseline run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    arguments = parser.parse_args()
    result = generate_report(RunDirectory.open_existing(arguments.run_dir))
    print(f"Verified reports: {result.report_directory}")


if __name__ == "__main__":
    main()
