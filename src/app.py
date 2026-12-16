"""Command-line entry point for the LunarLander experiments."""

import argparse
from pathlib import Path

from dqn_lunar_lander.config.logging import run_logged

ROOT = Path(__file__).resolve().parents[1]

COMMANDS = {
    "config": ("config", "Validate the YAML configuration"),
    "environment": ("env.check", "Check the wrapped environment"),
    "watch": ("viewer", "Watch live checkpoint previews"),
    "start": ("training", "Train with Live Viewer and TensorBoard"),
    "train": ("training", "Train or resume a DQN agent"),
    "evaluate": ("evaluation", "Evaluate a frozen checkpoint"),
    "analyze": ("behavior", "Inspect landing positions and target sensitivity"),
    "tensorboard": ("tensorboard.main", "Compare all runs under experiments/"),
    "report": ("reporting", "Verify results and export reports"),
    "record": ("evaluation.record", "Record additional demonstration clips"),
}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        description="DQN LunarLander experiments. Paths are relative to the project root.",
        epilog="Use COMMAND --help for task options.",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    for name, (_, description) in COMMANDS.items():
        commands.add_parser(name, help=description, add_help=False)

    if not argv:
        parser.print_help()
        return 0

    command = parser.parse_args(argv[:1]).command
    module, _ = COMMANDS[command]
    if command == "tensorboard":
        args = ["-m", module, "--logdir", "experiments"]
    else:
        args = ["-m", f"dqn_lunar_lander.{module}"]
    if command == "start":
        args.append("--monitor")
    return run_logged(command, [*args, *argv[1:]], Path("logs"), cwd=ROOT)
