import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from dqn_lunar_lander.config import ConfigError, ConfigManager
from dqn_lunar_lander.config.checksum import checksums

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def configs(tmp_path):
    return shutil.copytree(ROOT / "configs", tmp_path / "source")


@pytest.mark.parametrize(
    "bad_yaml",
    [
        "gamma: [",
        "gamma: 1\ngamma: 2",
        "!!python/object/apply:builtins.print ['unexpected']",
        "[]",
        "",
        "learning_rate: hello",
        "{}",
        "gamma: .inf",
    ],
)
def test_invalid_yaml_has_filename(configs, bad_yaml):
    (configs / "dqn.yaml").write_text(bad_yaml)
    with pytest.raises(ConfigError, match="dqn.yaml"):
        ConfigManager.load(configs)


def test_missing_file(configs):
    (configs / "video.yaml").unlink()
    with pytest.raises(ConfigError, match="video.yaml"):
        ConfigManager.load(configs)


def test_round_trip_and_drift(configs, tmp_path):
    run = tmp_path / "experiment"
    settings = ConfigManager.load(configs)
    ConfigManager.save_snapshot(settings, run)
    assert len(list((run / "configs").glob("*.yaml"))) == 7
    assert len((run / "config_checksum.sha256").read_text().splitlines()) == 7
    restored = ConfigManager.restore(run, requested=settings)
    assert restored == settings
    seeds = restored.training.seed_map()
    assert seeds == settings.training.seed_map()
    assert len(set(seeds.values())) == 8
    assert seeds["validation"] != seeds["evaluation"]
    assert restored.training.epsilon_start == 1 and restored.evaluation.epsilon == 0
    with pytest.raises(ConfigError, match="already exists"):
        ConfigManager.save_snapshot(settings, run)
    path = configs / "reward.yaml"
    data = yaml.safe_load(path.read_text())
    data["success_bonus"] = 250
    path.write_text(yaml.safe_dump(data))
    changed = ConfigManager.load(configs)
    with pytest.raises(
        ConfigError, match="reward.success_bonus: expected 200.0, got 250.0"
    ):
        ConfigManager.restore(run, requested=changed)
    assert ConfigManager.restore(run) == settings


def test_legacy_six_file_snapshot_migrates_takeoff_settings(configs, tmp_path):
    settings = ConfigManager.load(configs)
    run = tmp_path / "legacy"
    ConfigManager.save_snapshot(settings, run)
    (run / "configs" / "extra_b.yaml").unlink()
    environment = yaml.safe_load(
        (run / "configs" / "environment.yaml").read_text(encoding="utf-8")
    )
    environment["takeoff_height_gain"] = 0.2
    environment["takeoff_consecutive_steps"] = 7
    (run / "configs" / "environment.yaml").write_text(
        yaml.safe_dump(environment),
        encoding="utf-8",
    )
    (run / "config_checksum.sha256").write_text(checksums(run), encoding="utf-8")

    restored = ConfigManager.restore(run)

    assert not restored.extra_b.enabled
    assert restored.extra_b.takeoff_height_gain == 0.2
    assert restored.extra_b.takeoff_consecutive_steps == 7


@pytest.mark.parametrize("damage", ["tamper", "delete", "checksum"])
def test_verify_before_loading(configs, tmp_path, damage):
    run = tmp_path / "run"
    ConfigManager.save_snapshot(ConfigManager.load(configs), run)
    if damage == "tamper":
        (run / "configs" / "training.yaml").write_text("bad: [")
    elif damage == "delete":
        (run / "configs" / "training.yaml").unlink()
    else:
        (run / "config_checksum.sha256").write_text("")
    with pytest.raises(ConfigError, match="checksum mismatch|cannot verify"):
        ConfigManager.restore(run)


def test_config_cli(configs, tmp_path):
    run = tmp_path / "run"
    settings = ConfigManager.load(configs)
    ConfigManager.save_snapshot(settings, run)
    cmd = [
        sys.executable,
        "-m",
        "dqn_lunar_lander.config",
        "--config-dir",
        str(configs),
        "--snapshot",
        str(run),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert (
        f"{settings.training.max_episodes} episodes / "
        f"{settings.training.max_minutes} minutes"
    ) in result.stdout
    (configs / "training.yaml").write_text("max_minutes: 0")
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert result.returncode == 2
    assert "training.yaml max_minutes" in result.stderr
