import json

import pytest
from gymnasium.envs.box2d.lunar_lander import heuristic

from dqn_lunar_lander.agent import DQNAgent
from dqn_lunar_lander.behavior import analyze, summarize
from dqn_lunar_lander.config import ConfigManager, ProjectConfig
from dqn_lunar_lander.env import EnvironmentFactory, EpisodeCase, TargetSide
from dqn_lunar_lander.training import RunDirectory
from dqn_lunar_lander.training.checkpoint import save_checkpoint
from dqn_lunar_lander.training.schedules import write_episode_schedule


@pytest.mark.parametrize("seed,expected", [(80100, 321), (80101, -45)])
def test_configured_reward_through_wrapper_stack(seed, expected):
    raw = ConfigManager.load().model_dump()
    raw["reward"].update(success_bonus=321.0, wrong_zone_adjustment=-45.0)
    env = EnvironmentFactory(ProjectConfig.model_validate(raw)).create("test")
    try:
        case = EpisodeCase("reward", TargetSide.LEFT, seed)
        obs, _ = env.reset(options={"episode_case": case})
        while True:
            state = obs[:8].copy()
            state[0] -= obs[8]
            obs, reward, done, timeout, info = env.step(heuristic(env, state))
            if done or timeout:
                assert info["landing_adjustment"] == expected
                assert reward == pytest.approx(info["base_reward"] + expected)
                break
            assert info["landing_adjustment"] == 0
    finally:
        env.close()


def test_behavior_report(tmp_path):
    config = ConfigManager.load()
    run = RunDirectory.create(config, root=tmp_path, run_id="audit")
    logs = run.path / "logs"
    source = logs / "episodes.csv"
    source.write_text(
        "target_side,final_x,outcome,safe_landing,target_success,crash\n"
        "left,-0.45,safe_left,True,True,False\n"
        "left,0.15,safe_right,True,False,False\n"
        "left,0,safe_outside,True,False,False\n"
        "left,-0.7,safe_outside,True,False,False\n"
        "right,0,other_failure,False,False,True\n"
    )
    report = json.loads(analyze(run.path, 0).read_text())
    left = report["training"]["left"]
    assert all(left[key] == 1 for key in ("correct", "opposite", "gap", "outer"))
    assert left["target_rate"] == 0.25
    assert report["training"]["right"]["safe_mean_x"] is None

    write_episode_schedule(
        logs / "evaluation_schedule.csv",
        (EpisodeCase("official", TargetSide.LEFT, 80100),),
    )
    (logs / "validation_schedule.json").write_text('[{"reset_seed":80101}]')
    agent = DQNAgent(
        config.dqn,
        config.training,
        observation_dim=9,
        action_count=4,
        seed=1,
        exploration_seed=2,
    )
    save_checkpoint(
        run.path / "checkpoints/best.pt",
        {
            "schema_version": 1,
            "run_id": run.run_id,
            "config_checksum": (run.path / "config_checksum.sha256").read_text(),
            "agent": agent.state_dict(),
        },
    )
    probe = json.loads(analyze(run.path, 1).read_text())["probe"]
    assert probe["pairs"][0]["seed"] == 80102
    assert 0 <= probe["action_flip_rate"] <= 1
    assert probe["mean_abs_q_delta"] >= 0
    assert not (run.path / "evaluation/results.csv").exists()
    with pytest.raises(ValueError, match="inconsistent"):
        summarize(
            [
                {
                    "target_side": "left",
                    "final_x": 0,
                    "safe_landing": True,
                    "outcome": "safe_left",
                    "target_success": True,
                    "crash": False,
                }
            ],
            config.environment,
        )
