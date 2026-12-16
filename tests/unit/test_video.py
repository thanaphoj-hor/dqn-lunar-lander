import numpy as np

from dqn_lunar_lander.evaluation.video import VideoRecorder, validate_video


def test_video_recorder_writes_decodable_720p_h264(tmp_path):
    destination = tmp_path / "episode.mp4"
    frame = np.full((120, 160, 3), 180, dtype=np.uint8)
    with VideoRecorder(destination, fps=5) as recorder:
        for index in range(3):
            recorder.add_frame(
                frame,
                episode_id=f"ep-{index}",
                target_side="left",
                cumulative_reward=float(index),
                outcome="in progress",
            )

    validation = validate_video(destination)
    assert validation.valid
    assert validation.frames == 3
    assert (validation.width, validation.height) == (1280, 720)
    assert validation.fps == 5
    assert validation.codec == "h264"
