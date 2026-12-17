import cv2
import numpy as np
import pytest

from pitch_replay.extract.video import VideoReader


@pytest.fixture
def video(tmp_path):
    """20 lossless grey frames, each 10 brighter than the last."""
    path = tmp_path / "grey.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 10, (64, 48))
    for frame in range(20):
        writer.write(np.full((48, 64, 3), 10 * frame, np.uint8))
    writer.release()
    return path


def shown(image):
    return round(image.mean() / 10)


def test_window_and_details(video):
    with VideoReader(video, 0.3, 1.2) as reader:
        assert (reader.info.fps, reader.info.n_frames, reader.info.width, reader.info.height) == (10, 9, 64, 48)
        assert [(f, shown(image)) for f, image in reader] == [(f, f + 3) for f in range(9)]


def test_any_frame_in_any_order(video):
    with VideoReader(video) as reader:
        assert [shown(reader.read(f)) for f in (7, 2, 7)] == [7, 2, 7]
        assert [(f, shown(image)) for f, image in reader.frames([1, 2, 6, 15, 4])] == [(f, f) for f in (1, 2, 6, 15, 4)]
        with pytest.raises(IndexError):
            reader.read(20)
