import numpy as np
import pytest

from pitch_replay.extract.detect import DET_COLUMNS, RFDetrDetector


def test_only_the_sizes_under_the_apache_licence():
    with pytest.raises(ValueError, match="nano.*small.*medium.*large"):
        RFDetrDetector("xlarge")


def test_keeps_people_and_balls_above_their_own_thresholds_and_pads_the_last_batch():
    import supervision as sv

    class Model:
        def predict(self, pictures, threshold):
            assert len(pictures) == 2 and threshold == 0.05
            assert all(p[0, 0].tolist() == [3, 2, 1] for p in pictures)  # RGB
            return [sv.Detections(xyxy=np.array([[1, 1, 4, 5]] * 5, float),
                                  confidence=np.array([0.4, 0.1, 0.06, 0.04, 0.9]),
                                  class_id=np.array([1, 1, 37, 37, 3]))] * 2

    detector = RFDetrDetector(device="cpu", batch=2)
    detector._model = Model()
    found = detector.detect([(f, np.full((8, 8, 3), [1, 2, 3], np.uint8)) for f in (4, 5, 9)])
    assert found.frame.tolist() == [4, 4, 5, 5, 9, 9] and found.cls.tolist() == ["person", "ball"] * 3


@pytest.mark.models
def test_runs_on_a_frame():
    found = RFDetrDetector(device="cpu", batch=1).detect([(0, np.full((540, 960, 3), 90, np.uint8))])
    assert list(found) == DET_COLUMNS
