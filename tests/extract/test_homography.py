import numpy as np
import pytest
from pitch_replay.extract.homography import fit_homography, project, unproject, CalibrationError

P = np.array([[-50,-30],[0,-30],[50,-30],[-50,0],[0,0],[50,0],[-50,30],[50,30]], np.float32)
H = np.array([[.13,.02,-60],[.01,.19,-40],[.00002,.0003,1.]])

def test_fit_recovers_known_homography():
    im = unproject(H, P) + np.random.default_rng(3).normal(0,.5,P.shape)
    fit = fit_homography(im, P)
    assert np.max(np.linalg.norm(project(fit.H, unproject(H,P))-P,axis=1)) < .3

def test_fit_rejects_outlier():
    im = unproject(H,P); im[0] += 80
    f = fit_homography(im,P)
    assert f.n_inliers == 7
    assert np.max(np.linalg.norm(project(f.H, unproject(H,P))-P,axis=1)) < .5

def test_fewer_than_four_points_raises():
    with pytest.raises(CalibrationError,match='four'): fit_homography(P[:3],P[:3])

def test_collinear_points_raise():
    with pytest.raises(CalibrationError,match='collinear'): fit_homography([[0,0],[1,1],[2,2],[3,3]],P[:4])

def test_project_unproject_round_trip():
    np.testing.assert_allclose(project(H,unproject(H,P)),P,atol=1e-4)
