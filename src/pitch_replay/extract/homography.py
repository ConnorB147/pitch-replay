"""Robust image-to-pitch homographies with pixel-domain RANSAC."""
from dataclasses import dataclass
import cv2
import numpy as np


class CalibrationError(ValueError):
    """Landmarks cannot determine a trustworthy planar camera mapping."""


@dataclass(frozen=True)
class HomographyFit:
    H: np.ndarray
    n_inliers: int
    residual_m: float


def project(H: np.ndarray, image_pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(image_pts, dtype=np.float64).reshape(-1,2)
    q = np.column_stack((pts, np.ones(len(pts)))) @ H.T
    with np.errstate(divide='ignore', invalid='ignore'):
        return q[:,:2] / q[:,2:]


def unproject(H: np.ndarray, pitch_pts: np.ndarray) -> np.ndarray:
    return project(np.linalg.inv(H), pitch_pts)


def fit_homography(image_pts, pitch_pts, ransac_px: float = 6.0) -> HomographyFit:
    a,b = np.asarray(image_pts,dtype=np.float64), np.asarray(pitch_pts,dtype=np.float64)
    if len(a) < 4 or len(b) < 4:
        raise CalibrationError('at least four landmarks required')
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2 or not np.isfinite([a,b]).all():
        raise CalibrationError('landmarks must be matching finite N x 2 arrays')
    if any(np.linalg.matrix_rank(p-p.mean(axis=0)) < 2 for p in (a,b)):
        raise CalibrationError('collinear landmarks')
    # Fit pitch -> pixels so the RANSAC threshold actually has pixel units.
    inverse, mask = cv2.findHomography(b,a,cv2.RANSAC,ransac_px)
    if inverse is None or mask is None or mask.sum() < 4:
        raise CalibrationError('degenerate homography')
    try:
        H = np.linalg.inv(inverse)
        if not np.isfinite(H).all() or abs(H[2,2]) < 1e-12:
            raise np.linalg.LinAlgError()
        H /= H[2,2]
    except np.linalg.LinAlgError as exc:
        raise CalibrationError('degenerate homography') from exc
    err = np.linalg.norm(project(H,a)-b,axis=1)[mask.ravel().astype(bool)]
    if not np.isfinite(err).all():
        raise CalibrationError('degenerate homography projection')
    return HomographyFit(H,int(mask.sum()),float(np.median(err)))
