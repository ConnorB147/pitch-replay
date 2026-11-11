"""Assisted calibration and bidirectional grass-feature camera propagation."""
from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Protocol
import cv2
import numpy as np
from ..tracking import Segment
from .video import VideoReader
from .homography import CalibrationError, fit_homography, project, unproject
from .pitch_model import landmarks


@dataclass
class Keyframe:
    frame: int
    points: dict[str, tuple[float, float]]


@dataclass
class Calibration:
    video: str
    fps: float
    pitch_length: float
    pitch_width: float
    keyframes: list[Keyframe]


def save_calibration(c: Calibration, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'format_version': 1, **asdict(c)}, indent=2) + '\n')


def load_calibration(path: Path) -> Calibration:
    try:
        data = json.loads(Path(path).read_text())
        if data.pop('format_version') != 1:
            raise ValueError('unsupported format_version')
        data['keyframes'] = [Keyframe(k['frame'], {n: tuple(p) for n,p in k['points'].items()})
                             for k in data['keyframes']]
        c = Calibration(**data)
        # Incomplete click sessions are valid files; extraction validates their fits.
        table = landmarks(c.pitch_length,c.pitch_width)
        for k in c.keyframes:
            for name, point in k.points.items():
                if name not in table or np.asarray(point).shape != (2,) or not np.isfinite(point).all():
                    raise CalibrationError(f'keyframe {k.frame}: invalid landmark {name}')
        return c
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise CalibrationError(f'Invalid calibration {path}: {exc}') from exc


def validate_calibration(c):
    if not np.isfinite(c.fps) or c.fps <= 0:
        raise CalibrationError('calibration fps must be positive')
    table = landmarks(c.pitch_length, c.pitch_width)
    if not c.keyframes:
        raise CalibrationError('calibration has no keyframes')
    fitted = {}
    for k in c.keyframes:
        try:
            if not isinstance(k.frame, int) or k.frame < 0 or k.frame in fitted:
                raise CalibrationError('frame must be a unique nonnegative integer')
            unknown = set(k.points) - table.keys()
            if unknown:
                raise CalibrationError('unknown landmark: ' + ', '.join(sorted(unknown)))
            fitted[k.frame] = fit_homography(list(k.points.values()),[table[n] for n in k.points])
        except (ValueError, TypeError) as exc:
            raise CalibrationError(f'keyframe {k.frame}: {exc}') from exc
    return fitted


@dataclass
class FrameMapping:
    H: np.ndarray | None
    error_m: float
    usable: bool
    segment_id: int | None = None


class PitchMapper(Protocol):
    def map_frames(self, reader: VideoReader, segments: list[Segment]) -> list[FrameMapping]: ...


def pitch_grid(length=105., width=68.):
    return np.array([(x,y) for x in np.linspace(-length*.45,length*.45,6)
                     for y in np.linspace(-width*.45,width*.45,4)], np.float32)


def grass_mask(image):
    hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv,np.array([25,35,25]),np.array([95,255,255]))


def camera_motion(previous, current, boxes=None):
    """Pixels in previous -> pixels in current; None if tracking is untrustworthy."""
    scale = min(1., 960/previous.shape[1])
    a = cv2.resize(previous,None,fx=scale,fy=scale) if scale != 1 else previous
    b = cv2.resize(current,(a.shape[1],a.shape[0]))
    mask = grass_mask(a)
    # Include line edges embedded in the grass while excluding stands/graphics.
    mask = cv2.dilate(mask,np.ones((9,9),np.uint8))
    if boxes is not None:
        for box in boxes:
            x1,y1,x2,y2 = (np.asarray(box)*scale).astype(int)
            cv2.rectangle(mask,(max(0,x1-4),max(0,y1-4)),(x2+4,y2+4),0,-1)
    ga,gb = cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
    pts = cv2.goodFeaturesToTrack(ga,800,.005,7,mask=mask)
    if pts is None or len(pts) < 8: return None
    nxt,ok,_ = cv2.calcOpticalFlowPyrLK(ga,gb,pts,None,winSize=(25,25),maxLevel=3)
    if nxt is None: return None
    back,ok2,_ = cv2.calcOpticalFlowPyrLK(gb,ga,nxt,None,winSize=(25,25),maxLevel=3)
    if back is None: return None
    good = ok.ravel().astype(bool) & ok2.ravel().astype(bool) & (np.linalg.norm(back-pts,axis=2).ravel()<1.5)
    if good.sum()<8: return None
    A,inliers = cv2.findHomography(pts[good]/scale,nxt[good]/scale,cv2.RANSAC,3/scale)
    if A is None or inliers.sum()<8 or not np.isfinite(A).all() or abs(np.linalg.det(A))<1e-9: return None
    return A/A[2,2]


class KeyframeFlowMapper:
    def __init__(self, calibration: Calibration, max_gap_s: float = 8.0,
                 max_extrapolate_s: float = 3.0, max_error_m: float = 3.0):
        self.calibration = calibration
        self.max_gap_s, self.max_extrapolate_s, self.max_error_m = max_gap_s,max_extrapolate_s,max_error_m
        self._fits = validate_calibration(calibration)
        self.boxes = None  # pipeline may supply people boxes for the feature mask

    def map_frames(self, reader: VideoReader, segments: list[Segment]) -> list[FrameMapping]:
        n,fps = reader.info.n_frames, reader.info.fps
        if not np.isclose(fps,self.calibration.fps,rtol=.001):
            raise CalibrationError('calibration fps does not match video')
        result = [FrameMapping(None,float('inf'),False) for _ in range(n)]
        grid = pitch_grid(self.calibration.pitch_length,self.calibration.pitch_width)
        for sid,s in enumerate(segments):
            anchors = sorted(f for f in self._fits if s.start_frame<=f<=s.end_frame)
            if not s.usable or not anchors: continue
            motion = {}
            previous = reader.read(s.start_frame)
            for f in range(s.start_frame+1,s.end_frame+1):
                current = reader.read(f)
                boxes = None if self.boxes is None else self.boxes.loc[self.boxes.frame.eq(f-1),['x1','y1','x2','y2']].to_numpy()
                motion[f] = camera_motion(previous,current,boxes)
                previous = current
            for f in range(s.start_frame,s.end_frame+1):
                if f in self._fits:
                    fit = self._fits[f]
                    result[f] = FrameMapping(fit.H,fit.residual_m,True,sid)
                    continue
                left = max((k for k in anchors if k<f),default=None)
                right = min((k for k in anchors if k>f),default=None)
                if left is not None and right is not None and (right-left)/fps>self.max_gap_s: continue
                if (left is None or right is None) and min(abs(f-k) for k in anchors)/fps>self.max_extrapolate_s: continue
                candidates = []
                for anchor in (left,right):
                    if anchor is None: continue
                    H = self._fits[anchor].H.copy()
                    valid = True
                    for edge in (range(anchor+1,f+1) if anchor<f else range(anchor,f,-1)):
                        A = motion[edge]
                        if A is None:
                            valid = False; break
                        H = H @ (np.linalg.inv(A) if anchor<f else A)
                    if valid: candidates.append(H/H[2,2])
                # Between anchors, both chains are required to estimate uncertainty.
                if len(candidates) != (2 if left is not None and right is not None else 1): continue
                if len(candidates)==1:
                    result[f] = FrameMapping(candidates[0],0.,True,sid)
                else:
                    a,b = candidates
                    error = float(np.median(np.linalg.norm(project(b,unproject(a,grid))-grid,axis=1)))
                    if not np.isfinite(error) or error>self.max_error_m: continue
                    t = (f-left)/(right-left)
                    pixels = (1-t)*unproject(a,grid)+t*unproject(b,grid)
                    try:
                        fit = fit_homography(pixels,grid)
                        result[f] = FrameMapping(fit.H,error,True,sid)
                    except CalibrationError: pass
        return result
