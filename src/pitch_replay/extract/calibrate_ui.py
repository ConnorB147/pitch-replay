"""Pygame click tool; all editing state is usable without a display."""
from copy import deepcopy
from pathlib import Path
import os
import cv2
import numpy as np
from .video import VideoInfo, VideoReader
from .pitch_model import LANDMARKS, landmarks
from .calibration import Calibration, Keyframe, load_calibration, save_calibration, camera_motion
from .homography import CalibrationError, fit_homography, unproject, project


class CalibrationSession:
    def __init__(self, info: VideoInfo, every_s: float = 4.0, existing: Calibration | None = None):
        if not np.isfinite(every_s) or every_s <= 0: raise ValueError('every_s must be positive')
        self.info = info
        self.calibration = deepcopy(existing) if existing else Calibration(str(info.path.resolve()),info.fps,105.,68.,[])
        step = max(1,round(every_s*info.fps))
        frames = sorted(set(range(0,info.n_frames,step)) | ({info.n_frames-1} if info.n_frames else set()))
        if not existing: self.calibration.keyframes = [Keyframe(f,{}) for f in frames]
        self.keyframe_frames = sorted(k.frame for k in self.calibration.keyframes)
        self.calibration.keyframes.sort(key=lambda k:k.frame)
        self.current = 0
        self.active_landmark = next(iter(LANDMARKS))

    def select_landmark(self, name: str) -> None:
        if name not in LANDMARKS: raise ValueError(f'unknown landmark: {name}')
        self.active_landmark = name

    def place(self, px: float, py: float) -> None:
        if not self.keyframe_frames or self.active_landmark is None: return
        if not np.isfinite([px,py]).all(): raise ValueError('pixel position must be finite')
        points = self.calibration.keyframes[self.current].points
        points[self.active_landmark] = (float(px),float(py))
        names = list(LANDMARKS)
        start = names.index(self.active_landmark)+1
        self.active_landmark = next((n for n in names[start:]+names[:start] if n not in points),self.active_landmark)

    def remove(self, name: str) -> None:
        if self.keyframe_frames: self.calibration.keyframes[self.current].points.pop(name,None)
        self.active_landmark = name

    def next_keyframe(self) -> None:
        self.current = min(self.current+1,max(0,len(self.keyframe_frames)-1))

    def prev_keyframe(self) -> None:
        self.current = max(0,self.current-1)

    def add_keyframe(self, frame: int) -> None:
        if not 0<=frame<self.info.n_frames: raise ValueError('keyframe outside video')
        if frame not in self.keyframe_frames:
            self.calibration.keyframes.append(Keyframe(frame,{}))
            self.calibration.keyframes.sort(key=lambda k:k.frame)
            self.keyframe_frames = [k.frame for k in self.calibration.keyframes]
        self.current = self.keyframe_frames.index(frame)

    def remove_keyframe(self, frame: int) -> None:
        if frame not in self.keyframe_frames or len(self.keyframe_frames)<=1: return
        self.calibration.keyframes = [k for k in self.calibration.keyframes if k.frame!=frame]
        self.keyframe_frames = [k.frame for k in self.calibration.keyframes]
        self.current = min(self.current,len(self.keyframe_frames)-1)

    def place_on_frame(self, frame: int, px: float, py: float) -> None:
        # A preview click explicitly becomes an edit of the displayed frame.
        self.add_keyframe(frame)
        self.place(px,py)

    def remove_on_frame(self, frame: int, name: str) -> None:
        if self.keyframe_frames and frame==self.keyframe_frames[self.current]: self.remove(name)

    def status(self) -> dict:
        result = {}
        table = landmarks(self.calibration.pitch_length,self.calibration.pitch_width)
        for k in self.calibration.keyframes:
            try:
                fit = fit_homography(list(k.points.values()),[table[n] for n in k.points])
                result[k.frame] = {'n_points':len(k.points),'residual_m':fit.residual_m,'error':None}
            except (CalibrationError,KeyError) as exc:
                result[k.frame] = {'n_points':len(k.points),'residual_m':None,'error':str(exc)}
        return result

    def to_calibration(self) -> Calibration:
        return deepcopy(self.calibration)


def template_lines(length=105.,width=68.):
    lines = [[(-length/2,-width/2),(length/2,-width/2),(length/2,width/2),(-length/2,width/2),(-length/2,-width/2)],
             [(0,-width/2),(0,width/2)]]
    angles = np.linspace(0,2*np.pi,100)
    lines.append(np.column_stack((9.15*np.cos(angles),9.15*np.sin(angles))))
    for s in (-1,1):
        for d,w in ((16.5,20.16),(5.5,9.16)):
            lines.append([(s*length/2,-w),(s*(length/2-d),-w),(s*(length/2-d),w),(s*length/2,w)])
    return lines


def preplace(session, reader, previous):
    """Propagate clicks only into an empty next keyframe, with failed flow left empty."""
    old,new = session.calibration.keyframes[previous],session.calibration.keyframes[session.current]
    if new.points or len(old.points)<4 or new.frame<=old.frame: return
    points = np.array(list(old.points.values()),dtype=float)
    image = reader.read(old.frame)
    for frame in range(old.frame+1,new.frame+1):
        current = reader.read(frame)
        A = camera_motion(image,current)
        if A is None: return
        points = project(A,points)
        image = current
    new.points = dict(zip(old.points,map(tuple,points)))


def run_calibrate(video: Path, out: Path, every_s: float = 4.0, max_frames: int | None = None) -> None:
    with VideoReader(video) as reader:
        _run_calibrate(reader,out,every_s,max_frames)


def _run_calibrate(reader, out, every_s=4., max_frames=None):
    os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT','1')
    import pygame
    existing = load_calibration(out) if Path(out).exists() else None
    # CLI windows use absolute source-frame coordinates in calibration files.
    info = reader.info
    if existing:
        existing.keyframes = [Keyframe(k.frame-reader.first,k.points) for k in existing.keyframes
                              if reader.first<=k.frame<reader.first+info.n_frames]
        if not existing.keyframes: existing=None
    session = CalibrationSession(info,every_s,existing)
    if not session.keyframe_frames: raise ValueError('nothing to calibrate')
    pygame.display.init(); pygame.font.init()
    try:
        screen = pygame.display.set_mode((1500,680))
        pygame.display.set_caption('pitch-replay calibration — far/top is negative y')
        font = pygame.font.Font(None,22)
        table = landmarks(session.calibration.pitch_length,session.calibration.pitch_width)
        # Aliases share a diagram dot; the canonical far/near label appears first.
        unique = {}; [unique.setdefault(p,n) for n,p in table.items()]
        diagram = {n:(int(1230+x*4.1),int(305+y*4.1)) for p,n in unique.items() for x,y in [p]}
        drawn,running = 0,True
        chosen = session.keyframe_frames[0]
        while running and (max_frames is None or drawn<max_frames):
            k = session.calibration.keyframes[session.current]
            for event in pygame.event.get():
                if event.type == pygame.QUIT: running=False
                elif event.type == pygame.KEYDOWN:
                    key = event.key
                    if key in (pygame.K_s,pygame.K_ESCAPE):
                        _save_session(session,reader,out)
                        if key==pygame.K_ESCAPE: running=False
                    elif key == pygame.K_TAB:
                        names=list(LANDMARKS); session.select_landmark(names[(names.index(session.active_landmark)+1)%len(names)])
                    elif key == pygame.K_BACKSPACE: session.remove_on_frame(chosen,session.active_landmark)
                    elif key == pygame.K_DELETE:
                        session.remove_keyframe(chosen)
                        chosen=session.keyframe_frames[session.current]
                    elif key == pygame.K_LEFT: session.prev_keyframe(); chosen=session.keyframe_frames[session.current]
                    elif key == pygame.K_RIGHT:
                        before=session.current; session.next_keyframe(); preplace(session,reader,before)
                        chosen=session.keyframe_frames[session.current]
                    elif key == pygame.K_LEFTBRACKET: chosen=max(0,chosen-1)
                    elif key == pygame.K_RIGHTBRACKET: chosen=min(info.n_frames-1,chosen+1)
                    elif key == pygame.K_a: session.add_keyframe(chosen)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    x,y=event.pos
                    if x<960 and 45<=y<585:
                        session.place_on_frame(chosen,x/960*info.width,(y-45)/540*info.height)
                    elif x>=960:
                        name=min(diagram,key=lambda n:np.linalg.norm(np.array(diagram[n])-event.pos))
                        session.select_landmark(name)
            k=session.calibration.keyframes[session.current]
            # Brackets preview a source frame; A makes it an editable keyframe.
            frame=chosen
            image=reader.read(frame).copy()
            try:
                fit=fit_homography(list(k.points.values()),[table[n] for n in k.points])
                for line in template_lines(session.calibration.pitch_length,session.calibration.pitch_width):
                    pts=unproject(fit.H,line)
                    if np.isfinite(pts).all(): cv2.polylines(image,[np.clip(pts,-100000,100000).astype('int32')],False,(0,255,255),2,cv2.LINE_AA)
            except CalibrationError: pass
            for n,(x,y) in k.points.items(): cv2.circle(image,(round(x),round(y)),5,(0,255,255),-1)
            screen.fill((15,25,31))
            rgb=cv2.cvtColor(cv2.resize(image,(960,540)),cv2.COLOR_BGR2RGB)
            screen.blit(pygame.image.frombuffer(rgb,(960,540),'RGB'),(0,45))
            for line in template_lines(): pygame.draw.lines(screen,(170,200,185),False,[(1230+x*4.1,305+y*4.1) for x,y in line],2)
            for n,xy in diagram.items(): pygame.draw.circle(screen,(255,210,65) if n==session.active_landmark else (220,230,225),xy,5)
            status=session.status()[k.frame]
            labels=[(f'Frame {reader.first+frame} / {reader.first+info.n_frames-1} — {status}',(12,14)),
                    ('FAR / TOP: y = -34 m',(1040,95)),('NEAR / BOTTOM: y = +34 m',(1030,480)),
                    (f'Active: {session.active_landmark}',(12,605)),
                    ('Click diagram then image | Tab select | Left/Right keyframe | Backspace remove',(12,630)),
                    ('[ / ] preview, A or click adds | Delete skips keyframe | S save | Esc save and quit',(12,653))]
            for text,xy in labels: screen.blit(font.render(text,True,(230,238,240)),xy)
            pygame.display.flip(); drawn+=1
        _save_session(session,reader,out)
    finally:
        pygame.display.quit(); pygame.font.quit()


def _save_session(session,reader,out):
    c=session.to_calibration()
    for k in c.keyframes: k.frame+=reader.first
    if Path(out).exists():
        old=load_calibration(out)
        c.keyframes.extend(k for k in old.keyframes if not reader.first<=k.frame<reader.first+reader.info.n_frames)
        c.keyframes.sort(key=lambda k:k.frame)
    save_calibration(c,Path(out))
