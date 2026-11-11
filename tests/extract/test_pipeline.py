import json
import cv2
import numpy as np
import pandas as pd
import pytest
from pitch_replay.extract.pipeline import run_extract, ExtractConfig
from pitch_replay.extract.detect import FakeDetector, DET_COLUMNS
from pitch_replay.extract.calibration import KeyframeFlowMapper
from pitch_replay.extract.video import VideoReader
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import load_clip, save_clip
from pitch_replay.stats import summary
from synthetic_broadcast import make_broadcast
from test_calibration import calibration

@pytest.fixture
def setup(tmp_path):
    c=synthetic_clip(6.1,10); p=tmp_path/'broadcast.mp4'; hs,b=make_broadcast(c,p)
    config=ExtractConfig(detector=FakeDetector(b),mapper=KeyframeFlowMapper(calibration(hs,10,[0,30,60])))
    return c,p,b,config,tmp_path/'out'

def test_pipeline_on_synthetic_broadcast(setup):
    truth,p,b,cfg,out=setup; clip=run_extract(p,out,cfg)
    assert sum(clip.usable(i) for i in range(61))>=.9*61
    assert clip.frames.loc[clip.frames.role=='home','track_id'].nunique()>=9
    assert clip.frames.loc[clip.frames.role=='away','track_id'].nunique()>=9
    close=[]
    for f,g in truth.frames.loc[truth.frames.observed & truth.frames.role.ne('ball')].groupby('frame'):
        measured=clip.at(f).query('observed and role != "ball"')[['x','y']].to_numpy()
        close.extend(np.min(np.linalg.norm(g[['x','y']].to_numpy()[:,None]-measured[None,:],axis=2),axis=1)<1.5 if len(measured) else [False]*len(g))
    assert np.mean(close)>=.9
    assert load_clip(out).meta.source_video==str(p.resolve())

def test_pipeline_with_cut(setup):
    _,p,_,cfg,out=setup; q=p.with_name('cut.mp4')
    w=cv2.VideoWriter(str(q),cv2.VideoWriter_fourcc(*'mp4v'),10,(960,540))
    with VideoReader(p) as r:
        for f,im in r: w.write(np.full_like(im,110) if 20<=f<40 else im)
    w.release()
    clip=run_extract(q,out,cfg)
    assert not any(clip.usable(f) for f in range(20,40))
    assert not clip.frames.frame.between(20,39).any()
    assert set(clip.frames.loc[clip.frames.frame<20,'track_id']) .isdisjoint(set(clip.frames.loc[clip.frames.frame>=40,'track_id'])-{0})

def test_pipeline_no_detections(setup):
    _,p,_,cfg,out=setup; cfg.detector=FakeDetector(pd.DataFrame(columns=DET_COLUMNS))
    assert run_extract(p,out,cfg).frames.empty

def test_pipeline_no_ball(setup):
    _,p,b,cfg,out=setup; cfg.detector=FakeDetector(b[b.role!='ball'])
    c=run_extract(p,out,cfg)
    assert not c.frames.role.eq('ball').any() and summary(c)['possession_share']=={'home':0.,'away':0.}

def test_cache_reused(setup):
    _,p,_,cfg,out=setup; run_extract(p,out,cfg)
    def fail(*a): raise AssertionError('cached detector called')
    cfg.detector.detect=fail
    assert len(run_extract(p,out,cfg).frames)>0

def test_cache_invalidated_for_changed_detector_settings(setup):
    _,p,_,cfg,out=setup; a=run_extract(p,out,cfg)
    cfg.detector.drop_ball_every=1
    b=run_extract(p,out,cfg)
    assert a.frames.role.eq('ball').any() and not b.frames.role.eq('ball').any()

def test_boxes_written_and_match_tracks(setup):
    _,p,_,cfg,out=setup; c=run_extract(p,out,cfg)
    b=pd.read_parquet(out/'boxes.parquet')
    assert list(b)==['frame','track_id','x1','y1','x2','y2']
    assert set(b.track_id)==set(c.frames.track_id)
    assert not b.duplicated(['frame','track_id']).any()

def test_old_clip_without_new_meta_fields_loads(tmp_path):
    p=tmp_path/'old'; save_clip(synthetic_clip(.3),p)
    data=json.loads((p/'match.json').read_text()); data.pop('source_video',None); data.pop('video_start_s',None)
    (p/'match.json').write_text(json.dumps(data))
    assert load_clip(p).meta.source_video is None and load_clip(p).meta.video_start_s==0


def test_cache_invalidated_when_fake_boxes_change(setup):
    _,p,_,cfg,out=setup; run_extract(p,out,cfg)
    cfg.detector.boxes=cfg.detector.boxes.iloc[:0]
    assert run_extract(p,out,cfg).frames.empty


def test_pipeline_window_uses_source_calibration_frames(setup):
    _,p,_,cfg,out=setup
    # Source-frame fake detections need converting to window-relative indexing.
    cfg.start_s=3.; cfg.end_s=6.1
    cfg.detector.boxes=cfg.detector.boxes.loc[cfg.detector.boxes.frame>=30].copy()
    cfg.detector.boxes['frame']-=30
    c=run_extract(p,out,cfg)
    assert c.meta.n_frames==31 and c.meta.video_start_s==3
    assert all(c.usable(i) for i in range(31))


def test_failed_assembly_preserves_previous_complete_output(setup,monkeypatch):
    _,p,_,cfg,out=setup; run_extract(p,out,cfg)
    files=['match.json','frames.parquet','boxes.parquet']
    before={n:(out/n).read_bytes() for n in files}
    cfg.detector.boxes=cfg.detector.boxes.iloc[:0]
    original=pd.DataFrame.to_parquet
    def fail_boxes(self,path,*args,**kwargs):
        if str(path).endswith('boxes.parquet'): raise OSError('boxes serialization failed')
        return original(self,path,*args,**kwargs)
    monkeypatch.setattr(pd.DataFrame,'to_parquet',fail_boxes)
    with pytest.raises(OSError,match='boxes serialization'): run_extract(p,out,cfg)
    assert {n:(out/n).read_bytes() for n in files}==before


def test_failed_frames_publication_preserves_previous_complete_output(setup,monkeypatch):
    _,p,_,cfg,out=setup; run_extract(p,out,cfg)
    before={n:(out/n).read_bytes() for n in ['match.json','frames.parquet','boxes.parquet']}
    cfg.end_s=3
    original=pd.DataFrame.to_parquet
    def fail_frames(self,path,*args,**kwargs):
        if str(path).endswith('frames.parquet'): raise OSError('frames serialization failed')
        return original(self,path,*args,**kwargs)
    monkeypatch.setattr(pd.DataFrame,'to_parquet',fail_frames)
    with pytest.raises(OSError,match='frames serialization'): run_extract(p,out,cfg)
    assert {n:(out/n).read_bytes() for n in before}==before


def test_detection_cache_includes_shot_input(setup,monkeypatch):
    from pitch_replay.tracking import Segment
    _,p,_,cfg,out=setup
    actual=cfg.detector.detect; calls=[]
    def recording(frames):
        frames=list(frames); calls.append([f for f,_ in frames]); return actual(iter(frames))
    cfg.detector.detect=recording
    monkeypatch.setattr('pitch_replay.extract.pipeline.find_segments',lambda r:[Segment(0,60,False)])
    assert run_extract(p,out,cfg).frames.empty
    monkeypatch.setattr('pitch_replay.extract.pipeline.find_segments',lambda r:[Segment(0,60,True)])
    assert len(run_extract(p,out,cfg).frames)>0
    assert calls==[[],list(range(61))]
