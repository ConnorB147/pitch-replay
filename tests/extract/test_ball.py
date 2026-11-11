import numpy as np
import pandas as pd
from pitch_replay.extract.ball import select_ball
from pitch_replay.extract.detect import DET_COLUMNS
from pitch_replay.extract.calibration import FrameMapping

def dets(points):
    return pd.DataFrame([(f,x-.1,y-.1,x+.1,y+.1,c,'ball') for f,x,y,c in points],columns=DET_COLUMNS)

def maps(n): return [FrameMapping(np.eye(3),0,True,0) for _ in range(n)]

def test_ball_prefers_consistent_path_over_bright_static_false_positive():
    d=dets([(f,f*.2,0,.6) for f in range(10)]+[(5,45,25,.99)])
    out=select_ball(d,maps(10),10)
    assert len(out)==10 and out.x.max()<3

def test_ball_short_gap_bridged_with_half_confidence():
    out=select_ball(dets([(0,0,0,.8),(3,3,0,.8)]),maps(4),10)
    assert out.frame.tolist()==[0,1,2,3]
    assert out.observed.all() and out.confidence.tolist()==[.8,.5,.5,.8]
    np.testing.assert_allclose(out.x,[0,1,2,3])

def test_ball_long_gap_left_empty():
    out=select_ball(dets([(0,0,0,.8),(8,1,0,.8)]),maps(9),10)
    assert out.frame.tolist()==[0,8]

def test_no_candidates_gives_empty_frame():
    out=select_ball(pd.DataFrame(columns=DET_COLUMNS),maps(3),25)
    assert out.empty and list(out)==['frame','x','y','observed','confidence']

def test_ball_never_bridges_unusable_or_cut():
    m=maps(4); m[1]=FrameMapping(None,9,False); m[2].segment_id=1; m[3].segment_id=1
    out=select_ball(dets([(0,0,0,.8),(3,1,0,.8)]),m,10)
    assert out.frame.tolist()==[0,3]

def test_ball_off_pitch_candidates_dropped():
    assert select_ball(dets([(0,0,37,.9)]),maps(1),25).empty


def test_ball_respects_custom_pitch_dimensions():
    d=dets([(0,57,0,.9)])
    d.attrs.update(pitch_length=120.,pitch_width=80.)
    assert len(select_ball(d,maps(1),25))==1
    d=dets([(0,0,33,.9)])
    d.attrs.update(pitch_length=90.,pitch_width=60.)
    assert select_ball(d,maps(1),25).empty
