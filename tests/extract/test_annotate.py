import numpy as np
import pandas as pd
from pitch_replay.extract.annotate import annotate_frame

def test_annotate_draws_in_team_colour():
    image=np.zeros((100,140,3),np.uint8)
    boxes=pd.DataFrame([(0,1,30,20,50,70),(0,0,80,30,85,35)],columns=['frame','track_id','x1','y1','x2','y2'])
    rgb=annotate_frame(image,boxes,{1:'home',0:'ball'},{'home':'#E63946','ball':'#FFFFFF'},labels=False)
    from pitch_replay.colours import display_colours
    colour=display_colours({"home":"#E63946"})["home"]
    expected=np.array([int(colour[i:i+2],16) for i in (1,3,5)])
    assert (np.linalg.norm(rgb.astype(float)-expected,axis=2)<30).sum()>10
    assert rgb[:30,70:95].sum()>0
    assert not image.any()

def test_annotate_handles_no_boxes():
    im=np.full((20,30,3),[1,2,3],np.uint8)
    out=annotate_frame(im,pd.DataFrame(columns=['track_id','x1','y1','x2','y2']),{}, {})
    assert out[0,0].tolist()==[3,2,1]
