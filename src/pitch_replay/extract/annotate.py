"""Copy a BGR source frame and annotate measured image-space objects in RGB."""
import cv2
import numpy as np
import pandas as pd


def annotate_frame(image_bgr: np.ndarray, boxes: pd.DataFrame, roles: dict[int,str],
                   colours: dict[str,str], labels: bool = True) -> np.ndarray:
    image=cv2.cvtColor(image_bgr,cv2.COLOR_BGR2RGB)
    for r in boxes.itertuples():
        role=roles.get(int(r.track_id),'unknown')
        hex_colour=colours.get(role,'#9AA7B2')
        colour=tuple(int(hex_colour[i:i+2],16) for i in (1,3,5))
        x,y=round((r.x1+r.x2)/2),round(r.y2)
        if role=='ball':
            tip=(x,round(r.y1)-3)
            cv2.drawMarker(image,(x,tip[1]-8),colour,cv2.MARKER_TRIANGLE_DOWN,10,2,cv2.LINE_AA)
        else:
            cv2.ellipse(image,(x,y),(max(6,round((r.x2-r.x1)*.65)),max(2,round((r.x2-r.x1)*.2))),0,0,360,colour,2,cv2.LINE_AA)
            if labels:
                text=str(int(r.track_id)); xy=(x,round(r.y1)-5)
                cv2.putText(image,text,xy,cv2.FONT_HERSHEY_SIMPLEX,.45,(10,17,22),3,cv2.LINE_AA)
                cv2.putText(image,text,xy,cv2.FONT_HERSHEY_SIMPLEX,.45,colour,1,cv2.LINE_AA)
    return image
