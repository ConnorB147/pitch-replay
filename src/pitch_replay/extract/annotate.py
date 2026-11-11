"""Copy a BGR source frame and annotate measured image-space objects in RGB."""
import cv2
import numpy as np
import pandas as pd
from ..colours import display_colours


def annotate_frame(image_bgr: np.ndarray, boxes: pd.DataFrame, roles: dict[int,str],
                   colours: dict[str,str], labels: bool = True) -> np.ndarray:
    image=cv2.cvtColor(image_bgr,cv2.COLOR_BGR2RGB)
    colours=display_colours(colours)
    unit=min(image.shape[1]/1920,image.shape[0]/1080)
    stroke=max(1,round(2*unit))
    outline=max(stroke+2,round(4*unit))
    dark=(10,17,22)
    for r in boxes.itertuples():
        role=roles.get(int(r.track_id),'unknown')
        hex_colour=colours.get(role,'#9AA7B2')
        colour=tuple(int(hex_colour[i:i+2],16) for i in (1,3,5))
        x,y=round((r.x1+r.x2)/2),round(r.y2)
        if role=='unknown':
            radius=max(4,round(8*unit))
            cv2.rectangle(image,(x-radius,y-radius),(x+radius,y+radius),dark,outline,cv2.LINE_AA)
            cv2.rectangle(image,(x-radius,y-radius),(x+radius,y+radius),colour,stroke,cv2.LINE_AA)
        elif role=='ball':
            tip=(x,round(r.y1)-3)
            marker=max(6,round(12*unit))
            cv2.drawMarker(image,(x,tip[1]-marker),dark,cv2.MARKER_TRIANGLE_DOWN,marker,outline,cv2.LINE_AA)
            cv2.drawMarker(image,(x,tip[1]-marker),colour,cv2.MARKER_TRIANGLE_DOWN,marker,stroke,cv2.LINE_AA)
        else:
            axes=(max(6,round((r.x2-r.x1)*.65)),max(2,round((r.x2-r.x1)*.2)))
            cv2.ellipse(image,(x,y),axes,0,0,360,dark,outline,cv2.LINE_AA)
            cv2.ellipse(image,(x,y),axes,0,0,360,colour,stroke,cv2.LINE_AA)
            if labels:
                text=str(int(r.track_id)); xy=(x,round(r.y1)-5)
                cv2.putText(image,text,xy,cv2.FONT_HERSHEY_SIMPLEX,max(.4,.6*unit),dark,outline,cv2.LINE_AA)
                cv2.putText(image,text,xy,cv2.FONT_HERSHEY_SIMPLEX,max(.4,.6*unit),colour,stroke,cv2.LINE_AA)
    return image
