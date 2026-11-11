"""Histogram cuts and conservative grass-based wide-shot classification."""
import cv2
import numpy as np
from ..tracking import Segment
from .video import VideoReader
from .calibration import grass_mask


def find_segments(reader: VideoReader, cut_threshold: float = .5, min_grass: float = .35,
                  min_len_s: float = 1.0) -> list[Segment]:
    boundaries, grass, previous = [0], [], None
    for f,image in reader:
        small = cv2.resize(image,(240,135))
        hsv = cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv],[0,1],None,[32,32],[0,180,0,256])
        # Adjacent HSV bins must overlap: compression can move a flat pitch
        # across a bin boundary without any camera cut.
        hist = cv2.GaussianBlur(hist,(3,3),.9)
        cv2.normalize(hist,hist,1.,0.,cv2.NORM_L1)
        if previous is not None and cv2.compareHist(previous,hist,cv2.HISTCMP_BHATTACHARYYA)>cut_threshold:
            boundaries.append(f)
        previous = hist
        grass.append(float(np.mean(grass_mask(small)>0)))
    boundaries.append(reader.info.n_frames)
    return [Segment(a,b-1,bool(np.median(grass[a:b])>=min_grass and (b-a)/reader.info.fps>=min_len_s))
            for a,b in zip(boundaries,boundaries[1:]) if a<b]
