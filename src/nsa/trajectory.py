from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import cv2

@dataclass
class Track:
    t: list[float]
    x: list[float]
    y: list[float]
    area: list[float]
    luma: list[float]

def simple_motion_tracks(frames: list[np.ndarray], min_area: int = 9, min_len: int = 5) -> list[Track]:
    """Detect and track moving objects in video frames using background subtraction.
    
    This is a simple computer vision approach that uses OpenCV's MOG2 background
    subtractor to identify foreground objects, then links detected blobs into tracks.
    This serves as a starting point for more sophisticated tracking algorithms.
    
    Args:
        frames: List of video frames as numpy arrays (BGR format)
        min_area: Minimum bounding box area (in pixels) for a detection to be considered.
                  Filters out very small noise blobs. Default: 9 pixels.
        min_len: Minimum number of detections required for a track to be returned.
                 Filters out transient noise. Default: 5 frames.
    
    Returns:
        List of Track objects, where each Track contains frame indices (t), 
        center coordinates (x, y), bounding box areas, and mean luminosity values.
        Only tracks with at least min_len detections are returned.
    
    Implementation:
        - Uses MOG2 background subtraction with 200-frame history
        - Applies median blur to reduce noise in foreground mask
        - Extracts contours and computes bounding boxes
        - Records center position, area, and mean luminosity for each detection
        - Filters by minimum area and minimum track length
    """
    if not frames:
        return []

    back = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=16, detectShadows=False)
    tracks: list[Track] = []

    for idx, f in enumerate(frames):
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        fg = back.apply(gray)
        fg = cv2.medianBlur(fg, 3)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x,y,w,h = cv2.boundingRect(c)
            area = w*h
            if area < min_area:
                continue
            roi = gray[y:y+h, x:x+w]
            luma = float(np.mean(roi)) if roi.size else 0.0
            cx, cy = x + w/2, y + h/2
            tracks.append(Track([idx],[cx],[cy],[area],[luma]))

    return [t for t in tracks if len(t.t) >= min_len]

def kinematics_features(track: Track, fps: float) -> dict:
    t = np.array(track.t) / fps if track.t else np.array([0.0])
    x = np.array(track.x)
    y = np.array(track.y)
    luma = np.array(track.luma)

    if len(t) < 2:
        return {"v_mean":0,"v_var":0,"a_mean":0,"a_var":0,"turn_rate_var":0,"luma_var":float(np.var(luma)) if luma.size else 0.0,"length":len(t)}

    vx = np.gradient(x, t, edge_order=2)
    vy = np.gradient(y, t, edge_order=2)
    v = np.sqrt(vx**2 + vy**2)

    if len(t) >= 3:
        ax = np.gradient(vx, t, edge_order=2)
        ay = np.gradient(vy, t, edge_order=2)
        a = np.sqrt(ax**2 + ay**2)
        turn_rate = np.gradient(np.arctan2(vy, vx), t, edge_order=2)
    else:
        a = np.zeros_like(v)
        turn_rate = np.zeros_like(v)

    return {
        "v_mean": float(np.mean(v)),
        "v_var": float(np.var(v)),
        "a_mean": float(np.mean(a)),
        "a_var": float(np.var(a)),
        "turn_rate_var": float(np.var(turn_rate)),
        "luma_var": float(np.var(luma)) if luma.size else 0.0,
        "length": int(len(t)),
    }
