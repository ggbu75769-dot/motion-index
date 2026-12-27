"""Extract a single 2-D track. Times are in seconds at the source file's nominal FPS."""
import sys, pathlib, json
import cv2, mediapipe as mp
from mediapipe.tasks.python import vision
import numpy as np

def track(path, model):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise ValueError('Cannot read video')
    opts = vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=model),
        running_mode=vision.RunningMode.VIDEO, num_poses=1)
    rows = []
    with vision.PoseLandmarker.create_from_options(opts) as detector:
        i = 0
        while cap.grab():
            t = i/fps
            i += 1
            if t < len(rows)/8: continue
            ok, frame = cap.retrieve()
            if not ok: raise RuntimeError('Decode failed')
            h,w = frame.shape[:2]
            rgb = cv2.cvtColor(cv2.resize(frame,(512,round(512*h/w)),interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            found = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb), round(t*1000))
            pose = found.pose_landmarks
            rows.append([[round(p.x*w/h,5), round(p.y,5),round(p.visibility,3)]
                         for p in pose[0][11:17]+pose[0][23:29]] if pose else None)
    cap.release()
    return rows

if __name__ == '__main__':
    for path in map(pathlib.Path, sys.argv[2:]):
        rows=track(path,sys.argv[1])
        path.with_suffix('.json').write_text(json.dumps(rows,separators=(',',':')))
        print(path.stem, len(rows), sum(bool(p) for p in rows), flush=True)
