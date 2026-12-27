# Motion Index

[Watch the 24-second demo](demo.mp4) · [Ranked results](results.json) · [Video sources, authors and checksums](sources.json)

Jump to 00:12 for the one that fooled the matcher. It put a forward lunge closer to a staggered squat jump than to the other lunge. Both have a split stance, and our descriptor loses the order in which the feet move. The next experiment would keep a short sequence of foot heights and compare the takeoff and landing phases.

## Try it offline

Python 3.10.11 and NumPy 2.2.6 were used for the replay. From the project root:

    python -m pip install numpy==2.2.6
    python match.py
    python check.py

The included clips.json contains the extracted coordinates, so neither command needs a model or video download. The checks cover missing and frozen tracks, horizontal reflection, non-overlapping windows, each reference matching itself, and all recorded top-three distances. A separate test looks up one known vector among 4,999 random distractors. That exercises the indexing path only. There are six exercise labels in this pilot.

## How it works

1. MediaPipe Pose Landmarker Lite tracks one person at eight samples per second. Keep the shoulders, elbows, wrists, hips, knees and ankles. Scale horizontal coordinates by the aspect ratio.
2. Discard weak frames. Center each pose on its hips, divide by torso length, and keep two sorted heights and a separation per joint pair. A horizontal flip preserves these measurements.
3. For each three-second window, concatenate the 10th, 50th and 90th percentiles and mean absolute frame-to-frame change for each measurement. Reject windows with too little pose coverage or motion.
4. Compare the 72 floats to each reference by Euclidean distance. Smaller wins. Each extra template costs 288 bytes of raw float32 storage before metadata. The matcher has no input for filename, video time or class name. A moving exercise outside the catalog may still get a match.

## What happened on the six videos

One original Army Combat Fitness Test demonstration per label. Times below are seconds from the start, with three seconds per window. These are manually selected examples from the active parts of the demonstrations. Reference and query come from the **same video** with different timestamps. The labels come from the source titles. Instructional footage contains camera cuts, occlusion and changes of scale. Edits may reuse footage.

| Video label | Reference | Query | Nearest | Distance |
|---|---:|---:|---|---:|
| Power jump | 41 | 46 | Power jump | 2.9270 |
| Tuck jump | 34 | 41 | Tuck jump | 2.0380 |
| Overhead push press | 39 | 46 | Overhead push press | 1.1963 |
| Forward lunge | 53 | 59 | Staggered squat jump | 2.7902 |
| Assistive sumo deadlift | 69 | 74 | Sumo deadlift | 1.4723 |
| Alternate staggered squat jump | 41 | 46 | Staggered squat jump | 1.3886 |

Five of six top matches agree with the source title. Camera angle, clothing, tracking errors and editing may all influence that result. No independent people, equipment variants or official benchmark have been tested. The demo shows the query and its closest reference side by side at their original sampling rate, holding the last frame for a second. Low-visibility joints are hidden.

## From a video

For new tracks, use MediaPipe 0.10.32 with OpenCV (tested with opencv-python-headless 4.11.0.86 in place of the contrib distribution). Use just one OpenCV distribution. Download the [Google pose model](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task) to scratch/pose.task (SHA-256 59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a). Use a constant-frame-rate video with one person in view. The extractor writes a JSON file beside the input, replacing a file with the same stem and .json suffix. Use a fresh working copy.

    python extract.py scratch/pose.task scratch/example.mp4
    python match.py scratch/example.json

To rebuild the included tracks, save the six original WebM files from sources.json under scratch/ using their keys as filenames, then run:

    python extract.py scratch/pose.task scratch/power.webm scratch/tuck.webm scratch/press.webm scratch/lunge.webm scratch/deadlift.webm scratch/stagger.webm
    python segments.py
    python match.py

MediaPipe and video decoder builds can change the coordinates. The fixed results in check.py are for the shipped tracks. To render the video from them with OpenCV and FFmpeg on PATH, run python render.py.

## Credits

The [six Commons file pages](sources.json) credit Army Combat Fitness Test and mark the videos as public domain. This repository includes derived keypoints and an original visualization. No original footage, soundtrack or model weights are bundled. Google MediaPipe provides the pretrained pose model. OpenAI Codex assisted with implementation, analysis, testing and demo production for the NonCoderF challenge.
