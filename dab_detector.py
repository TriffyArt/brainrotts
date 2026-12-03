"""Wave detector: watches your webcam and plays a sound when you wave.

Install:  python -m pip install mediapipe opencv-python numpy playsound3
Run:      python dab_detector.py
Quit:     press Q (click the video window first)

Place your sound file, named sound.mp3, next to this script.
"""
import os
import time
import urllib.request
from collections import deque

import numpy as np
from playsound3 import playsound

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "pose_landmarker_lite.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
CUSTOM_SOUND = os.path.join(HERE, "sound.mp3")

CAMERA_INDEX = 0       # try 1 or 2 if the wrong camera opens
WAVE_HOLD_SECONDS = 0.15
WAVE_WINDOW_SECONDS = 1.2
WAVE_SWING = 0.25      # horizontal travel as a fraction of shoulder width
COOLDOWN = 1.0         # minimum seconds between sounds

# MediaPipe landmark numbers: shoulder, elbow, wrist for each arm.
ARMS = {"A": (11, 13, 15), "B": (12, 14, 16)}


def detect_wave(points, visibility, histories, now):
    """Detect a raised hand moving side to side repeatedly."""
    for arm, (shoulder_id, elbow_id, wrist_id) in ARMS.items():
        if any(visibility[i] < 0.3 for i in (shoulder_id, elbow_id, wrist_id)):
            histories[arm].clear()
            continue

        shoulder, wrist = points[shoulder_id], points[wrist_id]
        shoulder_width = np.linalg.norm(points[11] - points[12])
        if shoulder_width < 20 or wrist[1] >= shoulder[1]:
            histories[arm].clear()
            continue

        history = histories[arm]
        history.append((now, (wrist[0] - shoulder[0]) / shoulder_width))
        while history and now - history[0][0] > WAVE_WINDOW_SECONDS:
            history.popleft()
        if len(history) < 5 or now - history[0][0] < WAVE_HOLD_SECONDS:
            continue

        direction = 0
        extreme = history[0][1]
        reversals = 0
        for _, x in list(history)[1:]:
            if direction == 0:
                if x - extreme >= WAVE_SWING:
                    direction, extreme = 1, x
                elif extreme - x >= WAVE_SWING:
                    direction, extreme = -1, x
            elif direction == 1:
                if x > extreme:
                    extreme = x
                elif extreme - x >= WAVE_SWING:
                    direction, extreme = -1, x
                    reversals += 1
            else:
                if x < extreme:
                    extreme = x
                elif x - extreme >= WAVE_SWING:
                    direction, extreme = 1, x
                    reversals += 1

        if reversals >= 2:
            return True
    return False


def play_sound(path):
    """Play an MP3 without freezing the video."""
    playsound(path, block=False)


def main():
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    if not os.path.exists(MODEL_PATH):
        print("Downloading pose model (first run only)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH + ".part")
        os.replace(MODEL_PATH + ".part", MODEL_PATH)

    if not os.path.isfile(CUSTOM_SOUND):
        raise SystemExit(f"Sound file not found: {CUSTOM_SOUND}")

    with open(MODEL_PATH, "rb") as f:
        model = f.read()  # loading bytes avoids Windows path problems
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=model),
        running_mode=vision.RunningMode.VIDEO)

    cam = cv2.VideoCapture(CAMERA_INDEX)
    if not cam.isOpened():
        raise SystemExit("Could not open the webcam. Try changing CAMERA_INDEX.")

    start = time.monotonic()
    last_ms = -1
    wave_since = None
    armed = True  # one sound per wave
    last_play = 0.0
    released_since = None
    count = 0
    wave_histories = {arm: deque() for arm in ARMS}

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cam.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror view
            h, w = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            now = time.monotonic()
            last_ms = max(last_ms + 1, int((now - start) * 1000))
            result = landmarker.detect_for_video(image, last_ms)

            side = None
            if result.pose_landmarks:
                lm = result.pose_landmarks[0]
                points = np.array([(p.x * w, p.y * h) for p in lm])
                waving = detect_wave(
                    points, [p.visibility for p in lm], wave_histories, now)
                arm_line = (15, 13, 11, 12, 14, 16)
                for i, j in zip(arm_line, arm_line[1:]):
                    cv2.line(frame, tuple(points[i].astype(int)),
                             tuple(points[j].astype(int)), (0, 255, 0), 3)
            else:
                waving = False
                for history in wave_histories.values():
                    history.clear()

            if waving:
                released_since = None
                wave_since = wave_since or now
                if (armed and now - wave_since >= WAVE_HOLD_SECONDS
                        and now - last_play >= COOLDOWN):
                    play_sound(CUSTOM_SOUND)
                    count += 1
                    last_play = now
                    armed = False
                cv2.putText(frame, "HUSS HUSS HUSS", (30, 110),
                            cv2.FONT_HERSHEY_DUPLEX, 2, (0, 0, 255), 3)
            else:
                wave_since = None
                released_since = released_since or now
                if now - released_since > 0.3:  # ignore tracking flicker
                    armed = True

            cv2.putText(frame, f"Waves: {count}", (30, 45),
                        cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2)
            cv2.imshow("Wave Detector (Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
