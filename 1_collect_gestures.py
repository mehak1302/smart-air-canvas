import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import csv
import os

# MediaPipe HandLandmarker setup
if not os.path.isfile("hand_landmarker.task"):
    raise SystemExit("Missing required file: hand_landmarker.task")

detector = None
cap = None

try:
    base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.7
    )
    detector = vision.HandLandmarker.create_from_options(options)

    file_name = "gesture_dataset.csv"

    # CSV file header banayein (42 hand coordinates + 1 label)
    if not os.path.exists(file_name):
        with open(file_name, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            header = [f"coord_{i}" for i in range(42)] + ["label"]
            writer.writerow(header)

    # MSMF backend ke saath webcam open karein
    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check that a camera is connected and is not being used by another app.")

    counts = {0: 0, 1: 0, 2: 0, 3: 0}

    print("Hold key to record: 0=Draw(1 Finger) | 1=Move(2 Fingers) | 2=Clear(Open Palm) | 3=NextSlide(ThumbsUp) | q=Quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Warning: Webcam stopped returning frames.")
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = detector.detect(mp_image)

        landmarks_row = []
        if result.hand_landmarks:
            hand_lms = result.hand_landmarks[0]
            h, w, _ = frame.shape

            # Haath ke 21 dots screen par draw karein
            for lm in hand_lms:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)

            # Wrist (point 0) ke relative coordinates nikalein
            base_x, base_y = hand_lms[0].x, hand_lms[0].y
            for lm in hand_lms:
                landmarks_row.extend([lm.x - base_x, lm.y - base_y])

        status = f"0(Draw):{counts[0]} | 1(Move):{counts[1]} | 2(Clear):{counts[2]} | 3(Next):{counts[3]}"
        cv2.putText(frame, status, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.imshow("Step 1: Collect Gesture Data", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in [ord('0'), ord('1'), ord('2'), ord('3')] and len(landmarks_row) == 42:
            label = int(chr(key))
            with open(file_name, mode="a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(landmarks_row + [label])
            counts[label] += 1
        elif key == ord('q'):
            break
except Exception as exc:
    print(f"Error: {exc}")
finally:
    if cap is not None:
        cap.release()
    if detector is not None:
        detector.close()
    cv2.destroyAllWindows()