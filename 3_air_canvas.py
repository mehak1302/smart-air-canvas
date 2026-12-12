import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import joblib
import os
import math
import time
from datetime import datetime
from collections import deque, Counter

# 1. Startup file checks
for req_file in ["air_canvas_model.pkl", "hand_landmarker.task"]:
    if not os.path.exists(req_file):
        raise FileNotFoundError(f"Missing required file: {req_file}")

knn_model = joblib.load("air_canvas_model.pkl")

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.65,
    min_hand_presence_confidence=0.65
)
detector = vision.HandLandmarker.create_from_options(options)

os.makedirs("saved_slides", exist_ok=True)

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
if not cap.isOpened():
    detector.close()
    raise RuntimeError("Could not open webcam with MSMF backend.")

w, h = 1280, 720
slides = [np.zeros((h, w, 3), dtype=np.uint8)]
current_slide = 0

pen_color = (0, 255, 255)   # Yellow
bg_mode = "CAMERA"
prev_x, prev_y = 0, 0
smooth_x, smooth_y = 0, 0
draw_start_frames = 0
gesture_cooldown = 0
save_banner_timer = 0
last_saved_msg = ""
pred_history = deque(maxlen=5)
hover_label = ""
hover_started_at = 0.0
hover_triggered = False
hover_progress = 0.0


class OneEuroFilter:
    def __init__(self, min_cutoff=1.2, beta=0.03, derivative_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self.previous_value = None
        self.previous_derivative = 0.0
        self.previous_time = None

    @staticmethod
    def _alpha(cutoff, elapsed):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / elapsed)

    def reset(self):
        self.previous_value = None
        self.previous_derivative = 0.0
        self.previous_time = None

    def filter(self, value, timestamp):
        if self.previous_value is None:
            self.previous_value = value
            self.previous_time = timestamp
            return value

        elapsed = max(timestamp - self.previous_time, 1.0 / 120.0)
        derivative = (value - self.previous_value) / elapsed
        derivative_alpha = self._alpha(self.derivative_cutoff, elapsed)
        filtered_derivative = (
            derivative_alpha * derivative
            + (1.0 - derivative_alpha) * self.previous_derivative
        )
        cutoff = self.min_cutoff + self.beta * abs(filtered_derivative)
        value_alpha = self._alpha(cutoff, elapsed)
        filtered_value = (
            value_alpha * value + (1.0 - value_alpha) * self.previous_value
        )

        self.previous_value = filtered_value
        self.previous_derivative = filtered_derivative
        self.previous_time = timestamp
        return filtered_value


x_filter = OneEuroFilter()
y_filter = OneEuroFilter()

buttons = [
    ("BLUE",   (20, 12, 130, 62),    (255, 100, 0)),
    ("GREEN",  (145, 12, 255, 62),   (0, 200, 0)),
    ("RED",    (270, 12, 380, 62),   (0, 0, 255)),
    ("YELLOW", (395, 12, 515, 62),   (0, 255, 255)),
    ("BG:CAM", (545, 12, 665, 62),   (90, 90, 90)),
    ("BG:BLK", (680, 12, 800, 62),   (30, 30, 30)),
    ("BG:WHT", (815, 12, 935, 62),   (225, 225, 225)),
    ("BG:GRN", (950, 12, 1070, 62),  (35, 95, 35)),
    ("SAVE",   (1110, 12, 1260, 62), (180, 0, 180)),
]

guide_items = [
    (0, "1 Finger",  "Draw Smoothly"),
    (1, "2 Fingers", "Lift Pen / Select"),
    (2, "Open Palm", "Clear Slide"),
    (3, "Thumbs Up", "New Next Slide"),
]

def save_current_slide(canvas_img, mode, slide_num):
    global save_banner_timer, last_saved_msg
    if mode == "WHITE":
        final_img = np.full((h, w, 3), 255, dtype=np.uint8)
    elif mode == "GREEN":
        final_img = np.full((h, w, 3), (35, 85, 35), dtype=np.uint8)
    else:
        final_img = np.zeros((h, w, 3), dtype=np.uint8)

    mask = cv2.cvtColor(canvas_img, cv2.COLOR_BGR2GRAY) > 0
    final_img[mask] = canvas_img[mask]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"saved_slides/slide_{slide_num + 1}_{timestamp}.png"
    if cv2.imwrite(filename, final_img):
        last_saved_msg = "Saved Slide PNG!"
        save_banner_timer = 60
        print(f"SAVED: {filename}")
    else:
        last_saved_msg = "Save failed!"
        save_banner_timer = 60

win_name = "Smart Air-Canvas Pro"
cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (w, h))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect(mp_image)

        if gesture_cooldown > 0:
            gesture_cooldown -= 1
        if save_banner_timer > 0:
            save_banner_timer -= 1

        active_pred = -1
        gesture_name = "Show Hand"

        if result.hand_landmarks:
            hand_lms = result.hand_landmarks[0]
            raw_x = int(hand_lms[8].x * w)
            raw_y = int(hand_lms[8].y * h)
            timestamp = time.perf_counter()
            smooth_x = int(x_filter.filter(raw_x, timestamp))
            smooth_y = int(y_filter.filter(raw_y, timestamp))

            base_x, base_y = hand_lms[0].x, hand_lms[0].y
            row = []
            for lm in hand_lms:
                row.extend([lm.x - base_x, lm.y - base_y])

            raw_pred = knn_model.predict([row])[0]
            pred_history.append(raw_pred)
            pred = Counter(pred_history).most_common(1)[0][0]
            active_pred = pred

            # 0: DRAW MODE
            if pred == 0:
                gesture_name = "DRAWING"
                if smooth_y > 75:
                    draw_start_frames += 1
                    if draw_start_frames >= 3:
                        if prev_x == 0 and prev_y == 0:
                            prev_x, prev_y = smooth_x, smooth_y
                        # Agar ungli achanak bahut door jump kare toh unwanted line na khinche
                        dist = math.hypot(smooth_x - prev_x, smooth_y - prev_y)
                        if dist < 120:
                            cv2.line(slides[current_slide], (prev_x, prev_y), (smooth_x, smooth_y), pen_color, 6, cv2.LINE_AA)
                        prev_x, prev_y = smooth_x, smooth_y
                    else:
                        prev_x, prev_y = 0, 0
                else:
                    prev_x, prev_y = 0, 0
                    draw_start_frames = 0

            # 1: LIFT PEN / SELECT MODE
            elif pred == 1:
                gesture_name = "LIFT PEN / SELECT"
                prev_x, prev_y = 0, 0
                draw_start_frames = 0
                current_hover = next(
                    (
                        label for label, (x1, y1, x2, y2), _ in buttons
                        if x1 < smooth_x < x2 and y1 < smooth_y < y2
                    ),
                    "",
                )
                if current_hover != hover_label:
                    hover_label = current_hover
                    hover_started_at = time.perf_counter()
                    hover_triggered = False
                if hover_label and not hover_triggered:
                    hover_progress = min(
                        (time.perf_counter() - hover_started_at) / 0.6, 1.0
                    )
                    if hover_progress >= 1.0:
                        hover_triggered = True
                        if hover_label == "BLUE":
                            pen_color = (255, 100, 0)
                            last_saved_msg = "Switched to Blue Pen"
                        elif hover_label == "GREEN":
                            pen_color = (0, 200, 0)
                            last_saved_msg = "Switched to Green Pen"
                        elif hover_label == "RED":
                            pen_color = (0, 0, 255)
                            last_saved_msg = "Switched to Red Pen"
                        elif hover_label == "YELLOW":
                            pen_color = (0, 255, 255)
                            last_saved_msg = "Switched to Yellow Pen"
                        elif hover_label == "BG:CAM":
                            bg_mode = "CAMERA"
                            last_saved_msg = "Switched to Camera Board"
                        elif hover_label == "BG:BLK":
                            bg_mode = "BLACK"
                            last_saved_msg = "Switched to Black Board"
                        elif hover_label == "BG:WHT":
                            bg_mode = "WHITE"
                            last_saved_msg = "Switched to White Board"
                        elif hover_label == "BG:GRN":
                            bg_mode = "GREEN"
                            last_saved_msg = "Switched to Green Board"
                        elif hover_label == "SAVE":
                            save_current_slide(slides[current_slide], bg_mode, current_slide)
                        if hover_label != "SAVE":
                            save_banner_timer = 60
                else:
                    hover_progress = 0.0
                if not hover_label:
                    hover_progress = 0.0

            # 2: CLEAR SLIDE
            elif pred == 2:
                gesture_name = "CLEAR SLIDE"
                prev_x, prev_y = 0, 0
                draw_start_frames = 0
                hover_label = ""
                if gesture_cooldown == 0 and len(pred_history) == 5 and all(p == 2 for p in pred_history):
                    slides[current_slide] = np.zeros((h, w, 3), dtype=np.uint8)
                    gesture_cooldown = 30

            # 3: NEXT SLIDE
            elif pred == 3:
                gesture_name = "NEXT SLIDE"
                prev_x, prev_y = 0, 0
                draw_start_frames = 0
                hover_label = ""
                if gesture_cooldown == 0 and len(pred_history) == 5 and all(p == 3 for p in pred_history):
                    current_slide += 1
                    if current_slide >= len(slides):
                        slides.append(np.zeros((h, w, 3), dtype=np.uint8))
                    gesture_cooldown = 35
            if pred != 1:
                hover_label = ""
                hover_triggered = False
                hover_progress = 0.0
        else:
            prev_x, prev_y = 0, 0
            draw_start_frames = 0
            smooth_x, smooth_y = 0, 0
            x_filter.reset()
            y_filter.reset()
            hover_label = ""
            hover_triggered = False
            hover_progress = 0.0
            pred_history.clear()

        # Background set karein
        if bg_mode == "CAMERA":
            display = frame.copy()
        elif bg_mode == "BLACK":
            display = np.zeros((h, w, 3), dtype=np.uint8)
        elif bg_mode == "WHITE":
            display = np.full((h, w, 3), 255, dtype=np.uint8)
        elif bg_mode == "GREEN":
            display = np.full((h, w, 3), (35, 85, 35), dtype=np.uint8)

        canvas_mask = cv2.cvtColor(slides[current_slide], cv2.COLOR_BGR2GRAY) > 0
        display[canvas_mask] = slides[current_slide][canvas_mask]

        # Jab Board Black/White/Green ho toh bottom-right mein Mini Camera Preview dikhayein taaki haath dikhta rahe!
        if bg_mode != "CAMERA":
            pip_w, pip_h = 240, 145
            pip_frame = cv2.resize(frame, (pip_w, pip_h))
            px1, py1 = w - pip_w - 15, h - pip_h - 55
            display[py1:py1 + pip_h, px1:px1 + pip_w] = pip_frame
            cv2.rectangle(display, (px1, py1), (px1 + pip_w, py1 + pip_h), (180, 180, 180), 2)
            cv2.putText(display, "HAND CAM", (px1 + 8, py1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)

        # Toolbar draw karein
        for label, (x1, y1, x2, y2), col in buttons:
            cv2.rectangle(display, (x1, y1), (x2, y2), col, -1)
            text_col = (0, 0, 0) if label in ["YELLOW", "BG:WHT"] else (255, 255, 255)
            cv2.putText(display, label, (x1 + 14, y1 + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.58, text_col, 2)
            active_color_button = (
                (label == "BLUE" and pen_color == (255, 100, 0))
                or (label == "GREEN" and pen_color == (0, 200, 0))
                or (label == "RED" and pen_color == (0, 0, 255))
                or (label == "YELLOW" and pen_color == (0, 255, 255))
            )
            active_bg_button = label == {
                "CAMERA": "BG:CAM",
                "BLACK": "BG:BLK",
                "WHITE": "BG:WHT",
                "GREEN": "BG:GRN",
            }[bg_mode]
            if active_color_button or active_bg_button:
                cv2.rectangle(display, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (255, 255, 255), 3)
            if label == hover_label:
                cv2.rectangle(display, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (255, 255, 0), 3)
                progress_width = int((x2 - x1) * hover_progress)
                cv2.rectangle(display, (x1, y2 - 5), (x1 + progress_width, y2 - 2), (255, 255, 255), -1)

        # Gesture Guide Box
        gx1, gy1, gx2, gy2 = 1005, 85, 1265, 340
        cv2.rectangle(display, (gx1, gy1), (gx2, gy2), (25, 25, 25), -1)
        cv2.rectangle(display, (gx1, gy1), (gx2, gy2), (120, 120, 120), 2)
        cv2.putText(display, "HOW TO USE (GESTURES)", (gx1 + 12, gy1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)

        for idx, (g_id, g_pose, g_action) in enumerate(guide_items):
            row_y = gy1 + 65 + (idx * 55)
            if active_pred == g_id:
                cv2.rectangle(display, (gx1 + 8, row_y - 24), (gx2 - 8, row_y + 20), (0, 150, 0), -1)
                pose_col, act_col = (255, 255, 255), (255, 255, 255)
            else:
                pose_col, act_col = (0, 220, 255), (210, 210, 210)
            cv2.putText(display, f"{g_pose}:", (gx1 + 15, row_y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, pose_col, 2)
            cv2.putText(display, f"  {g_action}", (gx1 + 15, row_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, act_col, 1)

        # Ungli ka pointer circle
        if result.hand_landmarks:
            cv2.circle(display, (smooth_x, smooth_y), 10, pen_color, -1)
            cv2.circle(display, (smooth_x, smooth_y), 12, (255, 255, 255), 2)

        # Save hone par screen par bada Green confirmation banner dikhayein
        if save_banner_timer > 0:
            (text_width, _), _ = cv2.getTextSize(last_saved_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            banner_x1 = max(20, (w - text_width - 48) // 2)
            banner_x2 = min(w - 20, banner_x1 + text_width + 48)
            cv2.rectangle(display, (banner_x1, 310), (banner_x2, 385), (0, 120, 0), -1)
            cv2.rectangle(display, (banner_x1, 310), (banner_x2, 385), (255, 255, 255), 3)
            cv2.putText(display, last_saved_msg, (banner_x1 + 24, 357), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        footer = f"Slide: {current_slide + 1}/{len(slides)}  |  Active: {gesture_name}  |  Board: {bg_mode}  |  [N]ext [P]rev [S]ave [Q]uit"
        cv2.rectangle(display, (0, h - 42), (w, h), (20, 20, 20), -1)
        cv2.putText(display, footer, (20, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)

        cv2.imshow(win_name, display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('s'):
            save_current_slide(slides[current_slide], bg_mode, current_slide)
        elif key == ord('n'):
            current_slide += 1
            if current_slide >= len(slides):
                slides.append(np.zeros((h, w, 3), dtype=np.uint8))
        elif key == ord('p') and current_slide > 0:
            current_slide -= 1
finally:
    cap.release()
    detector.close()
    cv2.destroyAllWindows()