# 🎨 Smart Air-Canvas Pro (Computer Vision + Machine Learning)

A touchless virtual whiteboard that lets users draw, switch colors, change board backgrounds (Camera, Black, White, Green), navigate slides, and export PNG notes using real-time hand gestures.

## 🚀 Features
- **Custom ML Gesture Classifier:** Trained a K-Nearest Neighbors (KNN) model on 21-point wrist-normalized MediaPipe hand landmarks (`100%` validation accuracy).
- **4 Real-Time Gestures:**
  - ☝️ **1 Finger:** Draw smoothly on the board
  - ✌️ **2 Fingers:** Move pointer & select toolbar options
  - 🖐️ **Open Palm:** Clear current slide
  - 👍 **Thumbs Up:** Create/switch to next slide
- **Desktop + Mobile Web App:** Includes a Python/OpenCV full-screen desktop app and a responsive browser version (`web_app/index.html`) for mobile & desktop cameras.

## 🛠️ Tech Stack
- **Python App:** OpenCV, MediaPipe Tasks API, Scikit-Learn (KNN), Pandas, NumPy, Joblib
- **Web App:** HTML5 Canvas, CSS3, JavaScript, MediaPipe Hands JS

## ▶️ How to Run Locally
1. `pip install opencv-python mediapipe scikit-learn pandas numpy joblib`
2. `python 1_collect_gestures.py` *(Collect custom hand gesture samples)*
3. `python 2_train_model.py` *(Train & save `air_canvas_model.pkl`)*
4. `python 3_air_canvas.py` *(Launch Full-Screen Smart Air-Canvas)*