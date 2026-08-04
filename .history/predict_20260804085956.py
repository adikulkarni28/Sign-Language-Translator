import cv2
import mediapipe as mp
import pandas as pd
import joblib
import pyttsx3
import time
from collections import Counter

# --------------------------
# Load Model
# --------------------------
model = joblib.load("gesture_model.pkl")

# --------------------------
# Voice Engine
# --------------------------
engine = pyttsx3.init()
engine.setProperty("rate", 160)

last_spoken = ""

# --------------------------
# MediaPipe
# --------------------------
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# --------------------------
# Feature Columns
# --------------------------
columns = []

for i in range(21):
    columns.extend([f"x{i}", f"y{i}", f"z{i}"])

# --------------------------
# FPS
# --------------------------
prev_time = time.time()

# --------------------------
# Prediction Buffer
# --------------------------
prediction_buffer = []

BUFFER_SIZE = 10

# --------------------------
# Webcam
# --------------------------
cap = cv2.VideoCapture(0)

print("\nAI Sign Language Translator Started")
print("Press Q to Exit\n")

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time

    status = "No Hand"

    gesture = ""

    confidence = 0

    if results.multi_hand_landmarks:

        status = "Hand Detected"

        hand = results.multi_hand_landmarks[0]

        h, w, _ = frame.shape

        landmarks = []

        x_points = []

        y_points = []

        for lm in hand.landmark:

            landmarks.extend([lm.x, lm.y, lm.z])

            x_points.append(int(lm.x * w))

            y_points.append(int(lm.y * h))

        input_df = pd.DataFrame([landmarks], columns=columns)

        prediction = model.predict(input_df)[0]

        confidence = max(model.predict_proba(input_df)[0]) * 100

        prediction_buffer.append(prediction)

        if len(prediction_buffer) > BUFFER_SIZE:
            prediction_buffer.pop(0)

        gesture = Counter(prediction_buffer).most_common(1)[0][0]

        if confidence > 85:

            if gesture != last_spoken:

                engine.say(gesture)
                engine.runAndWait()

                last_spoken = gesture

        x_min = min(x_points)
        x_max = max(x_points)

        y_min = min(y_points)
        y_max = max(y_points)

        cv2.rectangle(
            frame,
            (x_min - 20, y_min - 20),
            (x_max + 20, y_max + 20),
            (0, 255, 0),
            3
        )

        cv2.rectangle(
            frame,
            (x_min - 20, y_min - 60),
            (x_max + 20, y_min - 20),
            (0, 255, 0),
            -1
        )

        cv2.putText(
            frame,
            gesture,
            (x_min, y_min - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2
        )

        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

    # --------------------------
    # Dashboard
    # --------------------------

    cv2.rectangle(frame, (0, 0), (420, 180), (40, 40, 40), -1)

    cv2.putText(
        frame,
        "AI SIGN LANGUAGE TRANSLATOR",
        (15, 30),
        cv2.FONT_HERSHEY_DUPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Gesture : {gesture}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence : {confidence:.2f} %",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"FPS : {int(fps)}",
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    color = (0,255,0) if status=="Hand Detected" else (0,0,255)

    cv2.putText(
        frame,
        f"Status : {status}",
        (20,160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    cv2.imshow("AI Sign Language Translator", frame)

    key = cv2.waitKey(1)

    if key == ord("q"):
        break

cap.release()

cv2.destroyAllWindows()