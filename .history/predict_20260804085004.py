import cv2
import mediapipe as mp
import pandas as pd
import joblib
import pyttsx3

# -------------------------------
# Load Model
# -------------------------------
model = joblib.load("gesture_model.pkl")

# -------------------------------
# Text to Speech
# -------------------------------
engine = pyttsx3.init()
last_prediction = ""

# -------------------------------
# MediaPipe Hands
# -------------------------------
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# -------------------------------
# Feature Column Names
# -------------------------------
columns = []

for i in range(21):
    columns.append(f"x{i}")
    columns.append(f"y{i}")
    columns.append(f"z{i}")

# -------------------------------
# Webcam
# -------------------------------
cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        hand = results.multi_hand_landmarks[0]

        landmarks = []

        x_list = []
        y_list = []

        h, w, _ = frame.shape

        for lm in hand.landmark:

            landmarks.extend([lm.x, lm.y, lm.z])

            x_list.append(int(lm.x * w))
            y_list.append(int(lm.y * h))

        # Create DataFrame
        input_df = pd.DataFrame([landmarks], columns=columns)

        # Prediction
        prediction = model.predict(input_df)[0]

        # Confidence
        confidence = max(model.predict_proba(input_df)[0]) * 100

        # Speak only when prediction changes
        if prediction != last_prediction:

            engine.say(prediction)
            engine.runAndWait()

            last_prediction = prediction

        # Bounding Box
        x_min = min(x_list)
        y_min = min(y_list)

        x_max = max(x_list)
        y_max = max(y_list)

        cv2.rectangle(
            frame,
            (x_min - 20, y_min - 20),
            (x_max + 20, y_max + 20),
            (0, 255, 0),
            2
        )

        # Gesture Name
        cv2.putText(
            frame,
            f"Gesture : {prediction}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Confidence
        cv2.putText(
            frame,
            f"Confidence : {confidence:.2f}%",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        # Draw Hand Landmarks
        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

    else:

        cv2.putText(
            frame,
            "No Hand Detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    cv2.imshow("AI Sign Language Translator", frame)

    key = cv2.waitKey(1)

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()