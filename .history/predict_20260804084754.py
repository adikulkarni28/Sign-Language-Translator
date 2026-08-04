import cv2
import mediapipe as mp
import pandas as pd
import joblib
import pyttsx3

engine = pyttsx3.init()

last_prediction = ""

# Load trained model
model = joblib.load("gesture_model.pkl")

# MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# Open webcam
cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    if result.multi_hand_landmarks:

        hand = result.multi_hand_landmarks[0]

        landmarks = []

        for lm in hand.landmark:
            landmarks.extend([lm.x, lm.y, lm.z])

        prediction = model.predict(pd.DataFrame([landmarks]))[0]

prediction = model.predict(pd.DataFrame([landmarks]))[0]

if prediction != last_prediction:
    engine.say(prediction)
    engine.runAndWait()
    last_prediction = prediction

        h, w, _ = frame.shape

        x = int(hand.landmark[0].x * w)
        y = int(hand.landmark[0].y * h)

        h, w, _ = frame.shape

        x = int(hand.landmark[0].x * w)
        y = int(hand.landmark[0].y * h)

        cv2.putText(
            frame,
            f"Gesture: {prediction}",
            (x, y - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

    cv2.imshow("Sign Language Translator", frame)

    key = cv2.waitKey(1)

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()