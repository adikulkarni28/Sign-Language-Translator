import cv2
import mediapipe as mp
import pandas as pd
import joblib
import pyttsx3
import time

# Load model
model = joblib.load("gesture_model.pkl")

# Voice engine
engine = pyttsx3.init()

# MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

sentence = ""

last_prediction = ""
stable_prediction = ""
stable_start = time.time()

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    prediction = ""

    if result.multi_hand_landmarks:

        hand = result.multi_hand_landmarks[0]

        landmarks = []

        for lm in hand.landmark:
            landmarks.extend([lm.x, lm.y, lm.z])

        prediction = model.predict(
            pd.DataFrame([landmarks])
        )[0]

        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

    if prediction == stable_prediction:

        if time.time() - stable_start > 2:

            if prediction != "" and prediction != last_prediction:

                sentence += prediction

                engine.say(prediction)
                engine.runAndWait()

                last_prediction = prediction

                stable_start = time.time()

    else:

        stable_prediction = prediction

        stable_start = time.time()

    cv2.putText(
        frame,
        f"Gesture : {prediction}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.putText(
        frame,
        f"Sentence : {sentence}",
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,0,0),
        2
    )

    cv2.imshow("Smart Sign Language Translator", frame)

    key = cv2.waitKey(1)

    if key == ord("c"):
        sentence = ""
        last_prediction = ""

    elif key == ord("s"):
        if sentence:
            engine.say(sentence)
            engine.runAndWait()

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()