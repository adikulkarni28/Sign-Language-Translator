import cv2
import mediapipe as mp
import pandas as pd
import joblib

# Load model
model = joblib.load("gesture_model.pkl")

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

cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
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

    cv2.imshow("Sentence Builder", frame)

    key = cv2.waitKey(1)

    # SPACE = Add gesture

    if key == 32:

        if prediction != "" and prediction != last_prediction:

            sentence += prediction

            last_prediction = prediction

    # BACKSPACE

    elif key == 8:

        sentence = sentence[:-1]

    # C = Clear

    elif key == ord("c"):

        sentence = ""

    # Q = Quit

    elif key == ord("q"):

        break

cap.release()

cv2.destroyAllWindows()