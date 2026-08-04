import cv2
import mediapipe as mp
import os

# -------- SETTINGS --------
gesture_name = "B"      # Change this to B, C, D... later
images_to_collect = 300
# --------------------------

dataset_path = os.path.join("dataset", gesture_name)

if not os.path.exists(dataset_path):
    os.makedirs(dataset_path)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

count = len(os.listdir(dataset_path))

print(f"Collecting images for gesture: {gesture_name}")

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

    cv2.putText(
        frame,
        f"Images : {count}/{images_to_collect}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("Collect Dataset", frame)

    key = cv2.waitKey(1)

    if key == ord("s"):

        filename = os.path.join(dataset_path, f"{count}.jpg")

        cv2.imwrite(filename, frame)

        count += 1

        print("Saved:", filename)

    if key == ord("q"):
        break

    if count >= images_to_collect:
        print("Collection completed!")
        break

cap.release()
cv2.destroyAllWindows()