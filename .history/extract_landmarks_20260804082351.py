import cv2
import mediapipe as mp
import os
import pandas as pd

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True)

dataset_path = "dataset"

data = []

labels = []

for label in os.listdir(dataset_path):

    folder = os.path.join(dataset_path, label)

    if not os.path.isdir(folder):
        continue

    print("Reading:", label)

    for image_name in os.listdir(folder):

        image_path = os.path.join(folder, image_name)

        image = cv2.imread(image_path)

        if image is None:
            continue

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        result = hands.process(rgb)

        if result.multi_hand_landmarks:

            hand = result.multi_hand_landmarks[0]

            landmarks = []

            for lm in hand.landmark:

                landmarks.append(lm.x)
                landmarks.append(lm.y)
                landmarks.append(lm.z)

            data.append(landmarks)

            labels.append(label)

print("Total Samples:", len(data))

columns = []

for i in range(21):

    columns.append(f"x{i}")
    columns.append(f"y{i}")
    columns.append(f"z{i}")

df = pd.DataFrame(data, columns=columns)

df["label"] = labels

df.to_csv("landmarks.csv", index=False)

print("landmarks.csv created successfully!")