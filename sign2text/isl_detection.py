import cv2
import mediapipe as mp
import copy
import itertools
from tensorflow import keras
import numpy as np
import pandas as pd
import string
from collections import deque

# ------------------ SETTINGS ------------------
prediction_history = deque(maxlen=10)
label = ""

# load trained model
model = keras.models.load_model("sign2text/model.h5",compile=False)

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands

# labels
alphabet = ['1','2','3','4','5','6','7','8','9']
alphabet += list(string.ascii_uppercase)

# ------------------ FUNCTIONS ------------------

def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_point = []

    for _, landmark in enumerate(landmarks.landmark):
        x = min(int(landmark.x * image_width), image_width - 1)
        y = min(int(landmark.y * image_height), image_height - 1)
        landmark_point.append([x, y])

    return landmark_point


def pre_process_landmark(landmark_list):
    temp = copy.deepcopy(landmark_list)

    # make relative
    base_x, base_y = temp[0][0], temp[0][1]
    for i in range(len(temp)):
        temp[i][0] -= base_x
        temp[i][1] -= base_y

    # flatten
    temp = list(itertools.chain.from_iterable(temp))

    # normalize
    max_value = max(list(map(abs, temp)))
    temp = [n / max_value for n in temp]

    return temp

# ------------------ CAMERA ------------------

# Use 0 for laptop camera OR IP cam link
# ------------------ CAMERA ------------------

cap = cv2.VideoCapture(0)  # 👈 your DroidCam IP



cap.set(3, 640)  # width
cap.set(4, 480)  # height

with mp_hands.Hands(
    model_complexity=0,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as hands:

    while cap.isOpened():
        success, image = cap.read()

        if not success:
            print("Ignoring empty frame")
            continue

        image = cv2.flip(image, 1)

        # improve performance
        image.flags.writeable = False
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        image.flags.writeable = True
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        debug_image = copy.deepcopy(image)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:

                # get landmarks
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                processed = pre_process_landmark(landmark_list)

                # draw hand
                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )

                # prediction
                df = pd.DataFrame(processed).transpose()
                predictions = model.predict(df, verbose=0)

                confidence = np.max(predictions)
                predicted_class = np.argmax(predictions)

                # apply threshold + smoothing
                if confidence > 0.8:
                    prediction_history.append(predicted_class)

                    final_prediction = max(set(prediction_history),
                                           key=prediction_history.count)

                    label = alphabet[final_prediction]
                else:
                    label = "..."

                # display result
                cv2.putText(image, f"{label} ({confidence:.2f})",
                            (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.2,
                            (0, 0, 255),
                            3)

                print("Prediction:", label, "Confidence:", confidence)
                print("------------------------")

        # show window
        cv2.imshow("ISL Detector (Improved)", image)

        if cv2.waitKey(5) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
