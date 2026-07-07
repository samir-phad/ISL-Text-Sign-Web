import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model
import mediapipe as mp

# ------------------ LOAD MODEL ------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "isl_model.h5")
model = load_model(model_path, compile=False)

# ------------------ LABELS ------------------
labels = [
    "are you okay","cat","cow","good morning","happy","he","house",
    "how are you","i","i am fine","school","sorry","today","we","you"
]

# ------------------ MEDIAPIPE ------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils


# ------------------ FRAME GENERATOR ------------------
def generate_word_frames():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    print("Word Camera Opened:", cap.isOpened())

    if not cap.isOpened():
        print("❌ Camera not opened")
        return

    sequence = []
    predictions = []

    try:
        while True:
            success, frame = cap.read()

            # 🔥 Important fix
            if not success or frame is None:
                continue

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            left_hand = [0] * 63
            right_hand = [0] * 63

            if result.multi_hand_landmarks and result.multi_handedness:
                for hand_landmarks, handedness in zip(
                        result.multi_hand_landmarks,
                        result.multi_handedness):

                    coords = []
                    for lm in hand_landmarks.landmark:
                        coords.extend([lm.x, lm.y, lm.z])

                    coords = np.array(coords)
                    coords = coords - np.min(coords)
                    coords = coords / (np.max(coords) + 1e-6)
                    coords = coords.tolist()

                    if handedness.classification[0].label == "Left":
                        left_hand = coords
                    else:
                        right_hand = coords

                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            left_present = 1 if sum(left_hand) > 0 else 0
            right_present = 1 if sum(right_hand) > 0 else 0

            frame_data = left_hand + right_hand + [left_present, right_present]

            if sum(frame_data) == 0 and len(sequence) > 0:
                frame_data = sequence[-1]

            sequence.append(frame_data)

            if len(sequence) > 30:
                sequence.pop(0)

            # ------------------ PREDICTION ------------------
            text = "No Hand"

            if len(sequence) == 30:
                input_data = np.array(sequence).reshape(1, 30, 128)

                res = model.predict(input_data, verbose=0)[0]
                predicted_class = np.argmax(res)

                predictions.append(predicted_class)

                if len(predictions) > 10:
                    predictions.pop(0)

                final_pred = max(set(predictions), key=predictions.count)
                confidence = res[final_pred]

                if confidence > 0.6:
                    text = f"{labels[final_pred]} ({confidence:.2f})"
                else:
                    text = "Detecting..."

            # ------------------ DISPLAY TEXT ------------------
            cv2.putText(frame, text,
                        (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2)

            # ------------------ STREAM FIX ------------------
            ret, buffer = cv2.imencode('.jpg', frame)

            if not ret:
                continue  # 🔥 avoid orange screen

            frame_bytes = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    except Exception as e:
        print("🔥 Error:", e)

    finally:
        cap.release()