import cv2
import mediapipe as mp
import os
import numpy as np
import pandas as pd

# ------------------ SETTINGS ------------------
DATASET_PATH = "dataset"
OUTPUT = "dataset.csv"
MAX_FRAMES = 30
STRIDE = 5

# ------------------ AUTO LABEL MAP ------------------
labels = sorted(os.listdir(DATASET_PATH))
label_map = {label.strip().lower(): idx for idx, label in enumerate(labels)}

print("🎯 Label Map:", label_map)

# ------------------ MEDIAPIPE ------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

data = []

# ------------------ PROCESS ------------------
for label in labels:

    label_clean = label.strip().lower()
    label_path = os.path.join(DATASET_PATH, label)

    if not os.path.isdir(label_path):
        continue

    for video in os.listdir(label_path):

        video_path = os.path.join(label_path, video)
        cap = cv2.VideoCapture(video_path)

        frames = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Flip frame
            frame = cv2.flip(frame, 1)

            # Blur for stable detection
            frame = cv2.GaussianBlur(frame, (5, 5), 0)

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

                    # Normalize coordinates
                    coords = np.array(coords)
                    coords = coords - np.min(coords)
                    coords = coords / (np.max(coords) + 1e-6)
                    coords = coords.tolist()

                    if handedness.classification[0].label == "Left":
                        left_hand = coords
                    else:
                        right_hand = coords

            # Hand presence flags
            left_present = 1 if sum(left_hand) > 0 else 0
            right_present = 1 if sum(right_hand) > 0 else 0

            frame_data = left_hand + right_hand + [left_present, right_present]

            # Replace empty frame with previous frame
            if sum(frame_data) == 0 and len(frames) > 0:
                frame_data = frames[-1]

            frames.append(frame_data)

        cap.release()

        # ❌ Skip very small videos
        if len(frames) < 10:
            print(f"❌ Skipped (too small): {video_path}")
            continue

        # ❌ Skip noisy videos
        zero_count = sum(1 for f in frames if sum(f) == 0)
        if zero_count / len(frames) > 0.4:
            print(f"❌ Skipped (too many empty frames): {video_path}")
            continue

        # Pad frames
        if len(frames) < MAX_FRAMES:
            while len(frames) < MAX_FRAMES:
                frames.append(frames[-1])

        # Generate sequences
        for i in range(0, len(frames) - MAX_FRAMES + 1, STRIDE):
            seq = frames[i:i + MAX_FRAMES]

            sequence = np.array(seq).flatten()
            label_value = label_map[label_clean]

            data.append(list(sequence) + [label_value])

        print(f"✅ Processed: {video_path}")

# ------------------ SAVE ------------------
df = pd.DataFrame(data)
df.to_csv(OUTPUT, index=False)

print("\n🎯 Dataset saved as dataset.csv")