import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(max_num_hands=2)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:

            h, w, _ = frame.shape

            for id, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)

                # 🎨 SAME STYLE COLORS AS YOUR IMAGE
                if id < 5:
                    color = (255, 0, 255)   # purple (thumb)
                elif id < 9:
                    color = (0, 255, 255)   # yellow (index)
                elif id < 13:
                    color = (0, 255, 0)     # green (middle)
                elif id < 17:
                    color = (255, 0, 0)     # blue (ring)
                else:
                    color = (0, 0, 255)     # red (pinky)

                cv2.circle(frame, (cx, cy), 6, color, -1)

            # connections (light gray)
            for connection in mp_hands.HAND_CONNECTIONS:
                start = connection[0]
                end = connection[1]

                x1 = int(hand_landmarks.landmark[start].x * w)
                y1 = int(hand_landmarks.landmark[start].y * h)

                x2 = int(hand_landmarks.landmark[end].x * w)
                y2 = int(hand_landmarks.landmark[end].y * h)

                cv2.line(frame, (x1, y1), (x2, y2), (200, 200, 200), 2)

    cv2.imshow("Color Hand", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()