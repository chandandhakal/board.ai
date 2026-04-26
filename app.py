import cv2
import mediapipe as mp
import numpy as np
import time

# ================= CAMERA =================
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# ================= MEDIAPIPE =================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)

# ================= CANVAS =================
canvas = np.zeros((720, 1280, 3), np.uint8)

# ================= STATE =================
draw_color = (255, 255, 255)
brush = 6
eraser = 50
xp, yp = None, None
fist_start = None

colors = [(255, 255, 255), (0, 0, 255), (0, 255, 0), (255, 0, 0)]

# ================= FUNCTIONS =================
def draw_toolbar(img):
    cv2.rectangle(img, (0, 0), (1280, 80), (30, 30, 30), -1)
    x = 50
    for c in colors:
        cv2.rectangle(img, (x, 10), (x + 80, 70), c, -1)
        x += 120
    cv2.putText(img, "INDEX Draw | I+M Color | T+I Erase | FIST Hold Clear",
                (520, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

def fingers_up(hand):
    lm = hand.landmark
    return [
        lm[4].x > lm[3].x,        # Thumb
        lm[8].y < lm[6].y,        # Index
        lm[12].y < lm[10].y,      # Middle
        lm[16].y < lm[14].y,      # Ring
        lm[20].y < lm[18].y       # Pinky
    ]

def pointer_position(hand):
    lm = hand.landmark
    # If palm facing camera, use middle finger tip
    if lm[17].x < lm[5].x:
        return int(lm[12].x * 1280), int(lm[12].y * 720)
    # Otherwise use index tip
    return int(lm[8].x * 1280), int(lm[8].y * 720)

def clear_canvas():
    global canvas
    canvas = np.zeros((720, 1280, 3), np.uint8)

# ================= MAIN LOOP =================
cv2.namedWindow("AI Modeling Board", cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)

    draw_toolbar(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    if res.multi_hand_landmarks:
        hand = res.multi_hand_landmarks[0]
        mp.solutions.drawing_utils.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        f = fingers_up(hand)
        px, py = pointer_position(hand)

        # -------- DRAW --------
        if f == [False, True, False, False, False]:
            if xp is None:
                xp, yp = px, py
            cv2.line(canvas, (xp, yp), (px, py), draw_color, brush)
            xp, yp = px, py

        # -------- COLOR SELECT --------
        elif f == [False, True, True, False, False]:
            xp = None
            if py < 80:
                idx = px // 120
                if idx < len(colors):
                    draw_color = colors[idx]

        # -------- ERASER --------
        elif f == [True, True, False, False, False]:
            cv2.circle(canvas, (px, py), eraser, (0, 0, 0), -1)
            xp = None

        else:
            xp = None

        # -------- CLEAR (FIST HOLD) --------
        if f == [False, False, False, False, False]:
            if fist_start is None:
                fist_start = time.time()
            elif time.time() - fist_start > 2.5:
                clear_canvas()
                fist_start = None
        else:
            fist_start = None

    # -------- MERGE CANVAS --------
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, inv)
    frame = cv2.bitwise_or(frame, canvas)

    cv2.imshow("AI Modeling Board", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
