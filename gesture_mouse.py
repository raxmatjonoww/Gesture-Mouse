"""
Hand Gesture Mouse Control
- Index finger (tip landmark 8) controls the mouse cursor.
- Thumb (4) + Index (8) pincing triggers a left click on pinch start.
- Smooth movement and click debounce included.

Run:
    python gesture_mouse.py
"""

import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
import math

# ----- Settings -----
SMOOTHING = 0.20          # 0 - instant, bigger = smoother/slower
CLICK_DIST_THRESHOLD = 40 # pixel distance (camera space) to consider a pinch -> click
CLICK_COOLDOWN = 0.35     # seconds between recognized clicks (debounce)
CAMERA_INDEX = 0          # 0 yoki 1 - agar birdan ortiq kamera bo'lsa almashtir

# ----- Init -----
pyautogui.FAILSAFE = False  # agar sichqonni burchakka tez tortsa exception chiqmasin
screen_w, screen_h = pyautogui.size()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(CAMERA_INDEX)
# Prefer a reasonable camera resolution for better mapping
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

prev_x, prev_y = 0, 0
cursor_x, cursor_y = 0, 0
last_click_time = 0
clicking = False

print("Boshlanmoqda — kamera ochildi. Qo'lingizni kameraga tuting.")
print("Index finger bilan harakatlaning, bosh barmoq bilan pinch qiling (yaqinlashtiring) — left click bo'ladi.")
print("Chiqish uchun ESC tugmasini bosing.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror so movement feels natural
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        lm = hand.landmark

        # Get pixel coords of index tip (8) and thumb tip (4) and middle tip (12)
        ix, iy = int(lm[8].x * w), int(lm[8].y * h)   # index fingertip
        tx, ty = int(lm[4].x * w), int(lm[4].y * h)   # thumb tip
        mx, my = int(lm[12].x * w), int(lm[12].y * h) # middle fingertip (optional)

        # Draw landmarks for feedback
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
        cv2.circle(frame, (ix, iy), 8, (0, 255, 0), cv2.FILLED)
        cv2.circle(frame, (tx, ty), 6, (255, 0, 255), cv2.FILLED)

        # Map camera (ix,iy) to screen coordinates
        # Note: lm.x is already normalized left->right (after flip) so map directly
        # We invert y because camera y grows downward but screen y also grows downward,
        # so simply scale.
        screen_x = np.interp(ix, [0, w], [0, screen_w])
        screen_y = np.interp(iy, [0, h], [0, screen_h])

        # Smooth movement
        cursor_x = prev_x + (screen_x - prev_x) * SMOOTHING
        cursor_y = prev_y + (screen_y - prev_y) * SMOOTHING

        # Move the mouse
        try:
            pyautogui.moveTo(screen_x, screen_y, _pause=False)
        except Exception:
            # In rare environments pyautogui.moveTo may fail; ignore
            pass

        prev_x, prev_y = cursor_x, cursor_y

        # Distance between thumb and index -> click detection
        dist = math.hypot(tx - ix, ty - iy)

        # Visual feedback: draw a line between thumb and index
        cv2.line(frame, (tx, ty), (ix, iy), (255, 0, 0), 2)
        cv2.putText(frame, f"D: {int(dist)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,200,200), 2)

        # Click logic: on transition from not-pinched -> pinched, click once
        now = time.time()
        if dist < CLICK_DIST_THRESHOLD:
            cv2.circle(frame, ((tx+ix)//2, (ty+iy)//2), 12, (0,0,255), cv2.FILLED)
            if (now - last_click_time) > CLICK_COOLDOWN:
                # perform left click
                pyautogui.click()
                last_click_time = now
                clicking = True
        else:
            clicking = False

    # Show frame
    cv2.imshow("Hand Gesture Mouse", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
