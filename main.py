import cv2
import mediapipe as mp
import numpy as np
import time
import pygame
import os
from collections import deque

# ----------------------------
# CONFIG
# ----------------------------
MEME_DURATION = 3.5
COOLDOWN = 3.0
STARE_THRESHOLD_SEC = 2.0
STABILITY_MOVEMENT = 0.01
CHIN_TOUCH_DIST = 0.045
FPS_TARGET = 20
CAMERA_ID = 0

ASSETS = {
    "chin": "monkey_img/img1.jpg",
    "thumbs": "monkey_img/img2.jpg",
    "stare": "monkey_img/img3.jpg",
    "tongue": "monkey_img/img4.jpg",
    "sound": "sound/track1.mp3",
}

CAPTIONS = {
    "chin": "Thinking about me sweetiee!",
    "thumbs": "I love your smile babyy!",
    "stare": "Nigga want some heeee 👀",
    "tongue": "Ehh yo fellow patner 🐒"
}

# ----------------------------
# UTILS
# ----------------------------
def load_image_safe(path, height):
    img = cv2.imread(path)
    if img is None:
        img = np.zeros((height, int(height * 1.33), 3), dtype=np.uint8)
        cv2.putText(img, "Missing: " + os.path.basename(path), (10, height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 180, 255), 2, cv2.LINE_AA)
    return img

def normalized_distance(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

# ----------------------------
# AUDIO
# ----------------------------
pygame.mixer.init()
def play_sound_nonblocking(path):
    try:
        pygame.mixer.music.load(path)
        pygame.mixer.music.play(-1)
    except Exception as e:
        print("Audio error:", e)

def stop_sound():
    try:
        pygame.mixer.music.stop()
    except:
        pass

# ----------------------------
# MEDIAPIPE INIT
# ----------------------------
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

face_mesh = mp_face.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Important landmark indices
NOSE_IDX = 1
CHIN_IDX = 152
LEFT_EYE_UP = 386
LEFT_EYE_LOW = 374
RIGHT_EYE_UP = 159
RIGHT_EYE_LOW = 145
UPPER_LIP = 13
LOWER_LIP = 14

# ----------------------------
# STATE
# ----------------------------
last_trigger_time = -999
state_showing_meme = False
meme_show_end = 0.0
current_meme = None
current_caption = ""
nose_x_history = deque(maxlen=12)
stare_start = None
nose_prev = None

# ----------------------------
# DETECTION HELPERS
# ----------------------------
def is_index_touching_chin(hand_landmarks, face_landmarks):
    try:
        if not hand_landmarks:
            return False
        hand = hand_landmarks[0]
        idx_tip = hand.landmark[8]
        chin = face_landmarks[CHIN_IDX]
        d = normalized_distance((idx_tip.x, idx_tip.y), (chin.x, chin.y))
        return d < CHIN_TOUCH_DIST
    except Exception:
        return False

def is_thumbs_up(hand_landmarks):
    try:
        if not hand_landmarks:
            return False
        hand = hand_landmarks[0]
        lm = hand.landmark
        thumb_tip = lm[4]
        other_tips = [lm[8], lm[12], lm[16], lm[20]]
        thumb_higher = all(thumb_tip.y < t.y - 0.02 for t in other_tips)
        curled = True
        pip_idxs = [6, 10, 14, 18]
        for tip, pip_idx in zip(other_tips, pip_idxs):
            pip = lm[pip_idx]
            if tip.y < pip.y - 0.01:
                curled = False
                break
        return thumb_higher and curled
    except Exception:
        return False

def is_tongue_and_shake(face_landmarks, nose_x_history):
    try:
        if face_landmarks is None:
            return False
        up = face_landmarks[UPPER_LIP].y
        low = face_landmarks[LOWER_LIP].y
        mouth_open = (low - up) > 0.045
        if len(nose_x_history) >= 8:
            xs = np.array(nose_x_history)
            mean_x = xs.mean()
            diffs = xs - mean_x
            signs = np.sign(diffs)
            sign_changes = np.sum(signs[:-1] * signs[1:] < 0)
            shake = sign_changes >= 2
            return mouth_open and shake
        else:
            return False
    except Exception:
        return False

def is_staring(face_landmarks):
    global stare_start, nose_prev
    try:
        if face_landmarks is None:
            stare_start = None
            return False
        nose = face_landmarks[NOSE_IDX]
        if nose_prev is None:
            nose_prev = (nose.x, nose.y)
        dx = normalized_distance((nose.x, nose.y), nose_prev)
        nose_prev = (nose.x, nose.y)
        left_open = face_landmarks[LEFT_EYE_LOW].y - face_landmarks[LEFT_EYE_UP].y
        right_open = face_landmarks[RIGHT_EYE_LOW].y - face_landmarks[RIGHT_EYE_UP].y
        eyes_open = (left_open > 0.006) or (right_open > 0.006)
        if dx < STABILITY_MOVEMENT and eyes_open:
            if stare_start is None:
                stare_start = time.time()
            else:
                if time.time() - stare_start >= STARE_THRESHOLD_SEC:
                    stare_start = None
                    return True
        else:
            stare_start = None
            return False
    except Exception:
        stare_start = None
        return False

# ----------------------------
# DISPLAY HELPERS
# ----------------------------
def compose_split_screen(frame, meme_img, caption=""):
    h = frame.shape[0]
    mh, mw = meme_img.shape[:2]
    scale = h / mh
    new_w = int(mw * scale)
    meme_resized = cv2.resize(meme_img, (new_w, h))
    sep = np.zeros((h, 8, 3), dtype=np.uint8)
    for i in range(sep.shape[1]):
        alpha = i / (sep.shape[1] - 1)
        sep[:, i, :] = (np.ones(3) * int(180 * alpha)).astype(np.uint8)
    composed = np.hstack((frame, sep, meme_resized))
    if caption:
        overlay = composed.copy()
        text = caption
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = 0.9
        thickness = 2
        (tw, th), _ = cv2.getTextSize(text, font, fs, thickness)
        x_start = frame.shape[1] + sep.shape[1] + max(10, (meme_resized.shape[1] - tw)//2)
        y_start = 40
        cv2.rectangle(overlay, (x_start-8, y_start-28), (x_start + tw + 8, y_start + 8), (0,0,0), -1)
        alpha = 0.5
        cv2.addWeighted(overlay, alpha, composed, 1 - alpha, 0, composed)
        cv2.putText(composed, text, (x_start, y_start), font, fs, (255,255,255), thickness, cv2.LINE_AA)
    return composed

# ----------------------------
# MAIN LOOP
# ----------------------------
def main():
    global last_trigger_time, state_showing_meme, meme_show_end, current_meme, current_caption
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Starting camera. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        # 🔄 Flip the frame horizontally (mirror effect)
        frame = cv2.flip(frame, 1)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results_hands = hands.process(frame_rgb)
        results_face = face_mesh.process(frame_rgb)

        face_landmarks = None
        if results_face.multi_face_landmarks:
            face_landmarks = results_face.multi_face_landmarks[0].landmark

        hand_landmarks_list = results_hands.multi_hand_landmarks if results_hands.multi_hand_landmarks else []

        if face_landmarks:
            nose = face_landmarks[NOSE_IDX]
            nose_x_history.append(nose.x)

        # 🖐️ Draw full hand landmarks
        display_frame = frame.copy()
        if hand_landmarks_list:
            for handLM in hand_landmarks_list:
                mp_drawing.draw_landmarks(
                    display_frame,
                    handLM,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(0, 200, 255), thickness=2)
                )

        now = time.time()
        triggered = None

        if not state_showing_meme and (now - last_trigger_time) >= COOLDOWN:
            if face_landmarks and hand_landmarks_list and is_index_touching_chin(hand_landmarks_list, face_landmarks):
                triggered = "chin"
            elif hand_landmarks_list and is_thumbs_up(hand_landmarks_list):
                triggered = "thumbs"
            elif face_landmarks and is_tongue_and_shake(face_landmarks, nose_x_history):
                triggered = "tongue"
            elif face_landmarks and is_staring(face_landmarks):
                triggered = "stare"

            if triggered:
                current_meme = ASSETS[triggered]
                current_caption = CAPTIONS.get(triggered, "")
                last_trigger_time = now
                state_showing_meme = True
                meme_show_end = now + MEME_DURATION
                play_sound_nonblocking(ASSETS["sound"])
                print(f"Triggered: {triggered}")

        if state_showing_meme:
            meme_img = load_image_safe(current_meme, display_frame.shape[0])
            split = compose_split_screen(display_frame, meme_img, caption=current_caption)
            cv2.imshow("Meme Reaction", split)
            if time.time() >= meme_show_end:
                state_showing_meme = False
                stop_sound()
        else:
            cv2.imshow("Meme Reaction", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    stop_sound()
    pygame.mixer.quit()

if __name__ == "__main__":
    main()
