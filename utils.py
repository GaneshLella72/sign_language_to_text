"""Shared helpers: hand detection and landmark normalisation."""
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

NUM_FEATURES = 42  # 21 landmarks x (x, y)


def create_hands(max_hands=1):
    return mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=max_hands,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )


def extract_features(hand_landmarks, handedness_label="Right"):
    """Turn 21 landmarks into a 42-value vector that does not depend on
    where the hand is in the frame, how big it is, or which hand it is."""
    pts = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark], dtype=np.float32)
    pts -= pts[0]                      # wrist becomes the origin
    if handedness_label == "Left":     # mirror left hand so both hands match
        pts[:, 0] *= -1
    scale = np.max(np.abs(pts))
    if scale > 0:
        pts /= scale
    return pts.flatten()


def draw_hand(frame, hand_landmarks):
    mp_draw.draw_landmarks(
        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
        mp_styles.get_default_hand_landmarks_style(),
        mp_styles.get_default_hand_connections_style(),
    )
