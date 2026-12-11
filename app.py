"""Step 3 - Real-time Sign Language to Text converter.

Hold a sign steady to type it. Keys:
  SPACE = add space   B = backspace   C = clear
  S     = speak text  W = save text   ESC = quit
"""
import os
import time
import threading
from collections import deque, Counter

import cv2
import joblib
import numpy as np
from utils import create_hands, extract_features, draw_hand

MODEL_PATH = os.path.join("model", "sign_model.pkl")
CONF_THRESHOLD = 0.6      # minimum prediction confidence
STABLE_FRAMES = 15        # same letter for this many frames -> typed
COOLDOWN = 1.0            # seconds before the same letter can repeat


def speak(text):
    def run():
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print("Text-to-speech unavailable:", e)
    threading.Thread(target=run, daemon=True).start()


def main():
    if not os.path.exists(MODEL_PATH):
        raise SystemExit("Model not found. Run collect_data.py then train_model.py first.")
    model = joblib.load(MODEL_PATH)

    cap = cv2.VideoCapture(0)
    hands = create_hands()
    history = deque(maxlen=STABLE_FRAMES)
    sentence = ""
    last_added, last_time = None, 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Could not read from webcam.")
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        current, conf = None, 0.0
        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0]
            hand_label = result.multi_handedness[0].classification[0].label
            draw_hand(frame, lm)
            probs = model.predict_proba([extract_features(lm, hand_label)])[0]
            idx = int(np.argmax(probs))
            conf = float(probs[idx])
            if conf >= CONF_THRESHOLD:
                current = model.classes_[idx]
        history.append(current)

        # Type the letter once it has been stable long enough
        if len(history) == STABLE_FRAMES and current is not None:
            top, n = Counter(history).most_common(1)[0]
            now = time.time()
            if top == current and n >= int(STABLE_FRAMES * 0.8):
                if top != last_added or now - last_time > COOLDOWN:
                    if top == "SPACE":
                        sentence += " "
                    elif top == "DELETE":
                        sentence = sentence[:-1]
                    else:
                        sentence += top
                    last_added, last_time = top, now
                    history.clear()
        if current is None:
            last_added = None  # lowering the hand allows repeating a letter

        # ---- UI ----
        cv2.rectangle(frame, (0, 0), (w, 50), (30, 30, 30), -1)
        label = f"Sign: {current}  ({conf * 100:.0f}%)" if current else "Sign: -"
        cv2.putText(frame, label, (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        cv2.rectangle(frame, (0, h - 90), (w, h), (255, 255, 255), -1)
        shown = sentence[-40:] if len(sentence) > 40 else sentence
        cv2.putText(frame, "Text: " + shown, (10, h - 52), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2)
        cv2.putText(frame, "SPACE=space  B=back  C=clear  S=speak  W=save  ESC=quit",
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)
        cv2.imshow("Sign Language to Text", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key == 32:
            sentence += " "
        elif key in (ord("b"), ord("B"), 8):
            sentence = sentence[:-1]
        elif key in (ord("c"), ord("C")):
            sentence = ""
        elif key in (ord("s"), ord("S")) and sentence.strip():
            speak(sentence)
        elif key in (ord("w"), ord("W")):
            with open("output.txt", "a", encoding="utf-8") as f:
                f.write(sentence + "\n")
            print("Saved to output.txt")

    cap.release()
    cv2.destroyAllWindows()
    print("Final text:", sentence)


if __name__ == "__main__":
    main()
