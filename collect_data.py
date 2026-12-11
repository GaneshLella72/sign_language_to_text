"""Step 1 - Collect training data from your webcam.

Show a sign, then press its letter key (A-Z) to record samples.
Each key press records SAMPLES_PER_PRESS frames.
Special labels: press 1 for SPACE, 2 for DELETE (optional gestures).
Press ESC to quit. Data is appended to data/landmarks.csv
"""
import os
import csv
import cv2
from utils import create_hands, extract_features, draw_hand, NUM_FEATURES

DATA_DIR = "data"
CSV_PATH = os.path.join(DATA_DIR, "landmarks.csv")
SAMPLES_PER_PRESS = 100
SPECIAL_KEYS = {ord("1"): "SPACE", ord("2"): "DELETE"}


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    new_file = not os.path.exists(CSV_PATH)
    f = open(CSV_PATH, "a", newline="")
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["label"] + [f"f{i}" for i in range(NUM_FEATURES)])

    cap = cv2.VideoCapture(0)
    hands = create_hands()
    recording_label, remaining = None, 0
    counts = {}

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Could not read from webcam.")
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0]
            hand_label = result.multi_handedness[0].classification[0].label
            draw_hand(frame, lm)
            if remaining > 0:
                writer.writerow([recording_label] + list(extract_features(lm, hand_label)))
                remaining -= 1
                counts[recording_label] = counts.get(recording_label, 0) + 1

        status = (f"Recording '{recording_label}': {remaining} left" if remaining > 0
                  else "Show a sign and press its key (A-Z, 1=SPACE, 2=DELETE). ESC = quit")
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(frame, status, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y = 70
        for k in sorted(counts):
            cv2.putText(frame, f"{k}: {counts[k]}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            y += 20
        cv2.imshow("Collect Data", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if remaining == 0:
            if ord("a") <= key <= ord("z"):
                recording_label, remaining = chr(key).upper(), SAMPLES_PER_PRESS
            elif key in SPECIAL_KEYS:
                recording_label, remaining = SPECIAL_KEYS[key], SAMPLES_PER_PRESS

    f.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved data to {CSV_PATH}")


if __name__ == "__main__":
    main()
