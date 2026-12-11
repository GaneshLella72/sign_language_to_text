# Sign Language to Text Converter

Real-time hand-sign recognition with a webcam. It uses **MediaPipe** to find 21 hand
landmarks, a **Random Forest** classifier to recognise the sign, and builds a sentence
letter by letter. The text can be spoken aloud (text-to-speech) or saved to a file.

## Features
- Real-time webcam recognition (A–Z, plus optional SPACE / DELETE gestures)
- Works with either hand, any position or distance from the camera
- Stability filter so letters are typed only when the sign is held steady
- Text-to-speech and save-to-file
- Train on your own signs (ASL, ISL or custom) in a few minutes

## Requirements
- Python **3.8 – 3.11** (recommended 3.10)
- A webcam

## Setup
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

## How to run
1. **Collect data** – `python collect_data.py`
   Show a sign and press its letter key; 100 samples are recorded per press.
   Press each key 2–3 times, moving your hand slightly, for better accuracy.
   Optional: key `1` records a SPACE gesture, key `2` a DELETE gesture.
2. **Train** – `python train_model.py` (prints accuracy, saves `model/sign_model.pkl`)
3. **Run the converter** – `python app.py`

| Key | Action |
|-----|--------|
| SPACE | add space |
| B | backspace |
| C | clear text |
| S | speak text |
| W | save text to output.txt |
| ESC | quit |

## Project structure
```
sign_language_to_text/
├── app.py            # real-time converter
├── collect_data.py   # record training data
├── train_model.py    # train the classifier
├── utils.py          # MediaPipe + feature extraction
├── requirements.txt
├── data/             # landmarks.csv (created)
└── model/            # sign_model.pkl (created)
```

## How it works
1. OpenCV reads webcam frames.
2. MediaPipe Hands detects 21 landmarks (x, y) on the hand.
3. Landmarks are made relative to the wrist, scaled, and mirrored for the left hand → 42 features.
4. A Random Forest predicts the letter with a confidence score.
5. A letter is added when it stays the same for 15 frames with confidence ≥ 60%.

## Notes
- Static signs only: letters with motion (J, Z in ASL) are best recorded as their end pose.
- Good, even lighting and a plain background improve accuracy.
- If `pip install mediapipe` fails, check that your Python version is 3.8–3.11.

## Future scope
- Dynamic word-level signs using LSTM on landmark sequences
- Word suggestions / auto-correct
- Web or mobile version
