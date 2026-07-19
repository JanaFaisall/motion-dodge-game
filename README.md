# Motion Dodge Game 🎮

A quick computer vision game created during a hackathon by a team of four.

The player moves in front of the webcam to control the character and dodge the falling balls. The game supports both single-player and two-player modes, keeps track of scores, and experiments with IoU-based collision learning during gameplay.

---

## 🎮 Game Preview

![Color Ball Game Main Menu](README_IMAGES/main-menu.png)

---

## ✨ Features

- Webcam-based motion control
- Single-player and two-player modes
- Falling-ball collision game
- Score and high-score tracking
- Automatic IoU threshold learning
- CSV and JSON metric export
- Colorful pixel-style interface

---

## 🛠️ Built With

- Python
- OpenCV
- NumPy

---

## ▶️ How to Run

### 1. Install the required libraries

```bash
pip install opencv-python numpy
```

### 2. Run the game

```bash
python motion-dodge-game.py
```

Make sure your webcam is connected and camera access is allowed.

---

## 🎮 Controls

- Move your body in front of the webcam to control the player
- `P` — Save collision metrics
- `R` — Play again
- `M` — Return to the main menu
- `Q` or `ESC` — Exit the game

---

## 👩‍💻 Team

- Lujain
- Solaf
- Ghala
- Jana

---

## 📝 Note

This project was built as a fast hackathon prototype for learning, experimentation, and fun. It is not intended as a production-ready game.
