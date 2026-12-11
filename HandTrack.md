# HandTrack 🖐️🖱️

**HandTrack** is a simple computer vision project that uses your webcam to track hand movements in real time. It lets you control your computer's mouse cursor and click using basic hand gestures without touching a physical mouse.

---

## ✨ Features

* **Real-time Hand Tracking:** Detects and tracks your hand quickly using your webcam.
* **Touchless Mouse Control:** Move the cursor across the screen by moving your hand.
* **Gesture Clicking:** Perform mouse clicks using simple finger gestures.

---

## 🛠️ Requirements

Make sure you have **Python 3.8+** installed on your computer. You will also need the following libraries (update this list if your script uses different ones):

* `opencv-python`
* `mediapipe`
* `pyautogui` (or `pynput`)

---

## 🚀 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Omar-Abdelsamia/HandTrack.git
   cd HandTrack
   ```

2. **Install the required libraries:**
   ```bash
   pip install opencv-python mediapipe pyautogui
   ```
   *(Or if you have a `requirements.txt` file, run: `pip install -r requirements.txt`)*

---

## 🎮 How to Use

1. **Run the main script:**
   ```bash
   python main.py
   ```
   *(Replace `main.py` with the actual name of your Python file).*

2. **Position your hand:**
   * Sit in a well-lit area so the webcam can clearly see your hand.
   * Hold your hand up in front of the camera.

3. **Control the mouse:**
   * **Move Cursor:** Move your index finger (or hand) in front of the camera to move the mouse pointer.
   * **Left Click:** Bring your index finger and thumb (or middle finger) together to trigger a click. *(Adjust this description based on the exact gesture in your code).*

4. **Exit the program:**
   * Press **`q`** or **`Esc`** on your keyboard while the camera window is active to stop the program safely.

---

## 📝 Notes for Friends

* Make sure no other app is using your webcam before running the script.
* If the cursor feels too fast or shaky, you can adjust the smoothing or sensitivity values directly in the code.
