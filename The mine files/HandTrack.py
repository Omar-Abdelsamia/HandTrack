"""
Scanner.py - التحكم بالماوس بإشارات اليد (MediaPipe Tasks + PyAutoGUI)

التثبيت:
    pip install opencv-python mediapipe numpy
    (على Windows لا تحتاج أي مكتبة إضافية. على Linux/macOS: pip install pyautogui)

الملفات المطلوبة بجانب هذا السكربت:
    hand_landmarker.task
    pose_landmarker_lite.task

الإشارات (اليد المرفوعة للأعلى، الكف تواجه الكاميرا):
    السبابة وحدها مرفوعة ........ تحريك المؤشر
    قرص (إبهام + سبابة) ......... نقرة يسار
    قرص مع الاستمرار ............ سحب وإفلات (Drag)
    قرص (إبهام + وسطى) ......... نقرة يمين
    السبابة + الوسطى مرفوعتان .. تمرير (Scroll) بتحريك اليد للأعلى/الأسفل

الاختصارات:
    q  خروج
    m  تشغيل/إيقاف التحكم بالماوس
    b  إظهار/إخفاء تتبع الجسم (يستهلك أداء)

أمان: حرّك الماوس الحقيقي لزاوية الشاشة العليا اليسرى لإيقاف البرنامج فوراً.
"""

import math
import os
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe import Image as MpImage

# ==================== الإعدادات (عدّلها حسب رغبتك) ====================
CAM_INDEX = 0
CAM_WIDTH, CAM_HEIGHT = 640, 480

# المنطقة الفعالة داخل الكاميرا (نسب). تصغيرها = حركة يد أقل للوصول لحواف الشاشة
MARGIN_X = 0.15
MARGIN_TOP = 0.10
MARGIN_BOTTOM = 0.35

SMOOTHING = 5.0          # أكبر = أنعم لكن أبطأ
PINCH_ON = 0.28          # نسبة القرص لبدء الضغط
PINCH_OFF = 0.42         # نسبة لإنهاء الضغط (hysteresis لمنع الارتجاف)
DRAG_HOLD_SEC = 0.35     # مدة القرص قبل أن يتحول لسحب
RIGHT_CLICK_COOLDOWN = 0.6
SCROLL_GAIN = 2.5
SCROLL_DEADZONE_PX = 3


# ==================== التحكم بالماوس (بدون مكتبات خارجية على Windows) ====================
class _WindowsMouse:
    LEFTDOWN, LEFTUP, RIGHTDOWN, RIGHTUP, WHEEL = 0x0002, 0x0004, 0x0008, 0x0010, 0x0800

    def __init__(self):
        import ctypes
        from ctypes import wintypes
        self._ctypes = ctypes
        self._pt = wintypes.POINT
        self.u = ctypes.windll.user32
        try:
            self.u.SetProcessDPIAware()  # إحداثيات صحيحة مع تكبير الشاشة
        except Exception:
            pass

    def size(self):
        return self.u.GetSystemMetrics(0), self.u.GetSystemMetrics(1)

    def move(self, x, y):
        self.u.SetCursorPos(int(x), int(y))

    def down(self):
        self.u.mouse_event(self.LEFTDOWN, 0, 0, 0, 0)

    def up(self):
        self.u.mouse_event(self.LEFTUP, 0, 0, 0, 0)

    def click(self):
        self.down()
        self.up()

    def right_click(self):
        self.u.mouse_event(self.RIGHTDOWN, 0, 0, 0, 0)
        self.u.mouse_event(self.RIGHTUP, 0, 0, 0, 0)

    def scroll(self, amount):
        self.u.mouse_event(self.WHEEL, 0, 0, int(amount), 0)

    def at_corner(self):
        p = self._pt()
        self.u.GetCursorPos(self._ctypes.byref(p))
        return p.x <= 1 and p.y <= 1


class _PyAutoGuiMouse:
    def __init__(self):
        import pyautogui
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0
        self.p = pyautogui

    def size(self):
        s = self.p.size()
        return s.width, s.height

    def move(self, x, y):
        self.p.moveTo(int(x), int(y), _pause=False)

    def down(self):
        self.p.mouseDown()

    def up(self):
        self.p.mouseUp()

    def click(self):
        self.p.click()

    def right_click(self):
        self.p.click(button="right")

    def scroll(self, amount):
        self.p.scroll(int(amount))

    def at_corner(self):
        x, y = self.p.position()
        return x <= 1 and y <= 1


def _make_mouse():
    if os.name == "nt":
        return _WindowsMouse()
    try:
        return _PyAutoGuiMouse()
    except ImportError:
        raise SystemExit("على Linux/macOS ثبّت المكتبة: pip install pyautogui")


mouse = _make_mouse()

# ==================== الموديلات ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BaseOptions = python.BaseOptions
RunningMode = vision.RunningMode

pose_landmarker = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=os.path.join(BASE_DIR, "pose_landmarker_lite.task")),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
    )
)
hand_landmarker = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=os.path.join(BASE_DIR, "hand_landmarker.task")),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28),
]

SCREEN_W, SCREEN_H = mouse.size()


# ==================== أدوات مساعدة ====================
def to_px(lm, w, h):
    return np.array([lm.x * w, lm.y * h])


def dist(a, b):
    return float(np.linalg.norm(a - b))


class MouseState:
    def __init__(self):
        self.enabled = True
        self.cur_x = SCREEN_W / 2
        self.cur_y = SCREEN_H / 2
        self.pinching = False
        self.pinch_start = 0.0
        self.dragging = False
        self.right_pinched = False
        self.last_right_click = 0.0
        self.prev_scroll_y = None
        self.mode = "IDLE"

    def move_cursor(self, nx, ny):
        tx = np.interp(nx, [MARGIN_X, 1 - MARGIN_X], [0, SCREEN_W])
        ty = np.interp(ny, [MARGIN_TOP, 1 - MARGIN_BOTTOM], [0, SCREEN_H])
        self.cur_x += (tx - self.cur_x) / SMOOTHING
        self.cur_y += (ty - self.cur_y) / SMOOTHING
        x = int(np.clip(self.cur_x, 5, SCREEN_W - 5))
        y = int(np.clip(self.cur_y, 5, SCREEN_H - 5))
        mouse.move(x, y)

    def release_all(self):
        if self.dragging:
            mouse.up()
        self.pinching = False
        self.dragging = False
        self.right_pinched = False
        self.prev_scroll_y = None

    def update(self, lm, w, h, now):
        """lm: قائمة 21 نقطة لليد. تُنفّذ الإشارات وتعيد اسم الوضع الحالي."""
        pts = [to_px(p, w, h) for p in lm]
        hand_size = max(dist(pts[0], pts[9]), 1.0)

        left_ratio = dist(pts[4], pts[8]) / hand_size    # إبهام-سبابة
        right_ratio = dist(pts[4], pts[12]) / hand_size  # إبهام-وسطى

        index_up = pts[8][1] < pts[6][1]
        middle_up = pts[12][1] < pts[10][1]
        ring_up = pts[16][1] < pts[14][1]
        pinky_up = pts[20][1] < pts[18][1]

        # ---- القرص الأيسر مع hysteresis ----
        if self.pinching:
            left_pinch = left_ratio < PINCH_OFF
        else:
            left_pinch = left_ratio < PINCH_ON

        # ---- نقرة يمين (حافة صاعدة) ----
        right_pinch_now = right_ratio < PINCH_ON and not left_pinch
        if right_pinch_now and not self.right_pinched \
                and now - self.last_right_click > RIGHT_CLICK_COOLDOWN:
            mouse.right_click()
            self.last_right_click = now
        self.right_pinched = right_pinch_now

        # ---- نقر / سحب ----
        if left_pinch:
            if not self.pinching:
                self.pinching = True
                self.pinch_start = now
            if not self.dragging and now - self.pinch_start > DRAG_HOLD_SEC:
                mouse.down()
                self.dragging = True
            if self.dragging:
                self.move_cursor(lm[8].x, lm[8].y)
                return "DRAG"
            return "PINCH"   # المؤشر مجمّد حتى لا يهتز أثناء النقر
        elif self.pinching:
            self.pinching = False
            if self.dragging:
                mouse.up()
                self.dragging = False
            else:
                mouse.click()
            return "CLICK"

        # ---- تمرير ----
        if index_up and middle_up and not ring_up and not pinky_up \
                and right_ratio > 0.5:
            y = pts[8][1]
            if self.prev_scroll_y is not None:
                dy = self.prev_scroll_y - y   # للأعلى = موجب
                if abs(dy) > SCROLL_DEADZONE_PX:
                    mouse.scroll(int(dy * SCROLL_GAIN))
            self.prev_scroll_y = y
            return "SCROLL"
        self.prev_scroll_y = None

        # ---- تحريك ----
        if index_up and not middle_up:
            self.move_cursor(lm[8].x, lm[8].y)
            return "MOVE"

        return "IDLE"


# ==================== الرسم ====================
def draw_landmarks(frame, lms, connections, color_line, color_pt, radius):
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lms]
    for a, b in connections:
        if a < len(pts) and b < len(pts):
            cv2.line(frame, pts[a], pts[b], color_line, 2)
    for p in pts:
        cv2.circle(frame, p, radius, color_pt, -1)


def draw_active_region(frame):
    h, w = frame.shape[:2]
    cv2.rectangle(
        frame,
        (int(MARGIN_X * w), int(MARGIN_TOP * h)),
        (int((1 - MARGIN_X) * w), int((1 - MARGIN_BOTTOM) * h)),
        (255, 0, 255), 2,
    )


# ==================== التشغيل ====================
def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    if not cap.isOpened():
        print("تعذر فتح الكاميرا")
        return

    state = MouseState()
    show_body = False
    last_ts = -1
    prev_time = time.monotonic()
    fps = 0.0
    print("تم التشغيل... q خروج | m تشغيل/إيقاف الماوس | b إظهار الجسم")

    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                print("فشل في قراءة الكاميرا")
                break

            frame = cv2.flip(frame, 1)  # مرآة، لتكون الحركة طبيعية
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = MpImage(image_format=mp.ImageFormat.SRGB, data=rgb)

            now = time.monotonic()
            ts = int(now * 1000)
            if ts <= last_ts:
                ts = last_ts + 1
            last_ts = ts

            hand_result = hand_landmarker.detect_for_video(mp_image, ts)

            if show_body:
                pose_result = pose_landmarker.detect_for_video(mp_image, ts)
                for lms in pose_result.pose_landmarks or []:
                    draw_landmarks(frame, lms, POSE_CONNECTIONS,
                                   (0, 200, 0), (0, 255, 0), 4)

            mode = "NO HAND"
            if hand_result.hand_landmarks:
                lms = hand_result.hand_landmarks[0]
                draw_landmarks(frame, lms, HAND_CONNECTIONS,
                               (255, 200, 0), (255, 0, 0), 5)
                if state.enabled:
                    mode = state.update(lms, w, h, now)
                else:
                    mode = "PAUSED"
            else:
                state.release_all()
                if not state.enabled:
                    mode = "PAUSED"

            draw_active_region(frame)

            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            cv2.putText(frame, f"Mode: {mode}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(frame, f"FPS: {fps:.0f}  Mouse: {'ON' if state.enabled else 'OFF'}",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("Hand Mouse", frame)

            if mouse.at_corner():  # أمان: الماوس الحقيقي في الزاوية
                print("تم الإيقاف (الماوس في الزاوية)")
                break

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("m"):
                state.enabled = not state.enabled
                state.release_all()
            elif key == ord("b"):
                show_body = not show_body
    finally:
        state.release_all()
        cap.release()
        cv2.destroyAllWindows()
        pose_landmarker.close()
        hand_landmarker.close()


if __name__ == "__main__":
    main()
