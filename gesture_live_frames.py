
"""
Gesture Live Frames Prototype
=============================

Prototype ini meniru konsep video:
- Dua tangan membentuk area/frame preview.
- Posisi dua tangan menentukan posisi dan ukuran box.
- Gesture capture mengunci preview box menjadi frame permanen.
- Setiap capture menambahkan frame baru, bukan mengganti frame lama.
- Isi frame tetap LIVE dari kamera, lalu diberi filter visual.
- Kamera eksternal didukung lewat argument --camera.

"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


# ============================================================
# Type aliases
# ============================================================

Point = Tuple[int, int]
BBox = Tuple[int, int, int, int]  # x, y, w, h


# ============================================================
# Enum: style frame
# ============================================================

class VisualStyle(str, Enum):
    NORMAL = "normal"
    QUADTREE = "quadtree"
    POSTER_BLUE = "poster_blue"
    CYAN_POINTS = "cyan_points"


# ============================================================
# Dataclass: konfigurasi program
# ============================================================

@dataclass
class AppConfig:
    camera_index: int = 1
    width: int = 1280
    height: int = 720
    fps: int = 30

    mirror: bool = True

    min_detection_confidence: float = 0.60
    min_tracking_confidence: float = 0.60

    min_box_width: int = 80
    min_box_height: int = 80

    preview_smooth: float = 0.30

    open_ratio_min: float = 0.45
    capture_ratio_max: float = 0.32

    capture_hold_seconds: float = 0.10
    capture_cooldown_seconds: float = 0.65

    max_committed_frames: int = 8

    quadtree_max_depth: int = 6
    quadtree_min_size: int = 8
    quadtree_threshold: float = 18.0

    debug: bool = True


# ============================================================
# Dataclass: hasil pembacaan tangan
# ============================================================

@dataclass
class HandState:
    side: str                  # "left_screen" atau "right_screen"
    thumb_tip: Point
    index_tip: Point
    wrist: Point
    middle_mcp: Point
    anchor: Point
    pinch_ratio: float
    is_open: bool
    is_pinched: bool


# ============================================================
# Dataclass: frame yang sudah di-capture / committed
# ============================================================

@dataclass
class FrameObject:
    bbox: BBox
    style: VisualStyle
    created_at: float
    border_mode: str = "committed"
    source_mode: str = "live"


# ============================================================
# Utility functions
# ============================================================

def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(value, high))


def euclidean(a: Point, b: Point) -> float:
    ax, ay = a
    bx, by = b
    return float(np.hypot(ax - bx, ay - by))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def smooth_bbox(previous: Optional[BBox], current: BBox, amount: float) -> BBox:
    """
    amount:
        0.0 = tidak bergerak dari previous
        1.0 = langsung pakai current
    """
    if previous is None:
        return current

    px, py, pw, ph = previous
    cx, cy, cw, ch = current

    x = int(lerp(px, cx, amount))
    y = int(lerp(py, cy, amount))
    w = int(lerp(pw, cw, amount))
    h = int(lerp(ph, ch, amount))

    return x, y, w, h


def normalize_bbox(box: BBox, frame_w: int, frame_h: int) -> Optional[BBox]:
    """
    Memastikan bbox tetap berada di dalam frame kamera.
    Return None jika ukuran box terlalu kecil / tidak valid.
    """
    x, y, w, h = box

    x1 = clamp(x, 0, frame_w - 1)
    y1 = clamp(y, 0, frame_h - 1)
    x2 = clamp(x + w, 0, frame_w - 1)
    y2 = clamp(y + h, 0, frame_h - 1)

    nw = x2 - x1
    nh = y2 - y1

    if nw <= 1 or nh <= 1:
        return None

    return x1, y1, nw, nh


def pad_bbox(box: BBox, pad: int, frame_w: int, frame_h: int) -> Optional[BBox]:
    x, y, w, h = box
    return normalize_bbox((x - pad, y - pad, w + pad * 2, h + pad * 2), frame_w, frame_h)


# ============================================================
# Camera helpers
# ============================================================

def list_available_cameras(max_index: int = 3) -> List[int]:
    """
    Mengecek kamera yang tersedia.

    max_index dibuat kecil agar tidak lama.
    Di Windows, index kamera yang umum biasanya 0, 1, atau 2.
    """
    available = []

    for idx in range(max_index + 1):
        print(f"Mengecek kamera index {idx}...")

        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)

        if cap.isOpened():
            ret, frame = cap.read()

            if ret and frame is not None:
                available.append(idx)

        cap.release()

    return available


def open_camera(config: AppConfig) -> cv2.VideoCapture:
    """
    Membuka kamera.

    cv2.CAP_DSHOW dipakai karena di Windows biasanya lebih stabil
    untuk webcam USB dibanding backend default.
    """
    cap = cv2.VideoCapture(config.camera_index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        available = list_available_cameras(max_index=3)
        raise RuntimeError(
            f"Kamera index {config.camera_index} tidak bisa dibuka. "
            f"Index kamera yang terdeteksi: {available}. "
            f"Coba jalankan dengan --camera 0, --camera 1, atau --camera 2."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)
    cap.set(cv2.CAP_PROP_FPS, config.fps)

    return cap


# ============================================================
# MediaPipe hand detector
# ============================================================

class HandDetector:
    def __init__(self, config: AppConfig):
        self.config = config
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=1,
            min_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )

    def close(self) -> None:
        self.hands.close()

    @staticmethod
    def _landmark_to_point(landmark, frame_w: int, frame_h: int) -> Point:
        x = int(landmark.x * frame_w)
        y = int(landmark.y * frame_h)
        return x, y

    def detect(self, frame_bgr: np.ndarray) -> Tuple[Dict[str, HandState], Optional[object]]:
        """
        Return:
            hands_by_screen_side:
                "left_screen"  -> tangan yang muncul di sisi kiri layar
                "right_screen" -> tangan yang muncul di sisi kanan layar

        Kenapa tidak pakai label Left/Right dari MediaPipe?
        Karena saat frame di-mirror, label anatomis bisa membingungkan.
        Untuk framing visual, yang kita butuhkan adalah posisi kiri-kanan di layar.
        """
        frame_h, frame_w = frame_bgr.shape[:2]

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)

        detected: List[HandState] = []

        if not result.multi_hand_landmarks:
            return {}, result

        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark

            thumb_tip = self._landmark_to_point(lm[4], frame_w, frame_h)
            index_tip = self._landmark_to_point(lm[8], frame_w, frame_h)
            wrist = self._landmark_to_point(lm[0], frame_w, frame_h)
            middle_mcp = self._landmark_to_point(lm[9], frame_w, frame_h)

            hand_size = max(euclidean(wrist, middle_mcp), 1.0)
            pinch_distance = euclidean(thumb_tip, index_tip)
            pinch_ratio = pinch_distance / hand_size

            # Anchor: titik tengah antara ujung jempol dan telunjuk.
            # Ini cocok untuk gesture "membingkai" dengan dua tangan.
            anchor = (
                int((thumb_tip[0] + index_tip[0]) / 2),
                int((thumb_tip[1] + index_tip[1]) / 2),
            )

            is_open = pinch_ratio > self.config.open_ratio_min
            is_pinched = pinch_ratio < self.config.capture_ratio_max

            detected.append(
                HandState(
                    side="unknown",
                    thumb_tip=thumb_tip,
                    index_tip=index_tip,
                    wrist=wrist,
                    middle_mcp=middle_mcp,
                    anchor=anchor,
                    pinch_ratio=pinch_ratio,
                    is_open=is_open,
                    is_pinched=is_pinched,
                )
            )

        # Sort berdasarkan posisi anchor X di layar.
        detected.sort(key=lambda h: h.anchor[0])

        hands_by_side: Dict[str, HandState] = {}

        if len(detected) >= 1:
            detected[0].side = "left_screen"
            hands_by_side["left_screen"] = detected[0]

        if len(detected) >= 2:
            detected[1].side = "right_screen"
            hands_by_side["right_screen"] = detected[1]

        return hands_by_side, result

    def draw_landmarks(self, frame_bgr: np.ndarray, result: Optional[object]) -> None:
        if result is None or not result.multi_hand_landmarks:
            return

        for hand_landmarks in result.multi_hand_landmarks:
            self.mp_draw.draw_landmarks(
                frame_bgr,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
            )


# ============================================================
# Gesture interpreter
# ============================================================

class GestureState(Enum):
    IDLE = "idle"
    FRAMING = "framing"
    CAPTURE_HOLDING = "capture_holding"
    COOLDOWN = "cooldown"


class GestureInterpreter:
    """
    Mengubah data landmark tangan menjadi event:
    - preview box aktif
    - capture event aktif satu kali
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self.state = GestureState.IDLE

        self.preview_box: Optional[BBox] = None
        self.smoothed_preview_box: Optional[BBox] = None

        self.capture_started_at: Optional[float] = None
        self.last_capture_at: float = 0.0

    def compute_box_from_hands(self, hands: Dict[str, HandState], frame_w: int, frame_h: int) -> Optional[BBox]:
        left = hands.get("left_screen")
        right = hands.get("right_screen")

        if left is None or right is None:
            return None

        x1 = min(left.anchor[0], right.anchor[0])
        y1 = min(left.anchor[1], right.anchor[1])
        x2 = max(left.anchor[0], right.anchor[0])
        y2 = max(left.anchor[1], right.anchor[1])

        # Karena tangan biasanya berada di sudut/tepi frame,
        # tambahkan padding agar box lebih terasa seperti "area tangkapan".
        raw_w = x2 - x1
        raw_h = y2 - y1

        pad_x = int(raw_w * 0.08)
        pad_y = int(raw_h * 0.12)

        x1 -= pad_x
        x2 += pad_x
        y1 -= pad_y
        y2 += pad_y

        box = normalize_bbox((x1, y1, x2 - x1, y2 - y1), frame_w, frame_h)

        if box is None:
            return None

        x, y, w, h = box

        if w < self.config.min_box_width or h < self.config.min_box_height:
            return None

        return box

    def update(self, hands: Dict[str, HandState], frame_w: int, frame_h: int) -> Tuple[Optional[BBox], bool]:
        """
        Return:
            preview_box, capture_event

        capture_event hanya True satu kali saat gesture valid.
        """
        now = time.time()

        left = hands.get("left_screen")
        right = hands.get("right_screen")

        has_two_hands = left is not None and right is not None

        if not has_two_hands:
            self.state = GestureState.IDLE
            self.preview_box = None
            self.smoothed_preview_box = None
            self.capture_started_at = None
            return None, False

        assert left is not None
        assert right is not None

        both_open = left.is_open and right.is_open
        both_pinched = left.is_pinched and right.is_pinched

        current_box = self.compute_box_from_hands(hands, frame_w, frame_h)

        if current_box is not None:
            self.preview_box = current_box
            self.smoothed_preview_box = smooth_bbox(
                self.smoothed_preview_box,
                current_box,
                self.config.preview_smooth,
            )

        capture_event = False

        # State: IDLE
        if self.state == GestureState.IDLE:
            if both_open and self.smoothed_preview_box is not None:
                self.state = GestureState.FRAMING

        # State: FRAMING
        elif self.state == GestureState.FRAMING:
            if self.smoothed_preview_box is None:
                self.state = GestureState.IDLE

            elif both_pinched:
                self.state = GestureState.CAPTURE_HOLDING
                self.capture_started_at = now

            elif not both_open and not both_pinched:
                # Jika pose tidak jelas, jangan langsung reset box.
                # Biarkan user transisi ke pinch.
                pass

        # State: CAPTURE_HOLDING
        elif self.state == GestureState.CAPTURE_HOLDING:
            if not both_pinched:
                self.state = GestureState.FRAMING
                self.capture_started_at = None

            else:
                held_long_enough = (
                    self.capture_started_at is not None
                    and now - self.capture_started_at >= self.config.capture_hold_seconds
                )
                cooldown_done = now - self.last_capture_at >= self.config.capture_cooldown_seconds

                if held_long_enough and cooldown_done and self.smoothed_preview_box is not None:
                    capture_event = True
                    self.last_capture_at = now
                    self.state = GestureState.COOLDOWN

        # State: COOLDOWN
        elif self.state == GestureState.COOLDOWN:
            # Tunggu user melepaskan pinch supaya tidak capture berkali-kali.
            if not both_pinched:
                if both_open:
                    self.state = GestureState.FRAMING
                else:
                    self.state = GestureState.IDLE

        return self.smoothed_preview_box, capture_event


# ============================================================
# Visual filters
# ============================================================

def filter_normal(roi: np.ndarray) -> np.ndarray:
    return roi.copy()


def filter_poster_blue(roi: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    result = np.zeros_like(roi)

    dark = gray < 70
    mid = (gray >= 70) & (gray < 165)
    bright = gray >= 165

    # OpenCV memakai BGR.
    result[dark] = (95, 30, 0)          # biru gelap
    result[mid] = (220, 150, 45)        # cyan/biru muda
    result[bright] = (255, 255, 245)    # putih

    return result


def quadtree_draw(
    canvas: np.ndarray,
    img: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    depth: int,
    max_depth: int,
    min_size: int,
    threshold: float,
) -> None:
    patch = img[y:y + h, x:x + w]

    if patch.size == 0:
        return

    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    complexity = float(gray.std())

    should_split = (
        complexity > threshold
        and depth < max_depth
        and w > min_size * 2
        and h > min_size * 2
    )

    if should_split:
        hw = w // 2
        hh = h // 2

        quadtree_draw(canvas, img, x, y, hw, hh, depth + 1, max_depth, min_size, threshold)
        quadtree_draw(canvas, img, x + hw, y, w - hw, hh, depth + 1, max_depth, min_size, threshold)
        quadtree_draw(canvas, img, x, y + hh, hw, h - hh, depth + 1, max_depth, min_size, threshold)
        quadtree_draw(canvas, img, x + hw, y + hh, w - hw, h - hh, depth + 1, max_depth, min_size, threshold)
    else:
        mean_color = patch.reshape(-1, 3).mean(axis=0).astype(np.uint8)
        color = tuple(int(c) for c in mean_color)

        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, -1)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (8, 8, 8), 1)


def filter_quadtree(roi: np.ndarray, config: AppConfig) -> np.ndarray:
    h, w = roi.shape[:2]
    canvas = np.zeros_like(roi)

    quadtree_draw(
        canvas=canvas,
        img=roi,
        x=0,
        y=0,
        w=w,
        h=h,
        depth=0,
        max_depth=config.quadtree_max_depth,
        min_size=config.quadtree_min_size,
        threshold=config.quadtree_threshold,
    )

    return canvas


def filter_cyan_points(roi: np.ndarray) -> np.ndarray:
    h, w = roi.shape[:2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    edges = cv2.Canny(gray, 55, 145)
    _, bright = cv2.threshold(gray, 125, 255, cv2.THRESH_BINARY)

    mask = cv2.bitwise_or(edges, bright)

    ys, xs = np.where(mask > 0)

    panel = np.zeros((h, w, 3), dtype=np.uint8)

    max_points = 14000
    if len(xs) > max_points:
        idx = np.random.choice(len(xs), max_points, replace=False)
        xs = xs[idx]
        ys = ys[idx]

    for px, py in zip(xs, ys):
        intensity = int(gray[py, px])
        radius = 1 if intensity < 190 else 2
        color = (255, 215, 80)  # cyan-ish dalam BGR
        cv2.circle(panel, (int(px), int(py)), radius, color, -1)

    glow = cv2.GaussianBlur(panel, (0, 0), 5)
    panel = cv2.addWeighted(panel, 1.0, glow, 1.55, 0)

    return panel


def apply_visual_style(roi: np.ndarray, style: VisualStyle, config: AppConfig) -> np.ndarray:
    if style == VisualStyle.NORMAL:
        return filter_normal(roi)

    if style == VisualStyle.QUADTREE:
        return filter_quadtree(roi, config)

    if style == VisualStyle.POSTER_BLUE:
        return filter_poster_blue(roi)

    if style == VisualStyle.CYAN_POINTS:
        return filter_cyan_points(roi)

    return roi.copy()


# ============================================================
# Rendering
# ============================================================

class LiveFrameRenderer:
    def __init__(self, config: AppConfig):
        self.config = config

        self.style_cycle = [
            VisualStyle.QUADTREE,
            VisualStyle.POSTER_BLUE,
            VisualStyle.CYAN_POINTS,
            VisualStyle.NORMAL,
        ]
        self.next_style_index = 0

    def next_style(self) -> VisualStyle:
        style = self.style_cycle[self.next_style_index]
        self.next_style_index = (self.next_style_index + 1) % len(self.style_cycle)
        return style

    @staticmethod
    def draw_corner_border(
        img: np.ndarray,
        box: BBox,
        color: Tuple[int, int, int],
        thickness: int,
        corner_len_ratio: float = 0.18,
    ) -> None:
        x, y, w, h = box
        l = int(min(w, h) * corner_len_ratio)

        # Top-left
        cv2.line(img, (x, y), (x + l, y), color, thickness)
        cv2.line(img, (x, y), (x, y + l), color, thickness)

        # Top-right
        cv2.line(img, (x + w, y), (x + w - l, y), color, thickness)
        cv2.line(img, (x + w, y), (x + w, y + l), color, thickness)

        # Bottom-left
        cv2.line(img, (x, y + h), (x + l, y + h), color, thickness)
        cv2.line(img, (x, y + h), (x, y + h - l), color, thickness)

        # Bottom-right
        cv2.line(img, (x + w, y + h), (x + w - l, y + h), color, thickness)
        cv2.line(img, (x + w, y + h), (x + w, y + h - l), color, thickness)

    @staticmethod
    def draw_full_border(
        img: np.ndarray,
        box: BBox,
        color: Tuple[int, int, int],
        thickness: int,
    ) -> None:
        x, y, w, h = box
        cv2.rectangle(img, (x, y), (x + w, y + h), color, thickness)

    def draw_preview(self, output: np.ndarray, box: BBox) -> None:
        overlay = output.copy()

        x, y, w, h = box

        # Fill transparan tipis di area preview.
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (245, 245, 245), -1)
        cv2.addWeighted(overlay, 0.10, output, 0.90, 0, output)

        # Border preview tipis.
        self.draw_corner_border(
            output,
            box,
            color=(245, 245, 245),
            thickness=2,
            corner_len_ratio=0.16,
        )

    def draw_committed_frame(self, output: np.ndarray, live_frame: np.ndarray, frame_obj: FrameObject) -> None:
        frame_h, frame_w = live_frame.shape[:2]

        box = normalize_bbox(frame_obj.bbox, frame_w, frame_h)

        if box is None:
            return

        x, y, w, h = box

        if w <= 1 or h <= 1:
            return

        # Ambil live ROI dari kamera terbaru.
        # Ini yang membuat isi frame tetap hidup, bukan freeze.
        live_roi = live_frame[y:y + h, x:x + w].copy()

        if live_roi.size == 0:
            return

        filtered = apply_visual_style(live_roi, frame_obj.style, self.config)

        # Pastikan ukuran filtered sama dengan box.
        filtered = cv2.resize(filtered, (w, h), interpolation=cv2.INTER_LINEAR)

        # Composite dengan sedikit opacity agar background masih terasa.
        region = output[y:y + h, x:x + w]
        blended = cv2.addWeighted(region, 0.18, filtered, 0.82, 0)
        output[y:y + h, x:x + w] = blended

        # Border committed berbeda dari preview.
        if frame_obj.style == VisualStyle.QUADTREE:
            color = (20, 20, 20)
            self.draw_full_border(output, box, color=color, thickness=2)
            self.draw_corner_border(output, box, color=(235, 235, 235), thickness=2)

        elif frame_obj.style == VisualStyle.POSTER_BLUE:
            self.draw_full_border(output, box, color=(245, 245, 245), thickness=3)

        elif frame_obj.style == VisualStyle.CYAN_POINTS:
            self.draw_full_border(output, box, color=(230, 230, 230), thickness=2)
            glow = output.copy()
            self.draw_full_border(glow, box, color=(255, 210, 80), thickness=8)
            cv2.addWeighted(glow, 0.18, output, 0.82, 0, output)

        else:
            self.draw_corner_border(output, box, color=(245, 245, 245), thickness=2)

    def render(
        self,
        live_frame: np.ndarray,
        preview_box: Optional[BBox],
        committed_frames: List[FrameObject],
        hands: Dict[str, HandState],
        gesture_state: GestureState,
        capture_event: bool,
    ) -> np.ndarray:
        output = live_frame.copy()

        # Render semua committed frames dahulu.
        for item in committed_frames:
            self.draw_committed_frame(output, live_frame, item)

        # Render preview di paling atas.
        if preview_box is not None:
            self.draw_preview(output, preview_box)

        if self.config.debug:
            self.draw_debug(output, hands, gesture_state, capture_event, len(committed_frames))

        return output

    def draw_debug(
        self,
        output: np.ndarray,
        hands: Dict[str, HandState],
        gesture_state: GestureState,
        capture_event: bool,
        committed_count: int,
    ) -> None:
        h, w = output.shape[:2]

        y = 28
        lines = [
            f"state: {gesture_state.value}",
            f"committed frames: {committed_count}",
            f"next style: {self.style_cycle[self.next_style_index].value}",
            "keys: ESC/q quit | c clear | d debug | 1/2/3/4 style",
        ]

        if capture_event:
            lines.append("CAPTURE")

        for side in ["left_screen", "right_screen"]:
            hand = hands.get(side)
            if hand is None:
                lines.append(f"{side}: none")
            else:
                lines.append(
                    f"{side}: ratio={hand.pinch_ratio:.2f} "
                    f"open={hand.is_open} pinched={hand.is_pinched}"
                )

                cv2.circle(output, hand.anchor, 7, (0, 255, 255), -1)
                cv2.circle(output, hand.thumb_tip, 5, (255, 255, 255), -1)
                cv2.circle(output, hand.index_tip, 5, (255, 255, 255), -1)
                cv2.line(output, hand.thumb_tip, hand.index_tip, (0, 255, 255), 2)

        for text in lines:
            cv2.putText(
                output,
                text,
                (18, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 0, 0),
                4,
                cv2.LINE_AA,
            )
            cv2.putText(
                output,
                text,
                (18, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )
            y += 24


# ============================================================
# Main application
# ============================================================

class GestureLiveFramesApp:
    def __init__(self, config: AppConfig):
        self.config = config

        self.cap = open_camera(config)
        self.detector = HandDetector(config)
        self.gesture = GestureInterpreter(config)
        self.renderer = LiveFrameRenderer(config)

        self.committed_frames: List[FrameObject] = []

    def close(self) -> None:
        self.cap.release()
        self.detector.close()
        cv2.destroyAllWindows()

    def commit_current_preview(self, preview_box: BBox) -> None:
        style = self.renderer.next_style()

        self.committed_frames.append(
            FrameObject(
                bbox=preview_box,
                style=style,
                created_at=time.time(),
                border_mode="committed",
                source_mode="live",
            )
        )

        if len(self.committed_frames) > self.config.max_committed_frames:
            self.committed_frames.pop(0)

    def handle_keyboard(self, key: int) -> bool:
        """
        Return False jika aplikasi harus berhenti.
        """
        if key in [27, ord("q")]:
            return False

        if key == ord("c"):
            self.committed_frames.clear()

        elif key == ord("d"):
            self.config.debug = not self.config.debug

        elif key == ord("1"):
            self.renderer.next_style_index = 0

        elif key == ord("2"):
            self.renderer.next_style_index = 1

        elif key == ord("3"):
            self.renderer.next_style_index = 2

        elif key == ord("4"):
            self.renderer.next_style_index = 3

        return True

    def run(self) -> None:
        window_name = "Gesture Live Frames"

        while True:
            ok, frame = self.cap.read()

            if not ok:
                print("Frame kamera gagal dibaca.")
                break

            if self.config.mirror:
                frame = cv2.flip(frame, 1)

            frame_h, frame_w = frame.shape[:2]

            hands, mp_result = self.detector.detect(frame)

            preview_box, capture_event = self.gesture.update(hands, frame_w, frame_h)

            if capture_event and preview_box is not None:
                self.commit_current_preview(preview_box)

            output = self.renderer.render(
                live_frame=frame,
                preview_box=preview_box,
                committed_frames=self.committed_frames,
                hands=hands,
                gesture_state=self.gesture.state,
                capture_event=capture_event,
            )

            # Landmark sengaja digambar terakhir agar debugging jelas.
            # Kalau ingin visual bersih, tekan tombol "d".
            if self.config.debug:
                self.detector.draw_landmarks(output, mp_result)

            cv2.imshow(window_name, output)

            key = cv2.waitKey(1) & 0xFF
            if not self.handle_keyboard(key):
                break

        self.close()


# ============================================================
# Argument parser
# ============================================================

def parse_args() -> AppConfig:
    parser = argparse.ArgumentParser(
        description="Gesture-based live framing system with MediaPipe + OpenCV."
    )

    parser.add_argument("--camera", type=int, default=1, help="Index kamera. Kamera eksternal biasanya 1 atau 2.")
    parser.add_argument("--width", type=int, default=1280, help="Lebar capture kamera.")
    parser.add_argument("--height", type=int, default=720, help="Tinggi capture kamera.")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS kamera.")
    parser.add_argument("--no-mirror", action="store_true", help="Matikan mirror horizontal.")
    parser.add_argument("--list-cameras", action="store_true", help="Tampilkan index kamera yang tersedia.")
    parser.add_argument("--no-debug", action="store_true", help="Matikan overlay debug di awal.")

    parser.add_argument("--open-ratio", type=float, default=0.45, help="Threshold gesture terbuka.")
    parser.add_argument("--pinch-ratio", type=float, default=0.32, help="Threshold gesture capture/pinch.")

    args = parser.parse_args()

    if args.list_cameras:
        cams = list_available_cameras()
        print(f"Camera indexes detected: {cams}")
        raise SystemExit(0)

    return AppConfig(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        mirror=not args.no_mirror,
        open_ratio_min=args.open_ratio,
        capture_ratio_max=args.pinch_ratio,
        debug=not args.no_debug,
    )


def main() -> None:
    config = parse_args()
    app = GestureLiveFramesApp(config)
    app.run()


if __name__ == "__main__":
    main()
