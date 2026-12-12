from __future__ import annotations

import re

import cv2
import numpy as np
import pytesseract


def _roi(frame: np.ndarray, box: list[int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return frame[y1:y2, x1:x2]


def _green_ratio(frame: np.ndarray, center: list[int], radius: int = 35) -> float:
    x, y = center
    roi = frame[y - radius:y + radius, x - radius:x + radius]
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (35, 80, 80), (90, 255, 255))
    return float(cv2.countNonZero(mask) / mask.size)


def _red_ratio(frame: np.ndarray, box: list[int]) -> float:
    roi = _roi(frame, box)
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(cv2.inRange(hsv, (0, 100, 90), (12, 255, 255)),
                          cv2.inRange(hsv, (168, 100, 90), (179, 255, 255)))
    return float(cv2.countNonZero(mask) / mask.size)


def attack_entry(frame: np.ndarray, box: list[int]) -> tuple[int, tuple[int, int]] | None:
    """定位红色次数标记，返回可确认的次数和对应气球点击点。"""
    x1, y1, _, _ = box
    roi = _roi(frame, box)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(cv2.inRange(hsv, (0, 100, 90), (12, 255, 255)),
                          cv2.inRange(hsv, (168, 100, 90), (179, 255, 255)))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    for x, y, w, h, area in sorted(stats[1:], key=lambda item: item[4], reverse=True):
        if not (35 <= w <= 70 and 25 <= h <= 55 and area >= 500
                and 1.0 <= w / h <= 2.2):
            continue
        if cv2.countNonZero(mask[y:y + h, x:x + w]) / (w * h) < 0.45:
            continue
        digit = roi[y + round(h * 0.12):y + round(h * 0.82),
                    x + round(w * 0.16):x + round(w * 0.54)]
        digit = cv2.resize(digit, None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(digit, cv2.COLOR_BGR2GRAY)
        binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        binary = cv2.copyMakeBorder(binary, 30, 30, 30, 30,
                                    cv2.BORDER_CONSTANT, value=255)
        texts = [pytesseract.image_to_string(
            binary, config=f"--psm {mode} -c tessedit_char_whitelist=0123456789")
            for mode in (8, 10, 13)]
        digits = {text.strip() for text in texts if re.fullmatch(r"\d", text.strip())}
        if len(digits) == 1:
            count = int(digits.pop())
            return count, (int(x1 + x + w // 2), int(y1 + y + 100))
    return None


def own_capital_visible(frame: np.ndarray) -> bool:
    hsv = cv2.cvtColor(frame[100:360, :320], cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, (85, 45, 55), (135, 255, 255))
    blue_ratio = cv2.countNonZero(blue) / blue.size
    return blue_ratio > 0.15 and _red_ratio(frame, [1420, 530, 1490, 575]) > 0.2


def enemy_map_visible(frame: np.ndarray) -> bool:
    hsv = cv2.cvtColor(frame[80:350, :320], cv2.COLOR_BGR2HSV)
    brown = cv2.inRange(hsv, (0, 35, 45), (30, 220, 230))
    brown_ratio = cv2.countNonZero(brown) / brown.size
    return brown_ratio > 0.12 and _red_ratio(frame, [1420, 530, 1490, 575]) > 0.2


def confirm_ready(frame: np.ndarray, button: list[int]) -> bool:
    return _green_ratio(frame, button) > 0.18


def result_visible(frame: np.ndarray, button: list[int]) -> bool:
    dark_overlay = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()) < 90
    return dark_overlay and _green_ratio(frame, button, 45) > 0.18


def card_present(frame: np.ndarray, center: tuple[int, int]) -> bool:
    """占用卡明亮且细节丰富；空槽和已耗尽灰卡都不会被选中。"""
    x, y = center
    roi = frame[y - 48:y + 57, x - 38:x + 38]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(hsv[:, :, 2].mean()) > 110 and float(gray.std()) > 40


def card_badge(frame: np.ndarray, center: tuple[int, int]) -> np.ndarray:
    x, y = center
    return frame[y - 58:y - 20, x + 2:x + 47].copy()


def badge_changed(before: np.ndarray, after: np.ndarray) -> bool:
    if before.shape != after.shape or before.size == 0:
        return False
    a = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.absdiff(a, b))) > 5.0


def battle_visible(frame: np.ndarray, card_start: list[int], pitch: int) -> bool:
    red_button = _red_ratio(frame, [35, 505, 215, 565]) > 0.18
    return red_button and card_present(frame, (card_start[0], card_start[1]))
