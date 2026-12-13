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


def _white_glyphs(inner: np.ndarray) -> list[np.ndarray]:
    """标记里的数字是白色；红底和金色剑饱和度都高，按白色单独抠出数字再放大。"""
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 150), (179, 90, 255))
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    blobs = [(area, index, x, y, w, h)
             for index, (x, y, w, h, area) in enumerate(stats[1:], 1)
             if area >= 25 and h <= inner.shape[0] * 0.85
             and w <= inner.shape[1] * 0.75]
    if not blobs:
        return []
    _, index, x, y, w, h = max(blobs)
    canvas = np.zeros_like(white)
    canvas[labels == index] = 255
    glyph = canvas[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2]
    return [cv2.copyMakeBorder(cv2.resize(glyph, None, fx=scale, fy=scale,
                                          interpolation=cv2.INTER_LINEAR),
                               40, 40, 40, 40, cv2.BORDER_CONSTANT, value=0)
            for scale in (8, 12)]


def _badge_count(roi: np.ndarray, x: int, y: int, w: int, h: int) -> int | None:
    """读标记里的次数：整块 OTSU 与只抠白色数字两路结果取唯一值。"""
    inner = roi[y + int(h * 0.10):y + int(h * 0.90),
                x + int(w * 0.08):x + int(w * 0.58)]
    if inner.size == 0:
        return None
    big = cv2.resize(inner, None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC)
    binary = cv2.threshold(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY), 0, 255,
                           cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    images = [cv2.copyMakeBorder(binary, 30, 30, 30, 30,
                                 cv2.BORDER_CONSTANT, value=255)]
    images += _white_glyphs(inner)
    digits = set()
    for image in images:
        for mode in (7, 8, 10, 13):
            text = pytesseract.image_to_string(
                image, config=f"--psm {mode} -c tessedit_char_whitelist=0123456789")
            if re.fullmatch(r"\d", text.strip()):
                digits.add(text.strip())
    return int(digits.pop()) if len(digits) == 1 else None


def attack_entry(frame: np.ndarray, box: list[int],
                 zoom: int = 2) -> tuple[int | None, tuple[int, int]] | None:
    """定位红色次数标记，返回次数和气球点击点。

    先把搜索区域放大 zoom 倍再找：入口标记只有 50×36 像素，放大后形状和数字
    都更清楚（等同拖完地图把入口放大观察）。找到标记但数字读不出来时次数返回
    None，仍然带出气球位置，让上层进都城后用地图上的剩余次数徽章判断。
    """
    x1, y1, _, _ = box
    roi = cv2.resize(_roi(frame, box), None, fx=zoom, fy=zoom,
                     interpolation=cv2.INTER_CUBIC)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(cv2.inRange(hsv, (0, 100, 90), (12, 255, 255)),
                          cv2.inRange(hsv, (168, 100, 90), (179, 255, 255)))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    for x, y, w, h, area in sorted(stats[1:], key=lambda item: item[4], reverse=True):
        if not (35 * zoom <= w <= 70 * zoom and 25 * zoom <= h <= 55 * zoom
                and area >= 500 * zoom * zoom and 1.0 <= w / h <= 2.2):
            continue
        if cv2.countNonZero(mask[y:y + h, x:x + w]) / (w * h) < 0.45:
            continue
        return (_badge_count(roi, x, y, w, h),
                (int(x1 + (x + w // 2) / zoom), int(y1 + (y + h // 2) / zoom) + 100))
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


def target_panel_visible(frame: np.ndarray) -> bool:
    """选中区域后底部会浮出浅灰色信息面板；地图沙土是暗红，靠亮度/饱和度区分。"""
    hsv = cv2.cvtColor(frame[600:650, 520:700], cv2.COLOR_BGR2HSV)
    return hsv[:, :, 2].mean() > 145 and hsv[:, :, 1].mean() < 35


def attack_button_ready(frame: np.ndarray, button: list[int]) -> bool:
    """面板已出现且“进攻”按钮变红，说明这个目标可以打。"""
    if not target_panel_visible(frame):
        return False
    box = [button[0] - 25, button[1] - 18, button[0] + 25, button[1] + 18]
    return _red_ratio(frame, box) > 0.3


def confirm_ready(frame: np.ndarray, button: list[int]) -> bool:
    """进攻按钮绿色或红色都算就绪；灰色按钮和地图沙土都不算就绪。"""
    if not attack_dialog_visible(frame):
        return False
    box = [button[0] - 25, button[1] - 20, button[0] + 25, button[1] + 20]
    return (_green_ratio(frame, button) > 0.18
            or _red_ratio(frame, box) > 0.18)


def attack_dialog_visible(frame: np.ndarray) -> bool:
    """“要立即进攻吗？”弹窗底色是浅灰白；地图沙土是暗红，两者区分明显。"""
    hsv = cv2.cvtColor(frame[180:330, 650:900], cv2.COLOR_BGR2HSV)
    return hsv[:, :, 2].mean() > 175 and hsv[:, :, 1].mean() < 40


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


def raid_end_visible(frame: np.ndarray, box: list[int]) -> bool:
    """突袭结束的“恭喜/最新进度”弹窗：底部有绿色“下次突袭”按钮。"""
    roi = _roi(frame, box)
    if roi.size == 0:
        return False
    mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV),
                       (35, 80, 80), (90, 255, 255))
    return cv2.countNonZero(mask) / mask.size > 0.5


def count_badge_present(frame: np.ndarray, box: list[int]) -> bool:
    """剩余次数徽章是不是还在；次数用完后徽章会整个消失。"""
    roi = _roi(frame, box)
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(cv2.inRange(hsv, (0, 100, 90), (12, 255, 255)),
                          cv2.inRange(hsv, (168, 100, 90), (179, 255, 255)))
    return cv2.countNonZero(mask) / mask.size > 0.3


def raid_count(frame: np.ndarray, box: list[int]) -> int | None:
    """右侧“突袭信息”徽章上的数字＝剩余进攻次数；徽章右侧还有把金剑，box 要只框数字。"""
    roi = _roi(frame, box)
    if roi.size == 0:
        return None
    digits = set()
    for scale in (6, 8, 10):
        big = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        images = [gray, cv2.threshold(gray, 0, 255,
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]]
        for image in images:
            for mode in (7, 8, 10, 13):
                text = pytesseract.image_to_string(
                    image, config=f"--psm {mode} -c tessedit_char_whitelist=0123456789")
                if re.fullmatch(r"\d", text.strip()):
                    digits.add(text.strip())
    return int(digits.pop()) if len(digits) == 1 else None


def battle_visible(frame: np.ndarray, card_start: list[int], pitch: int) -> bool:
    """战场特征三件套：左下红色“放弃”、底部深色卡条、至少一张可用卡。

    只看“红按钮 + 有卡”会把突袭地图误判成战场（地图下方也有红色图标、
    也有亮块），卡条在战场里是深色底，在地图/面板里是浅色，用它排掉。
    """
    if _red_ratio(frame, [35, 505, 215, 565]) <= 0.4:
        return False
    if cv2.cvtColor(frame[600:715, 300:1400], cv2.COLOR_BGR2HSV)[:, :, 2].mean() >= 140:
        return False
    return card_present(frame, (card_start[0], card_start[1]))
