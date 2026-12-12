"""限时活动“选择一项奖励”弹窗：战斗中弹出，必须先点一张奖励卡才能继续打。

不同活动/不同版本的弹窗版式不一样（卡片位置、横幅样式都会变），所以：
- 标题用「模板匹配 + OCR 关键词」双保险判断弹窗是否存在；
- 卡片位置用轮廓检测现场定位，不写死坐标。

选择优先级：
1. 金色边框的卡
2. 带队友点赞（大拇指）的卡
3. 都没有时点第一张
"""
import cv2
import numpy as np

REF_W, REF_H = 1280, 576

TITLE = "event_reward_title"
THUMB = "event_reward_thumb"

TITLE_ROI = (300, 60, 700, 150)        # 标题横幅大概位置（1280×576）
TITLE_KEYWORDS = ("选择", "奖励")       # OCR 命中这两个词就算弹窗在
TITLE_THRESHOLD = 0.85
THUMB_THRESHOLD = 0.80

GOLD_LOWER = (12, 90, 100)
GOLD_UPPER = (40, 255, 255)
GOLD_RING_RATIO = 0.05   # 边框带里金色像素占比超过它就算“金框卡”（实测金框卡 0.12，普通卡 ≤0.01）

CARD_AREA = (250, 1000)  # 卡片只可能出现在这个横向范围内
CARD_MIN_Y = 140         # 标题横幅以下才是卡片


def _normalize(frame: np.ndarray) -> np.ndarray:
    if frame.shape[0] == REF_H and frame.shape[1] == REF_W:
        return frame
    return cv2.resize(frame, (REF_W, REF_H), interpolation=cv2.INTER_AREA)


def _gold_ratio(hsv: np.ndarray, rect: tuple[int, int, int, int],
                band: int = 10, inset: int = 0) -> float:
    """卡片四周边框带里的金色像素占比，用来区分金框卡。

    卡片的轮廓框比实际描边略靠内，所以从 inset=0 开始往外数一圈宽带，
    否则金边落在带宽之外会算成 0。
    """
    x, y, w, h = rect
    roi = hsv[y + inset:y + h - inset, x + inset:x + w - inset]
    if roi.size == 0:
        return 0.0
    mask = cv2.inRange(roi, GOLD_LOWER, GOLD_UPPER)
    ring = np.zeros(mask.shape, np.uint8)
    ring[:band, :] = 255
    ring[-band:, :] = 255
    ring[:, :band] = 255
    ring[:, -band:] = 255
    total = cv2.countNonZero(ring)
    if not total:
        return 0.0
    return cv2.countNonZero(cv2.bitwise_and(mask, ring)) / total


def _find_cards(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
    """轮廓法找出并排的三张奖励卡（从左到右）。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    edges[:CARD_MIN_Y, :] = 0
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    found: list[tuple[int, int, int, int]] = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if (140 < w < 240 and 190 < h < 340 and 0.5 < w / h < 0.9
                and CARD_AREA[0] < x < CARD_AREA[1]):
            found.append((x, y, w, h))
    cards: list[tuple[int, int, int, int]] = []
    for r in sorted(found, key=lambda r: -r[2] * r[3]):
        if not any(abs(r[0] - k[0]) < 25 and abs(r[1] - k[1]) < 25 for k in cards):
            cards.append(r)
        if len(cards) == 3:
            break
    return sorted(cards)


def _title_visible(frame: np.ndarray, matcher, ocr) -> bool:
    if matcher.match(frame, TITLE, threshold=TITLE_THRESHOLD):
        return True
    if ocr is None:
        return False
    text = ocr.read_text(frame, TITLE_ROI, lang="chi_sim", scale=2, psm=6)
    return all(k in text for k in TITLE_KEYWORDS)


def pick_reward(frame: np.ndarray, matcher,
                ocr=None) -> tuple[int, int, str] | None:
    """识别奖励弹窗并返回 (点击 x, 点击 y, 选择理由)；没弹窗返回 None。

    ocr 传 None 时只用模板判断弹窗（快）；弹窗版式变了就靠 OCR 兜底，
    所以调用方可以按间隔才传 ocr，避免每帧都跑识别。
    """
    fr = _normalize(frame)
    if not _title_visible(fr, matcher, ocr):
        return None
    cards = _find_cards(fr)
    if not cards:
        return None

    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    gold = [_gold_ratio(hsv, r) for r in cards]

    thumbs = [False] * len(cards)
    for m in matcher.match_all(fr, THUMB, threshold=THUMB_THRESHOLD):
        cx, cy = m.center
        for i, (x, y, w, h) in enumerate(cards):
            if x <= cx <= x + w and y <= cy <= y + h:
                thumbs[i] = True

    idx = next((i for i, g in enumerate(gold) if g >= GOLD_RING_RATIO), None)
    reason = "金色边框"
    if idx is None:
        idx = next((i for i, t in enumerate(thumbs) if t), None)
        reason = "队友点赞"
    if idx is None:
        idx, reason = 0, "默认第一张"

    x, y, w, h = cards[idx]
    return x + w // 2, y + h // 2, reason
