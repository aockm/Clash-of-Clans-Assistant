import cv2
import numpy as np

CARD_BLUE_LOWER = np.array([95, 90, 90])
CARD_BLUE_UPPER = np.array([125, 255, 255])
CARD_SIZE = (64, 90)
OCCUPIED_RATIO = 0.10

# 卡牌分类：兵种/法术卡顶部有白色“×N”数量徽章，英雄卡只显示等级没有这行白字；
# 空槽是灰色虚线框，整体明显偏暗。
COUNT_STRIP_RATIO = 0.28      # 顶部白字“×N”所在的纵向比例
COUNT_WHITE_THRESHOLD = 230   # 白字亮度阈值
COUNT_RATIO = 0.04            # 顶部白字占比超过该值视为“有数量徽章”
EMPTY_VALUE = 80              # 整卡平均亮度低于该值视为空槽（空槽~65，偏暗的英雄卡也有90+）


def card_present(frame: np.ndarray, center: tuple[int, int],
                 size: tuple[int, int] = CARD_SIZE,
                 ratio: float = OCCUPIED_RATIO) -> bool:
    """兵种卡槽是否还有兵：卡牌底色为饱和蓝色，空槽是虚线灰框。"""
    w, h = size
    cx, cy = center
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    roi = hsv[cy - h // 2:cy + h // 2, cx - w // 2:cx + w // 2]
    if roi.size == 0:
        return False
    blue = cv2.inRange(roi, CARD_BLUE_LOWER, CARD_BLUE_UPPER)
    return cv2.countNonZero(blue) / blue.size >= ratio


def card_saturation(frame: np.ndarray, center: tuple[int, int],
                    size: tuple[int, int] = CARD_SIZE) -> float:
    """卡牌区域的平均饱和度：英雄技能没用过是彩色，用过后整张卡变灰。"""
    w, h = size
    cx, cy = center
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    roi = hsv[max(0, cy - h // 2):cy + h // 2, max(0, cx - w // 2):cx + w // 2]
    if roi.size == 0:
        return 0.0
    return float(roi[:, :, 1].mean())


def slot_center(deploy_cfg, index: int) -> tuple[int, int]:
    """第 index 个卡槽中心坐标（index 从 0 起，从左到右）。"""
    return (deploy_cfg.card_slot_start[0] + index * deploy_cfg.card_slot_pitch,
            deploy_cfg.card_slot_start[1])


def occupied_slots(frame: np.ndarray, deploy_cfg) -> list[int]:
    """返回所有仍有兵/法术的卡槽下标（index 从 0 起）。"""
    slots: list[int] = []
    for i in range(deploy_cfg.card_slot_count):
        if card_present(frame, slot_center(deploy_cfg, i)):
            slots.append(i)
    return slots


def occupied_cards(frame: np.ndarray, deploy_cfg) -> list[tuple[int, int]]:
    return [slot_center(deploy_cfg, i) for i in occupied_slots(frame, deploy_cfg)]


def card_kind(frame: np.ndarray, center: tuple[int, int],
              size: tuple[int, int] = CARD_SIZE) -> str:
    """分类单张卡牌：'count'(兵种/法术) / 'hero'(英雄) / 'empty'(空槽)。

    兵种和法术卡顶部都有白色“×N”数量徽章；英雄卡只显示等级没有这行白字；
    空槽是灰色虚线框，整体偏暗。'count' 具体是兵种还是法术由调用方按位置再分。
    """
    w, h = size
    cx, cy = center
    roi = frame[max(0, cy - h // 2):cy + h // 2, max(0, cx - w // 2):cx + w // 2]
    if roi.size == 0:
        return "empty"
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if gray.mean() < EMPTY_VALUE:
        return "empty"
    top = gray[:int(gray.shape[0] * COUNT_STRIP_RATIO), :]
    if top.size and (top > COUNT_WHITE_THRESHOLD).mean() >= COUNT_RATIO:
        return "count"
    return "hero"
