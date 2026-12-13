from __future__ import annotations

import cv2
import numpy as np

# 以下 ROI 均为 1600×720 视频帧坐标
PANEL_X_BOX = [1275, 42, 1320, 78]        # 信息页右上角红色关闭 X
DIALOG_BOX = [560, 190, 1070, 395]        # 屏幕中央弹窗的标题/正文区（浅灰底，避开按钮）
DIALOG_BUTTON_BOX = [500, 400, 1100, 600]  # 弹窗底部的按钮行（语言弹窗/退出确认都在这）
SEARCH_BUTTON_BOX = [830, 215, 990, 250]  # 搜索页的绿色“搜索”按钮
RESULT_BOX = [340, 300, 1270, 420]        # 搜索结果第一条卡片
CLAN_PAGE_BOX = [340, 150, 1250, 430]     # 部落信息页的横幅+地图区域
ACTION_BUTTON_BOX = [1090, 455, 1290, 520]  # 部落信息页右下角“加入/退出”按钮

# 以下为部落都城相关 ROI
CAPITAL_BADGE_BOX = [1440, 520, 1530, 600]   # 都城视图右下角“突袭地图”红色徽章
CAPITAL_UPGRADE_BOX = [745, 590, 855, 660]   # 建筑面板里的“升级”按钮
CAPITAL_DIALOG_BOX = [560, 190, 1070, 395]   # 升级确认弹窗的浅灰正文区
CAPITAL_CONTRIBUTE_BOX = [1015, 590, 1185, 668]  # 弹窗底部“贡献”绿色按钮


def _roi(frame: np.ndarray, box: list[int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return frame[y1:y2, x1:x2]


def _hsv(frame: np.ndarray, box: list[int]) -> np.ndarray:
    return cv2.cvtColor(_roi(frame, box), cv2.COLOR_BGR2HSV)


def _green_ratio(frame: np.ndarray, box: list[int]) -> float:
    roi = _roi(frame, box)
    if roi.size == 0:
        return 0.0
    mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV),
                       (35, 80, 80), (90, 255, 255))
    return float(cv2.countNonZero(mask) / mask.size)


def _red_ratio(frame: np.ndarray, box: list[int]) -> float:
    roi = _roi(frame, box)
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(cv2.inRange(hsv, (0, 80, 80), (12, 255, 255)),
                          cv2.inRange(hsv, (168, 80, 80), (179, 255, 255)))
    return float(cv2.countNonZero(mask) / mask.size)


def panel_open(frame: np.ndarray) -> bool:
    """信息页右上角有红色关闭 X 才算面板打开。"""
    return _red_ratio(frame, PANEL_X_BOX) > 0.15


def dialog_visible(frame: np.ndarray) -> bool:
    """居中的浅灰弹窗：灰白底 + 底部有绿色确认按钮。

    只看底色会把空的搜索页/设置页误判成弹窗，所以再确认按钮区确实有绿按钮。
    """
    hsv = _hsv(frame, DIALOG_BOX)
    if float(hsv[:, :, 2].mean()) <= 195 or float(hsv[:, :, 1].mean()) >= 18:
        return False
    return _green_ratio(frame, DIALOG_BUTTON_BOX) > 0.15


def search_page(frame: np.ndarray) -> bool:
    """部落搜索页：右上角有绿色“搜索”按钮（设置页/语言弹窗都没有）。"""
    return _green_ratio(frame, SEARCH_BUTTON_BOX) > 0.5


def results_visible(frame: np.ndarray) -> bool:
    """搜索页 + 结果卡片有彩色内容；空列表是浅灰底。"""
    if not search_page(frame):
        return False
    return float(_hsv(frame, RESULT_BOX)[:, :, 1].mean()) > 30


def clan_page_visible(frame: np.ndarray) -> bool:
    """部落信息页：横幅/地图区域整体偏暗（搜索页同区域是浅灰）。"""
    return float(_hsv(frame, CLAN_PAGE_BOX)[:, :, 2].mean()) < 150


def action_state(frame: np.ndarray) -> str:
    """右下角按钮状态：green=可加入，red=已在部落中（退出），gray=不可加入。"""
    if _green_ratio(frame, ACTION_BUTTON_BOX) > 0.25:
        return "green"
    if _red_ratio(frame, ACTION_BUTTON_BOX) > 0.25:
        return "red"
    return "gray"


def capital_visible(frame: np.ndarray) -> bool:
    """部落都城视图：右下角有红色“突袭地图”次数徽章。"""
    return _red_ratio(frame, CAPITAL_BADGE_BOX) > 0.2


def capital_upgrade_panel(frame: np.ndarray) -> bool:
    """点了升级项目后选中的建筑面板：底部“升级”按钮是亮色。"""
    return float(_hsv(frame, CAPITAL_UPGRADE_BOX)[:, :, 2].mean()) > 165


def capital_dialog(frame: np.ndarray) -> bool:
    """升级确认弹窗：居中浅灰底。"""
    return float(_hsv(frame, CAPITAL_DIALOG_BOX)[:, :, 2].mean()) > 185


def capital_contribute_enabled(frame: np.ndarray) -> bool:
    """弹窗里的“贡献”按钮：绿色=该账号还有都城金币可贡献，变灰即没金币。"""
    return _green_ratio(frame, CAPITAL_CONTRIBUTE_BOX) > 0.25
