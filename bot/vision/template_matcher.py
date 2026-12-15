import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MatchResult:
    name: str
    score: float
    center: tuple[int, int]
    rect: tuple[int, int, int, int]


class TemplateMatcher:
    """模板匹配引擎：启动时预加载全部模板，支持 ROI 加速。"""

    def __init__(self, templates_dir: Path) -> None:
        self._templates: dict[str, np.ndarray] = {}
        self._missing_warned: set[str] = set()
        self._load_all(templates_dir)

    def _load_all(self, root: Path) -> None:
        for p in root.rglob("*.png"):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None:
                self._templates[p.stem] = img
        logger.info("Loaded %d templates", len(self._templates))

    def has(self, name: str) -> bool:
        """模板是否已裁好加载进来（用于“新模板没裁时退回旧模板”）。"""
        return name in self._templates

    def _warn_missing(self, name: str) -> None:
        """模板缺失只在第一次报一次，避免逐帧刷屏（还没裁的新模板常见）。"""
        if name in self._missing_warned:
            return
        self._missing_warned.add(name)
        logger.warning("Template not found: %s", name)

    def match(self, frame: np.ndarray, name: str,
              roi: tuple[int, int, int, int] | None = None,
              threshold: float = 0.85) -> MatchResult | None:
        tpl = self._templates.get(name)
        if tpl is None:
            self._warn_missing(name)
            return None
        x0, y0 = 0, 0
        search = frame
        if roi is not None:
            x0, y0, w, h = roi
            search = frame[y0:y0 + h, x0:x0 + w]
        # 早期视频帧可能还没到目标分辨率（比模板还小），matchTemplate 会直接抛异常
        if search.shape[0] < tpl.shape[0] or search.shape[1] < tpl.shape[1]:
            return None
        res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < threshold:
            return None
        th, tw = tpl.shape[:2]
        rect = (x0 + loc[0], y0 + loc[1], tw, th)
        center = (rect[0] + tw // 2, rect[1] + th // 2)
        return MatchResult(name=name, score=float(score), center=center, rect=rect)

    def match_all(self, frame: np.ndarray, name: str,
                  roi: tuple[int, int, int, int] | None = None,
                  threshold: float = 0.85,
                  max_results: int = 8) -> list[MatchResult]:
        """找出模板在画面中的所有命中位置（列表类 UI 用）。"""
        tpl = self._templates.get(name)
        if tpl is None:
            self._warn_missing(name)
            return []
        x0, y0 = 0, 0
        search = frame
        if roi is not None:
            x0, y0, w, h = roi
            search = frame[y0:y0 + h, x0:x0 + w]
        if search.shape[0] < tpl.shape[0] or search.shape[1] < tpl.shape[1]:
            return []
        res = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
        th, tw = tpl.shape[:2]
        results: list[MatchResult] = []
        for _ in range(max_results):
            _, score, _, loc = cv2.minMaxLoc(res)
            if score < threshold:
                break
            rect = (x0 + loc[0], y0 + loc[1], tw, th)
            center = (rect[0] + tw // 2, rect[1] + th // 2)
            results.append(MatchResult(name=name, score=float(score),
                                       center=center, rect=rect))
            lx, ly = loc
            res[max(0, ly - th // 2):ly + th // 2 + 1,
                max(0, lx - tw // 2):lx + tw // 2 + 1] = -1.0
        return results
