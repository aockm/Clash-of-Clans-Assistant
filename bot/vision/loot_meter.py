import cv2
import numpy as np


class LootMeter:
    """读取主村庄右上角资源条的填充比例（以 1280×576 视频为基准）。

    资源条右端固定、填充从右向左增长；数字文字把中间遮住，
    因此取条带上/下边缘行（文字不覆盖）判断填充到哪一列。
    坐标按帧尺寸等比换算：scrcpy 没起来时会退回 adb 原生截图（分辨率更大），
    写死基准坐标会越界取到空条带。
    """

    REF_W = 1280
    REF_H = 576
    RIGHT = 1192          # 资源条右端（金币图标左侧）
    LEFT = 1017           # 资源条左端
    GOLD_ROWS = range(18, 30)
    ELIXIR_ROWS = range(54, 86)

    def ratios(self, frame: np.ndarray) -> tuple[float, float]:
        h, w = frame.shape[:2]
        left = int(self.LEFT * w / self.REF_W)
        right = int(self.RIGHT * w / self.REF_W)
        gold = self._ratio(frame, self._scale_rows(self.GOLD_ROWS, h),
                           left, right, self._gold_mask)
        elixir = self._ratio(frame, self._scale_rows(self.ELIXIR_ROWS, h),
                             left, right, self._elixir_mask)
        return gold, elixir

    def is_full(self, frame: np.ndarray, threshold: float = 0.95) -> bool:
        gold, elixir = self.ratios(frame)
        return gold >= threshold and elixir >= threshold

    @classmethod
    def _scale_rows(cls, rows, height: int) -> list[int]:
        return [int(y * height / cls.REF_H) for y in rows]

    def _ratio(self, frame: np.ndarray, rows, left: int, right: int,
               mask_fn) -> float:
        width = right - left
        if width <= 0:
            return 0.0
        img = frame.astype(np.int16)
        best = 0
        for y in rows:
            if y >= img.shape[0]:
                continue
            row = img[y, left:right]
            if row.size == 0:
                continue
            mask = mask_fn(row[:, 2], row[:, 1], row[:, 0])
            start = self._rightmost_run_start(mask, width)
            if start is None:
                continue
            length = width - start
            best = max(best, length)
        return best / width

    @staticmethod
    def _rightmost_run_start(mask: np.ndarray, width: int) -> int | None:
        """从右向左找连续填充段（允许少量空隙），返回段起点；无填充返回 None。"""
        if mask.size < width:
            return None
        if not mask[-1] and not mask[-3:].any():
            return None
        start, gap = width, 0
        for i in range(width - 1, -1, -1):
            if mask[i]:
                start, gap = i, 0
            else:
                gap += 1
                if gap > 4:
                    break
        return start

    @staticmethod
    def _gold_mask(r, g, b):
        # 高亮金黄填充（空格子被半透明压暗后偏灰/土黄，会被排除）
        return (b < 135) & (g > 185) & (r > 215)

    @staticmethod
    def _elixir_mask(r, g, b):
        # 紫色/品红填充（含较暗的深紫）
        return (b > 95) & (r > 95) & (g < 75)
