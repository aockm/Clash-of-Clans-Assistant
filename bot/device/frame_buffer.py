import threading
import time
from collections import deque

import numpy as np


class FrameBuffer:
    """环形缓冲：后台解码线程持续写入，视觉层 get_latest() 零等待取最新帧。"""

    def __init__(self, capacity: int = 10) -> None:
        self._frames: deque[np.ndarray] = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._last_at = 0.0
        self.new_frame = threading.Event()

    def push(self, frame: np.ndarray) -> None:
        with self._lock:
            self._frames.append(frame)
            self._last_at = time.time()
        self.new_frame.set()

    def get_latest(self) -> np.ndarray | None:
        with self._lock:
            return self._frames[-1] if self._frames else None

    @property
    def age(self) -> float:
        """最新帧距今多少秒；还没收到过帧时返回无穷大。

        视频流断掉后缓冲里会一直留着最后一帧，调用方靠这个判断画面是不是
        已经“冻住”了（比如连接中断后画面不再更新）。
        """
        last = self._last_at
        return time.time() - last if last else float("inf")

    def clear_event(self) -> None:
        self.new_frame.clear()
