"""Early stopping dựa trên validation macro-F1 (càng cao càng tốt)."""

from __future__ import annotations

import math


class EarlyStopping:
    """Dừng huấn luyện khi score_val không cải thiện sau `patience` epoch.

    Score mặc định là val macro-F1 (higher is better).
    Cải thiện = score_val > best + min_delta.

    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
    ) -> None:
        if patience < 1:
            raise ValueError("patience phải >= 1")

        self.patience = patience
        self.min_delta = min_delta

        self.best_score = -math.inf
        self.best_epoch = -1
        self.counter = 0
        self.epoch = -1
        self.should_stop = False

    def step(self, score_val: float) -> bool:
        """Cập nhật validation score và trả về True nếu cần dừng."""
        self.epoch += 1

        if math.isnan(score_val):
            self.counter += 1

        elif score_val > self.best_score + self.min_delta:
            self.best_score = score_val
            self.best_epoch = self.epoch
            self.counter = 0

        else:
            self.counter += 1

        self.should_stop = self.counter >= self.patience

        return self.should_stop
