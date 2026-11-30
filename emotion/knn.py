import numpy as np


class KNNClassifier:
    """K-Nearest Neighbors classifier implemented in pure NumPy."""

    def __init__(
        self,
        k: int = 5,
        metric: str = "euclidean",
        chunk: int = 512,
        num_classes: int = 7,
    ):
        if metric not in ("euclidean", "cosine"):
            raise ValueError(f"Unsupported metric '{metric}'. Expected 'euclidean' or 'cosine'.")
        self.k = int(k)
        self.metric = metric
        self.chunk = int(chunk)
        self.num_classes = int(num_classes)
        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self._train_sq_norms: np.ndarray | None = None

    @staticmethod
    def _l2_normalize(X: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return X / norms

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNClassifier":
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D X, got shape {X_arr.shape}")
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X and y must have the same number of samples.")
        if self.k <= 0 or self.k > X_arr.shape[0]:
            raise ValueError(f"k={self.k} must be in [1, n_train={X_arr.shape[0]}].")

        if self.metric == "cosine":
            X_arr = self._l2_normalize(X_arr)

        self.X_train_ = X_arr
        self.y_train_ = y_arr
        self._train_sq_norms = np.sum(X_arr * X_arr, axis=1)  # (N,)
        return self

    def kneighbors(
        self, X: np.ndarray, k: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.X_train_ is None or self._train_sq_norms is None:
            raise RuntimeError("KNNClassifier must be fitted before querying.")
        k_eff = self.k if k is None else int(k)
        n_train = self.X_train_.shape[0]
        if k_eff <= 0 or k_eff > n_train:
            raise ValueError(f"k={k_eff} must be in [1, n_train={n_train}].")

        X_q = np.asarray(X, dtype=np.float32)
        if self.metric == "cosine":
            X_q = self._l2_normalize(X_q)

        M = X_q.shape[0]
        all_dists = np.empty((M, k_eff), dtype=np.float32)
        all_indices = np.empty((M, k_eff), dtype=np.int64)

        for start in range(0, M, self.chunk):
            end = min(start + self.chunk, M)
            q_chunk = X_q[start:end]  # (B, D)
            q_sq = np.sum(q_chunk * q_chunk, axis=1, keepdims=True)  # (B, 1)

            # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b^T
            dist_sq = q_sq + self._train_sq_norms[None, :] - 2.0 * (q_chunk @ self.X_train_.T)
            dist_sq = np.maximum(dist_sq, 0.0)
            dists = np.sqrt(dist_sq)

            if k_eff < n_train:
                part_idx = np.argpartition(dists, kth=k_eff - 1, axis=1)[:, :k_eff]
            else:
                part_idx = np.broadcast_to(np.arange(n_train), dists.shape).copy()

            row_idx = np.arange(end - start)[:, None]
            part_dists = dists[row_idx, part_idx]

            # Sort the top-k neighbors by ascending distance
            order = np.argsort(part_dists, axis=1)
            all_dists[start:end] = part_dists[row_idx, order]
            all_indices[start:end] = part_idx[row_idx, order]

        return all_dists, all_indices

    def predict_proba(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        _, indices = self.kneighbors(X, k=k)
        return self.proba_from_neighbors(indices)

    def proba_from_neighbors(self, indices: np.ndarray) -> np.ndarray:
        M, k_eff = indices.shape
        neighbor_labels = self.y_train_[indices]  # (M, k_eff)
        probs = np.zeros((M, self.num_classes), dtype=np.float32)
        row_idx = np.arange(M)[:, None]
        np.add.at(probs, (row_idx, neighbor_labels), 1.0 / k_eff)
        return probs

    def predict(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        dists, indices = self.kneighbors(X, k=k)
        return self.predict_from_neighbors(dists, indices)

    def predict_from_neighbors(self, dists: np.ndarray, indices: np.ndarray) -> np.ndarray:
        M = indices.shape[0]
        neighbor_labels = self.y_train_[indices]

        preds = np.empty(M, dtype=np.int64)
        for i in range(M):
            labels_i = neighbor_labels[i]
            dists_i = dists[i]

            counts = np.bincount(labels_i, minlength=self.num_classes)
            dist_sums = np.bincount(labels_i, weights=dists_i, minlength=self.num_classes)

            # Maximize count -> minimize dist_sum -> minimize class index
            best_c = 0
            best_key = (-counts[0], dist_sums[0], 0)
            for c in range(1, self.num_classes):
                if counts[c] == 0 and counts[best_c] > 0:
                    continue
                key = (-counts[c], dist_sums[c], c)
                if key < best_key:
                    best_key = key
                    best_c = c
            preds[i] = best_c

        return preds
