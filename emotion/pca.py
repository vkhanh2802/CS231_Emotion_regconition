import numpy as np


class PCA:
    """Principal Component Analysis using eigendecomposition of covariance matrix."""

    def __init__(self, n_components: int):
        self.n_components = int(n_components)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "PCA":
        X64 = np.asarray(X, dtype=np.float64)
        if X64.ndim != 2:
            raise ValueError(f"Expected 2D array (N, D), got shape {X64.shape}")
        N, D = X64.shape
        if self.n_components <= 0 or self.n_components > min(N, D):
            raise ValueError(
                f"n_components={self.n_components} must be in [1, min(N={N}, D={D})]"
            )

        self.mean_ = np.mean(X64, axis=0)
        X_centered = X64 - self.mean_

        # Sample covariance matrix (D, D) divided by (N - 1)
        cov = (X_centered.T @ X_centered) / max(1, N - 1)

        eigvals, eigvecs = np.linalg.eigh(cov)
        # Sort eigenvalues and eigenvectors in descending order
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        total_var = float(np.sum(eigvals))
        if total_var > 0.0:
            ratios = eigvals[: self.n_components] / total_var
        else:
            ratios = np.zeros(self.n_components, dtype=np.float64)

        # Store components as (n_components, D)
        self.components_ = eigvecs[:, : self.n_components].T.copy()
        self.explained_variance_ratio_ = ratios
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCA must be fitted before calling transform().")
        X64 = np.asarray(X, dtype=np.float64)
        projected = (X64 - self.mean_) @ self.components_.T
        return projected.astype(np.float32)
