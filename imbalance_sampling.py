"""
Utilities for handling imbalanced classification datasets.

Methods included:
1) Negative sampling (downsampling the negative/majority class)
2) Gaussian distribution based oversampling (synthetic minority generation)
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

ArrayLike = Union[np.ndarray, list]
LabelLike = Union[np.ndarray, list]


def _to_numpy(data):
    return np.asarray(data)


def _restore_type(original_x, original_y, x_arr, y_arr):
    # Return numpy arrays for predictable downstream behavior.
    return x_arr, y_arr


def negative_sampling(
    X: ArrayLike,
    y: LabelLike,
    negative_label: Optional[Union[int, str]] = None,
    keep_ratio: float = 1.0,
    random_state: Optional[int] = 42,
) -> Tuple[ArrayLike, LabelLike]:
    """
    Downsample the negative class to reduce imbalance.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
    y : array-like, shape (n_samples,)
    negative_label : int/str, optional
        Label treated as negative class. If None, most frequent class is used.
    keep_ratio : float, default=1.0
        Fraction of negative samples to keep (0 < keep_ratio <= 1).
    random_state : int, optional

    Returns
    -------
    X_balanced, y_balanced : same type as input where possible
    """
    if not (0 < keep_ratio <= 1):
        raise ValueError("keep_ratio must be in (0, 1].")

    x_np = _to_numpy(X)
    y_np = _to_numpy(y).ravel()

    if x_np.shape[0] != y_np.shape[0]:
        raise ValueError("X and y must contain the same number of samples.")

    rng = np.random.default_rng(random_state)

    if negative_label is None:
        labels, counts = np.unique(y_np, return_counts=True)
        negative_label = labels[np.argmax(counts)]

    negative_idx = np.where(y_np == negative_label)[0]
    positive_idx = np.where(y_np != negative_label)[0]

    if len(negative_idx) == 0 or len(positive_idx) == 0:
        raise ValueError("Both negative and non-negative classes must exist.")

    n_keep = max(1, int(len(negative_idx) * keep_ratio))
    kept_negative_idx = rng.choice(negative_idx, size=n_keep, replace=False)

    sampled_idx = np.concatenate([positive_idx, kept_negative_idx])
    rng.shuffle(sampled_idx)

    x_out = x_np[sampled_idx]
    y_out = y_np[sampled_idx]

    return _restore_type(X, y, x_out, y_out)


def gaussian_oversampling(
    X: ArrayLike,
    y: LabelLike,
    minority_label: Optional[Union[int, str]] = None,
    target_size: Optional[int] = None,
    noise_scale: float = 0.1,
    random_state: Optional[int] = 42,
) -> Tuple[ArrayLike, LabelLike]:
    """
    Generate synthetic minority samples using a Gaussian distribution.

    For each feature, synthetic values are drawn as:
        x_syn = x_minority_sample + N(0, sigma * noise_scale)

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
    y : array-like, shape (n_samples,)
    minority_label : int/str, optional
        Label treated as minority class. If None, least frequent class is used.
    target_size : int, optional
        Desired total number of minority samples after augmentation.
        If None, minority size is increased to match the majority class.
    noise_scale : float, default=0.1
        Controls standard deviation of Gaussian noise.
    random_state : int, optional

    Returns
    -------
    X_augmented, y_augmented : same type as input where possible
    """
    if noise_scale <= 0:
        raise ValueError("noise_scale must be > 0.")

    x_np = _to_numpy(X)
    y_np = _to_numpy(y).ravel()

    if x_np.shape[0] != y_np.shape[0]:
        raise ValueError("X and y must contain the same number of samples.")

    rng = np.random.default_rng(random_state)

    labels, counts = np.unique(y_np, return_counts=True)

    if len(labels) < 2:
        raise ValueError("At least two classes are required for oversampling.")

    if minority_label is None:
        minority_label = labels[np.argmin(counts)]

    minority_idx = np.where(y_np == minority_label)[0]
    majority_idx = np.where(y_np != minority_label)[0]

    if len(minority_idx) == 0:
        raise ValueError("No samples found for minority_label.")

    current_minority_size = len(minority_idx)
    majority_size = len(majority_idx)

    if target_size is None:
        target_size = majority_size

    if target_size <= current_minority_size:
        return _restore_type(X, y, x_np, y_np)

    n_to_generate = target_size - current_minority_size

    minority_samples = x_np[minority_idx]
    feature_std = np.std(minority_samples, axis=0)
    feature_std = np.where(feature_std == 0, 1e-6, feature_std)

    sampled_base_idx = rng.choice(current_minority_size, size=n_to_generate, replace=True)
    base_samples = minority_samples[sampled_base_idx]

    noise = rng.normal(loc=0.0, scale=feature_std * noise_scale, size=base_samples.shape)
    synthetic_samples = base_samples + noise

    x_aug = np.vstack([x_np, synthetic_samples])
    y_aug = np.concatenate([y_np, np.full(n_to_generate, minority_label, dtype=y_np.dtype)])

    return _restore_type(X, y, x_aug, y_aug)


if __name__ == "__main__":
    # Small demo with an imbalanced binary dataset.
    rng = np.random.default_rng(7)

    n_majority, n_minority = 900, 100
    x_majority = rng.normal(0.0, 1.0, size=(n_majority, 8))
    x_minority = rng.normal(2.0, 0.8, size=(n_minority, 8))

    X_demo = np.vstack([x_majority, x_minority])
    y_demo = np.array([0] * n_majority + [1] * n_minority)

    X_neg, y_neg = negative_sampling(X_demo, y_demo, negative_label=0, keep_ratio=0.25)
    X_gauss, y_gauss = gaussian_oversampling(X_demo, y_demo, minority_label=1, noise_scale=0.15)

    print("Original distribution:", dict(zip(*np.unique(y_demo, return_counts=True))))
    print("After negative sampling:", dict(zip(*np.unique(y_neg, return_counts=True))))
    print("After Gaussian oversampling:", dict(zip(*np.unique(y_gauss, return_counts=True))))
