# scripts/my_models.py
"""Input features and models for my experiments (the baseline MLP stays in p3_train_mlp.py)."""

import numpy as np
import torch
import torch.nn as nn

from p3_train_mlp import ActionMLP

FPS = 30
L_HIP, R_HIP = 23, 24
# MediaPipe left/right landmark pairs (nose 0 has no pair)
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
            (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
MIRROR_INDEX = np.arange(33)
for a, b in LR_PAIRS:
    MIRROR_INDEX[a], MIRROR_INDEX[b] = b, a


def face_forward(X):
    """Rotate each window about the vertical (y) axis so the window's mean
    left->right hip direction points along -x (as in the front-facing videos).
    Removes the camera-angle difference between videos; motion inside the
    window is kept because one rotation is used for all 30 frames."""
    P = X.reshape(len(X), X.shape[1], 33, 3)
    hip = (P[:, :, R_HIP] - P[:, :, L_HIP]).mean(axis=1)          # (N, 3)
    theta = np.arctan2(hip[:, 2], hip[:, 0])                       # angle in the x-z plane
    a = np.pi - theta                                              # rotate hip vector onto -x
    c, s = np.cos(a)[:, None, None], np.sin(a)[:, None, None]
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    out = np.stack([c * x - s * z, y, s * x + c * z], axis=-1)
    return out.reshape(X.shape).astype(np.float32)


def mirror(X):
    """Left-right mirror: flip x and swap left/right landmarks (a right-hand
    wave becomes a left-hand wave). Used as training augmentation."""
    P = X.reshape(len(X), X.shape[1], 33, 3)[:, :, MIRROR_INDEX].copy()
    P[..., 0] *= -1
    return P.reshape(X.shape).astype(np.float32)


def make_features(X, features):
    """X: (N, 30, 99) joint positions -> model input (N, 30, C).
    pos      : raw positions (baseline)                C = 99
    pos_vel  : + velocity in m/s                       C = 198
    rot      : positions rotated to face forward       C = 99
    rot_vel  : rot + velocity                          C = 198
    rot_upper_vel : body-relative upper-body positions and velocity C = 54"""
    X = np.asarray(X, dtype=np.float32)
    if features.startswith("rot"):
        X = face_forward(X)
    if features in ("pos", "rot"):
        return X
    if features in ("pos_vel", "rot_vel"):
        vel = np.diff(X, axis=1, prepend=X[:, :1]) * FPS
        return np.concatenate([X, vel], axis=2).astype(np.float32)
    if features == "rot_upper_vel":
        P = X.reshape(len(X), X.shape[1], 33, 3)
        hip = (P[:, :, L_HIP] + P[:, :, R_HIP]) / 2.0
        shoulder_mid = (P[:, :, 11] + P[:, :, 12]) / 2.0
        torso_scale = np.linalg.norm(shoulder_mid - hip, axis=2).mean(axis=1)
        torso_scale = np.maximum(torso_scale, 1e-3)[:, None, None]

        upper_ids = [11, 12, 13, 14, 15, 16, 23, 24]
        relative = (P[:, :, upper_ids] - hip[:, :, None, :]) / torso_scale[:, :, None]
        upper = relative.reshape(len(X), X.shape[1], -1)
        hip_position = hip / torso_scale
        position = np.concatenate([upper, hip_position], axis=2)
        velocity = np.diff(position, axis=1, prepend=position[:, :1]) * FPS
        velocity = np.clip(velocity, -8.0, 8.0)
        return np.concatenate([position, velocity], axis=2).astype(np.float32)
    raise ValueError(f"unknown features: {features}")


def fit_feature_scaler(X):
    """Fit per-channel standardization on training windows only."""
    mean = np.mean(X, axis=(0, 1)).astype(np.float32)
    std = np.std(X, axis=(0, 1)).astype(np.float32)
    std = np.maximum(std, 1e-5)
    return mean, std


def apply_feature_scaler(X, mean, std):
    """Apply train-fold channel statistics to a set of windows."""
    return ((np.asarray(X, dtype=np.float32) - np.asarray(mean)[None, None, :]) /
            np.asarray(std)[None, None, :]).astype(np.float32)


def apply_motion_override(probs, features, pet_index, reach_index, threshold=0.25):
    """Favor repeated late forearm motion over a reach-and-hold prediction.

    For `rot_upper_vel`, features 36 and 42 are normalized right-elbow and
    right-wrist lateral velocities. Their signed average tracks shared
    side-to-side movement of the forearm. The first half contains the shared
    reach-up phase, so this rule checks only the second half.
    """
    adjusted = np.asarray(probs, dtype=np.float32).copy()
    features = np.asarray(features, dtype=np.float32)
    late_start = features.shape[1] // 2
    elbow_lateral = features[:, late_start:, 36]
    wrist_lateral = features[:, late_start:, 42]
    late_activity = np.mean(np.abs((elbow_lateral + wrist_lateral) * 0.5), axis=1)
    apply = (late_activity > threshold) & (adjusted[:, reach_index] > adjusted[:, pet_index])
    old_pet = adjusted[apply, pet_index].copy()
    adjusted[apply, pet_index] = adjusted[apply, reach_index]
    adjusted[apply, reach_index] = old_pet
    return adjusted


class TemporalCNN(nn.Module):
    """1D convolution over time: looks at short motion patterns, shares weights across frames."""

    def __init__(self, in_channels, num_classes, hidden=64, kernel=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel, padding=kernel // 2),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):                      # x: (N, T, C)
        return self.net(x.transpose(1, 2))     # Conv1d wants (N, C, T)


class SmallTemporalCNN(nn.Module):
    """Compact upper-body temporal classifier with mean and max pooling."""

    def __init__(self, in_channels, num_classes, hidden=32):
        super().__init__()
        self.hidden = hidden
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pool_mean = nn.AdaptiveAvgPool1d(1)
        self.pool_max = nn.AdaptiveMaxPool1d(1)
        self.head = nn.Sequential(nn.Linear(hidden * 2, 32), nn.ReLU(), nn.Dropout(0.25),
                                  nn.Linear(32, num_classes))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2))
        pooled = torch.cat([self.pool_mean(h), self.pool_max(h)], dim=1).squeeze(-1)
        return self.head(pooled)


class MotionAwareCNN(SmallTemporalCNN):
    """Temporal CNN with explicit right-wrist motion-versus-hold summaries.

    Expects `rot_upper_vel`: 27 position channels followed by 27 velocity
    channels. It measures lateral wrist activity in the early and late halves,
    lateral range, reversal count, and 3D wrist speed.
    """

    def __init__(self, in_channels, num_classes, hidden=32):
        super().__init__(in_channels, num_classes, hidden=hidden)
        self.head = nn.Sequential(nn.Linear(hidden * 2 + 8, 32), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(32, num_classes))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2))
        pooled = torch.cat([self.pool_mean(h), self.pool_max(h)], dim=1).squeeze(-1)

        # `rot_upper_vel` packs the right wrist at x/y/z channels 15:18, then
        # the corresponding velocity at channels 42:45.
        wrist_x = x[:, :, 15]
        wrist_velocity = x[:, :, 42:45]
        lateral_velocity = wrist_velocity[:, :, 0]
        mid = max(x.shape[1] // 2, 1)
        early_activity = lateral_velocity[:, :mid].abs().mean(dim=1)
        late_activity = lateral_velocity[:, mid:].abs().mean(dim=1)
        smooth_lateral = torch.nn.functional.avg_pool1d(
            lateral_velocity.unsqueeze(1), kernel_size=3, stride=1, padding=1
        ).squeeze(1)
        reversals = ((smooth_lateral[:, 1:] * smooth_lateral[:, :-1]) < 0).float().mean(dim=1)
        late_x = wrist_x[:, mid:]
        late_range = late_x.amax(dim=1) - late_x.amin(dim=1)
        full_range = wrist_x.amax(dim=1) - wrist_x.amin(dim=1)
        speed_3d = torch.linalg.vector_norm(wrist_velocity, dim=2)
        early_speed = speed_3d[:, :mid].mean(dim=1)
        late_speed = speed_3d[:, mid:].mean(dim=1)
        activity_ratio = late_activity / (early_activity + 1e-4)
        stats = torch.stack([early_activity, late_activity, activity_ratio, reversals,
                             late_range, full_range, early_speed, late_speed], dim=1)
        return self.head(torch.cat([pooled, stats], dim=1))


class TemporalGRU(nn.Module):
    """Small bidirectional recurrent model for ordered upper-body motion."""

    def __init__(self, in_channels, num_classes, hidden=32):
        super().__init__()
        self.gru = nn.GRU(in_channels, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(hidden * 4, 32), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(32, num_classes))

    def forward(self, x):
        h, _ = self.gru(x)
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=1)
        return self.head(pooled)


def build_model(name, seq_len, in_channels, num_classes):
    if name == "mlp":
        return ActionMLP(input_size=seq_len * in_channels, num_classes=num_classes)
    if name == "cnn":
        return TemporalCNN(in_channels, num_classes)
    if name == "small_cnn":
        return SmallTemporalCNN(in_channels, num_classes)
    if name == "motion_cnn":
        return MotionAwareCNN(in_channels, num_classes)
    if name == "gru":
        return TemporalGRU(in_channels, num_classes)
    raise ValueError(f"unknown model: {name}")


def count_params(model):
    return sum(p.numel() for p in model.parameters())
