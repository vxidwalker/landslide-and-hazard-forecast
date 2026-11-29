"""
Model training for LEWS landslide ensemble.

CRITICAL FIXES applied:
- Removed synthetic feature construction that leaked the label (NER static_risk → rainfall/soil etc.)
- Removed risk_grid synthetic samples whose features were deterministic functions of the label
- Prefer clean, balanced sources only (original Kaggle + carefully filtered unified rows)
- Reject heavily oversampled / jittered positives that caused near-perfect accuracy
- Proper stratified split, metrics beyond accuracy, class balance reporting
- Consistent 9-feature schema used by both training and prediction
"""

import logging
import math
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support, roc_auc_score
)
from pathlib import Path
from datetime import datetime, timezone
import json
from typing import Dict, Optional, List, Any

from ..core.config import config
from ..utils.helpers import risk_level

logger = logging.getLogger(__name__)

# ============================================
# 0. SHARED BUILDING BLOCKS
#    Bahdanau (additive) attention, additive residual blocks, softmax heads.
#    These are composed into every model below so the ensemble members share a
#    consistent, interpretable inductive bias.
# ============================================

# Target smoothing for the attention nets. These are small models on a few
# thousand rows and will happily memorise, pinning every output at 0 or 1.
# Smoothing the targets keeps the outputs spread so the forecast reads as a
# curve rather than a flat wall of 100s.
LABEL_SMOOTHING = 0.06


class BahdanauAttention(nn.Module):
    """
    Bahdanau / additive attention.

        score_t = vᵀ · tanh(W·h_t + U·s)
        α       = softmax(score)          # over timesteps
        context = Σ_t α_t · h_t

    Unlike dot-product attention the query and keys are combined *additively*
    inside a tanh before being projected to a scalar — this is what makes it
    "additive" attention, and it lets the model learn which day in the precursor
    window actually mattered. Returns (context, α) so the attention weights can
    be surfaced in the API response for explainability.
    """

    def __init__(self, enc_dim: int, query_dim: int = None, attn_dim: int = 64):
        super().__init__()
        query_dim = query_dim or enc_dim
        self.W = nn.Linear(enc_dim, attn_dim, bias=False)    # keys
        self.U = nn.Linear(query_dim, attn_dim, bias=False)  # query
        self.v = nn.Linear(attn_dim, 1, bias=False)          # energy

    def forward(self, keys, query=None, mask=None):
        # keys: (B, T, enc_dim) | query: (B, query_dim) — defaults to mean(keys)
        if query is None:
            query = keys.mean(dim=1)
        energy = self.v(torch.tanh(self.W(keys) + self.U(query).unsqueeze(1)))  # (B,T,1)
        energy = energy.squeeze(-1)                                            # (B,T)
        if mask is not None:
            energy = energy.masked_fill(~mask, float('-inf'))
        alpha = torch.softmax(energy, dim=1)                                   # (B,T)
        context = torch.bmm(alpha.unsqueeze(1), keys).squeeze(1)               # (B,enc_dim)
        return context, alpha


class AdditiveResidualBlock(nn.Module):
    """
    Hidden additive block: h <- h + F(h).

    The skip path carries the original hidden state forward unchanged while the
    residual branch only has to learn a *correction*. Keeps gradients healthy in
    the deeper stacks and makes each block's contribution additive (and therefore
    individually inspectable) rather than a full re-encoding.
    """

    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm(x)
        h = self.drop(self.act(self.fc1(h)))
        h = self.fc2(h)
        return x + h          # additive skip


class SoftmaxHead(nn.Module):
    """2-class softmax head; exposes P(landslide) as a scalar in [0, 1]."""

    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        return torch.softmax(self.net(x), dim=-1)[:, 1:2]   # (B,1) P(class=1)


# ============================================
# 1. PHYSICS-INFORMED NEURAL NETWORK (PINN)
# ============================================

class PhysicsInformedNN(nn.Module):
    """
    Physics-Informed NN with the infinite-slope factor of safety.

    A stack of additive residual blocks with a softmax head, trained with a
    physics-consistency term (see physics_penalty): where the slope is
    mechanically unstable (FS < 1) the loss penalises a low predicted
    probability of failure.

    The network is fed STANDARDISED features, but the factor of safety is a
    physical formula that needs slope in DEGREES and saturation as a FRACTION.
    `set_feature_scaling()` stores the scaler's mean/scale for those columns so
    the penalty can recover physical units inside training.
    """

    SLOPE_IDX = 1          # index of slope_angle_deg in the feature schema
    SAT_IDX = 2            # index of soil_saturation in the feature schema

    # Shallow-landslide parameters for weathered colluvium on NE-India hill
    # slopes: effective cohesion, friction angle, soil and water unit weights,
    # failure-plane depth.
    COHESION_KPA = 10.0
    FRICTION_DEG = 30.0
    GAMMA_SOIL = 18.0      # kN/m3
    GAMMA_WATER = 9.81     # kN/m3
    DEPTH_M = 3.0
    PHYSICS_WEIGHT = 0.5

    def __init__(self, input_dim: int, hidden_dim: int = 128, n_blocks: int = 3):
        super(PhysicsInformedNN, self).__init__()
        self.stem = nn.Linear(input_dim, hidden_dim)
        self.act = nn.GELU()
        self.blocks = nn.ModuleList([AdditiveResidualBlock(hidden_dim) for _ in range(n_blocks)])
        self.norm_out = nn.LayerNorm(hidden_dim)
        self.head = SoftmaxHead(hidden_dim)
        # Buffers so they travel with state_dict() and .to(device).
        self.register_buffer('slope_mean', torch.zeros(1))
        self.register_buffer('slope_scale', torch.ones(1))
        self.register_buffer('sat_mean', torch.zeros(1))
        self.register_buffer('sat_scale', torch.ones(1))

    def set_feature_scaling(self, mean: float, scale: float,
                            sat_mean: Optional[float] = None, sat_scale: Optional[float] = None):
        """Record how slope_angle_deg (and soil_saturation) were standardised, so FS can be un-scaled."""
        with torch.no_grad():
            self.slope_mean.fill_(float(mean))
            self.slope_scale.fill_(float(scale) if scale else 1.0)
            if sat_mean is not None:
                self.sat_mean.fill_(float(sat_mean))
                self.sat_scale.fill_(float(sat_scale) if sat_scale else 1.0)

    def forward(self, x):
        h = self.act(self.stem(x))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm_out(h))

    def slope_degrees(self, x):
        """Recover slope in degrees from the standardised input column."""
        if x.shape[1] <= self.SLOPE_IDX:
            return torch.zeros_like(x[:, 0])
        return x[:, self.SLOPE_IDX] * self.slope_scale + self.slope_mean

    def saturation(self, x):
        """Recover soil saturation (0..1) from the standardised input column."""
        if x.shape[1] <= self.SAT_IDX:
            return torch.zeros_like(x[:, 0])
        return torch.clamp(x[:, self.SAT_IDX] * self.sat_scale + self.sat_mean, 0.0, 1.0)

    def compute_factor_of_safety(self, x):
        """
        Infinite-slope factor of safety with pore-water pressure:

            FS = (c' + (gamma - m*gamma_w) * z * cos^2(beta) * tan(phi'))
                 / (gamma * z * sin(beta) * cos(beta))

        m = saturated fraction of the failure layer (soil_saturation), so rain
        that wets the slope raises pore pressure, lowers the effective normal
        stress and with it the shear strength. c' = 10 kPa, phi' = 30 deg,
        gamma = 18 kN/m3, gamma_w = 9.81 kN/m3, z = 3 m.
        """
        slope_deg = self.slope_degrees(x)
        # Clamp to a physically meaningful range: the formula diverges at 0 deg
        # (flat ground never fails in shear) and is meaningless past vertical.
        slope_deg = torch.clamp(slope_deg, min=1.0, max=85.0)
        slope_rad = slope_deg * (math.pi / 180.0)
        m = self.saturation(x)

        tan_phi = math.tan(math.radians(self.FRICTION_DEG))
        z, g, gw = self.DEPTH_M, self.GAMMA_SOIL, self.GAMMA_WATER
        numerator = self.COHESION_KPA + (g - m * gw) * z * torch.cos(slope_rad) ** 2 * tan_phi
        denominator = g * z * torch.sin(slope_rad) * torch.cos(slope_rad)
        return numerator / torch.clamp(denominator, min=1e-6)

    def physics_penalty(self, x, p):
        """
        Physics-consistency loss, coupled to the prediction p = P(landslide):

            L_phys = w * mean( max(0, 1 - FS) * (1 - p) )

        Zero on stable slopes; on unstable ones it grows with how unstable the
        slope is and how confidently the network calls it safe, and its gradient
        flows through p into the network.
        """
        fs = self.compute_factor_of_safety(x)
        instability = torch.clamp(1.0 - fs, min=0.0)
        return self.PHYSICS_WEIGHT * torch.mean(instability * (1.0 - p.reshape(-1)))


# ============================================
# 2. CNN FOR FEATURE EXTRACTION
# ============================================

class CNNLandslideDetector(nn.Module):
    """
    Conv1D feature extractor over the tabular vector.

    Upgraded: global average pooling is replaced by *Bahdanau attention pooling*
    over the feature positions — the softmax weights tell you which slice of the
    feature vector the conv stack keyed on — followed by an additive residual
    block and a softmax head.
    """

    def __init__(self, input_size: int = 14, num_classes: int = 1, channels: int = 128):
        super(CNNLandslideDetector, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1), nn.GELU(), nn.BatchNorm1d(32),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.GELU(), nn.BatchNorm1d(64),
            nn.Conv1d(64, channels, kernel_size=3, padding=1), nn.GELU(), nn.BatchNorm1d(channels),
        )
        self.attn = BahdanauAttention(enc_dim=channels, attn_dim=64)
        self.res = AdditiveResidualBlock(channels, dropout=0.3)
        self.head = SoftmaxHead(channels, hidden=64, dropout=0.3)
        self.last_attention = None    # (B, L) — kept for introspection

    def forward(self, x):
        b = x.shape[0]
        h = self.conv_layers(x.view(b, 1, -1))     # (B, C, L)
        h = h.transpose(1, 2)                      # (B, L, C)
        context, alpha = self.attn(h)              # softmax over feature positions
        self.last_attention = alpha.detach()
        return self.head(self.res(context))


# ============================================
# 2b. CNN-2D FOR SENTINEL-1 SPATIAL PATCHES
# ============================================

class SatelliteCNN2D(nn.Module):
    """
    Conv2d classifier over a Sentinel-1 (VV, VH) patch of shape (2, H, W).

    `variant` (a buffer, saved with the weights):
      0  the patch as stored: linear backscatter stretched into [0, 1]
      1  log backscatter (a dB view; SAR speckle is multiplicative, so the log
         turns it additive), and at inference the mean over the 8 rotations /
         flips of the patch, the same views the training augmentation draws.
    A package saved before the buffer existed loads as variant 0 and behaves
    exactly as it was trained.

    in_channels = 4: (VV, VH) now + (VV, VH) of a same-season REFERENCE image
    of the same spot from a quiet year. The model sees the current image and
    its CHANGE from that reference (channels 3-4 become now - reference), the
    form in which the radar signal exists: before a landslide the slope is
    brighter in VH than in a quiet year at the same place, while absolute
    brightness differs far more from place to place than from date to date.
    """

    LOG_FLOOR = 1.0 / 255.0                     # one 8-bit PNG step

    def __init__(self, in_channels: int = 2):
        super().__init__()
        self.in_channels = in_channels
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.BatchNorm2d(16), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.BatchNorm2d(32), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.BatchNorm2d(64), nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, 1), nn.Sigmoid(),
        )
        self.register_buffer('variant', torch.zeros((), dtype=torch.long))

    def _prep(self, x):
        if int(self.variant) >= 1:
            # [1/255, 1] -> [0, 1] on a log scale
            floor = math.log10(self.LOG_FLOOR)
            x = (torch.log10(x.clamp_min(self.LOG_FLOOR)) - floor) / -floor
        if x.shape[1] == 4:                      # now + change from the reference
            x = torch.cat([x[:, :2], x[:, :2] - x[:, 2:]], dim=1)
        return x

    def _single(self, x):
        return self.head(self.features(self._prep(x)))

    def forward(self, x):
        if self.training or int(self.variant) < 1 or x.shape[-1] != x.shape[-2]:
            return self._single(x)
        views = [torch.rot90(v, k, dims=(-2, -1)) for v in (x, x.flip(-1)) for k in range(4)]
        return torch.stack([self._single(v) for v in views]).mean(0)


def dihedral_augment(xb: torch.Tensor) -> torch.Tensor:
    """A random rotation (0/90/180/270 deg) and optional mirror per patch."""
    out = xb.clone()
    flip = torch.rand(len(out), device=out.device) < 0.5
    if flip.any():
        out[flip] = out[flip].flip(-1)
    k = torch.randint(0, 4, (len(out),), device=out.device)
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            out[m] = torch.rot90(out[m], r, dims=(-2, -1))
    return out


class CNN2DEnsemble(nn.Module):
    """
    The deployed CNN-2D: the mean of the k fold models of the site-grouped
    cross-validation. Each member was early-stopped on its own validation
    sites, and on a new site every member is blind to it, so the
    cross-validated score is the honest estimate for this average.
    """

    def __init__(self, members: List['SatelliteCNN2D']):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.in_channels = members[0].in_channels

    @property
    def variant(self):
        return self.members[0].variant

    def forward(self, x):
        return torch.stack([m(x) for m in self.members]).mean(0)


def load_cnn2d(state_dict, device) -> nn.Module:
    """Rebuild the CNN-2D (single model or fold ensemble) from saved weights."""
    if any(k.startswith('members.') for k in state_dict):
        n = 1 + max(int(k.split('.')[1]) for k in state_dict if k.startswith('members.'))
        members = [load_cnn2d({k[len(f'members.{i}.'):]: v for k, v in state_dict.items()
                               if k.startswith(f'members.{i}.')}, device) for i in range(n)]
        ens = CNN2DEnsemble(members).to(device)
        ens.eval()
        return ens
    # older packages have no `variant` buffer
    m = SatelliteCNN2D(in_channels=int(state_dict['features.0.weight'].shape[1])).to(device)
    missing, unexpected = m.load_state_dict(state_dict, strict=False)
    bad = [k for k in missing if k != 'variant'] + list(unexpected)
    if bad:
        raise RuntimeError(f"CNN-2D weights do not match the model: {bad}")
    m.eval()
    return m


# ============================================
# 3. RNN FOR TIME-SERIES WEATHER DATA
# ============================================

class RNNWeatherAnalyzer(nn.Module):
    """
    BiLSTM over the reshaped tabular vector.

    Upgraded: instead of taking only the final hidden state, a Bahdanau attention
    layer pools *all* timesteps (softmax-weighted), then an additive residual
    block and a softmax head. Falls back gracefully on very short sequences.
    """

    def __init__(self, input_size: int = 5, hidden_size: int = 64, num_layers: int = 2):
        super(RNNWeatherAnalyzer, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size, num_layers=num_layers,
            batch_first=True, dropout=0.2 if num_layers > 1 else 0.0, bidirectional=True,
        )
        enc = hidden_size * 2
        self.attn = BahdanauAttention(enc_dim=enc, attn_dim=64)
        self.res = AdditiveResidualBlock(enc, dropout=0.2)
        self.head = SoftmaxHead(enc, hidden=32, dropout=0.2)
        self.last_attention = None

    def forward(self, x):
        out, _ = self.lstm(x)                       # (B, T, 2H)
        context, alpha = self.attn(out, query=out[:, -1, :])   # query = last step
        self.last_attention = alpha.detach()
        return self.head(self.res(context))


# ============================================
# 3b. TEMPORAL ATTENTION NET — the real time-series model
# ============================================

class TemporalAttentionNet(nn.Module):
    """
    CNN → BiLSTM → Bahdanau attention → additive static fusion → softmax.

    This is the model that actually reads the precursor window day by day:

      seq (B, T=7, 5 daily vars)
        → Conv1d stack over the time axis        (local patterns: multi-day bursts)
        → BiLSTM                                 (ordered accumulation)
        → Bahdanau additive attention over T     (WHICH day carried the signal)
        → + projected static features            (hidden additive fusion)
        → additive residual blocks
        → 2-class softmax

    The attention weights α (one per day) are returned alongside the probability,
    so the API can say "62% of the signal came from day -4" — the explainability
    that a same-day snapshot model can never provide.
    """

    def __init__(self, n_daily_features: int = 5, n_static_features: int = 14,
                 conv_channels: int = 64, hidden_size: int = 64, n_blocks: int = 2):
        super().__init__()
        self.n_daily_features = n_daily_features
        self.n_static_features = n_static_features

        self.conv = nn.Sequential(
            nn.Conv1d(n_daily_features, 32, kernel_size=3, padding=1), nn.GELU(),
            nn.BatchNorm1d(32),
            nn.Conv1d(32, conv_channels, kernel_size=3, padding=1), nn.GELU(),
            nn.BatchNorm1d(conv_channels),
        )
        self.lstm = nn.LSTM(
            input_size=conv_channels, hidden_size=hidden_size, num_layers=2,
            batch_first=True, dropout=0.2, bidirectional=True,
        )
        enc = hidden_size * 2
        self.attn = BahdanauAttention(enc_dim=enc, query_dim=enc, attn_dim=64)
        # Static branch projected into the same space so fusion can be ADDITIVE.
        self.static_proj = nn.Sequential(
            nn.Linear(n_static_features, enc), nn.GELU(), nn.LayerNorm(enc),
        )
        self.blocks = nn.ModuleList([AdditiveResidualBlock(enc, 0.25) for _ in range(n_blocks)])
        self.norm_out = nn.LayerNorm(enc)
        self.head = SoftmaxHead(enc, hidden=64, dropout=0.25)
        self.last_attention = None

    def forward(self, seq, static):
        # seq: (B, T, F_daily) | static: (B, F_static)
        h = self.conv(seq.transpose(1, 2))          # (B, C, T)
        h = h.transpose(1, 2)                       # (B, T, C)
        out, _ = self.lstm(h)                       # (B, T, 2H)
        context, alpha = self.attn(out, query=out[:, -1, :])
        self.last_attention = alpha.detach()

        fused = context + self.static_proj(static)  # hidden additive fusion
        for blk in self.blocks:
            fused = blk(fused)
        return self.head(self.norm_out(fused)), alpha


# ============================================
# 3c. FORECAST ATTENTION NET — prediction, not just detection
# ============================================

class ForecastAttentionNet(nn.Module):
    """
    Lead-time-conditioned forecaster. Same Conv1D → BiLSTM → Bahdanau spine as
    TemporalAttentionNet, but with a learned **lead embedding** fused additively
    alongside the static features:

        fused = attention_context + static_projection + lead_embedding

    Trained on windows that END `lead` days BEFORE a real event (see
    scripts/06_build_forecast_dataset.py), so at inference it answers

        "given everything observable up to today, P(event in `lead` days)"

    Sweeping lead over 0..7 produces a forward risk curve. That is the difference
    between saying "today looks bad" and "a spike three days ago means Thursday
    looks bad" — the Nepal case, where the event day itself looked unremarkable.
    """

    def __init__(self, n_daily_features: int = 5, n_static_features: int = 14,
                 max_lead: int = 7, conv_channels: int = 64, hidden_size: int = 64,
                 n_blocks: int = 2):
        super().__init__()
        self.n_daily_features = n_daily_features
        self.n_static_features = n_static_features
        self.max_lead = max_lead

        self.conv = nn.Sequential(
            nn.Conv1d(n_daily_features, 32, kernel_size=3, padding=1), nn.GELU(),
            nn.BatchNorm1d(32),
            nn.Conv1d(32, conv_channels, kernel_size=3, padding=1), nn.GELU(),
            nn.BatchNorm1d(conv_channels),
        )
        self.lstm = nn.LSTM(
            input_size=conv_channels, hidden_size=hidden_size, num_layers=2,
            batch_first=True, dropout=0.2, bidirectional=True,
        )
        enc = hidden_size * 2
        self.attn = BahdanauAttention(enc_dim=enc, query_dim=enc, attn_dim=64)
        self.static_proj = nn.Sequential(
            nn.Linear(n_static_features, enc), nn.GELU(), nn.LayerNorm(enc),
        )
        self.lead_embed = nn.Embedding(max_lead + 1, enc)
        self.blocks = nn.ModuleList([AdditiveResidualBlock(enc, 0.25) for _ in range(n_blocks)])
        self.norm_out = nn.LayerNorm(enc)
        self.head = SoftmaxHead(enc, hidden=64, dropout=0.25)
        self.last_attention = None

    def forward(self, seq, static, lead):
        # seq: (B,T,F) | static: (B,S) | lead: (B,) long in [0, max_lead]
        h = self.conv(seq.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(h)
        context, alpha = self.attn(out, query=out[:, -1, :])
        self.last_attention = alpha.detach()

        fused = context + self.static_proj(static) + self.lead_embed(lead.clamp(0, self.max_lead))
        for blk in self.blocks:
            fused = blk(fused)
        return self.head(self.norm_out(fused)), alpha


# ============================================
# 4. MAIN MODEL TRAINER (CLEAN DATA ONLY)
# ============================================

class ModelTrainer:
    def __init__(self):
        self.model_dir = Path(config.MODEL_DIR)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")

        self.pinn = None
        self.cnn = None
        self.cnn2d = None
        self.rnn = None
        self.rf = None
        self.tempnet = None            # TemporalAttentionNet (sequence model)
        self.forecastnet = None        # ForecastAttentionNet (lead-time conditioned)
        self.forecast_seq_shape = None
        self.forecast_seq_scaler = None
        self.seq_scaler = None         # per-daily-variable scaler for the sequences
        self.seq_shape = None          # (T, F_daily)

        # Two schemas, two scalers — see load_data_from_csv for why they are not
        # merged. `scaler`/`feature_names` cover the 9 snapshot features used by
        # RF/PINN/CNN/RNN; `static_scaler`/`static_feature_names` cover the full
        # 14 used as the static branch of the attention nets.
        self.scaler = StandardScaler()
        self.feature_names = list(config.TRAINING_FEATURE_COLS)
        self.static_scaler = StandardScaler()
        self.static_feature_names = list(config.TEMPORAL_FEATURE_COLS)
        self.data_sources = []
        self.rnn_input_size = None

    # Column aliases used by every raw CSV in data/raw.
    _RENAME = {
        'Rainfall_mm': 'rainfall_mm', 'Slope_Angle': 'slope_angle_deg',
        'Soil_Saturation': 'soil_saturation', 'Vegetation_Cover': 'vegetation_cover',
        'Earthquake_Activity': 'earthquake_activity', 'Proximity_to_Water': 'proximity_to_water',
        'Soil_Type_Gravel': 'soil_type_gravel', 'Soil_Type_Sand': 'soil_type_sand',
        'Soil_Type_Silt': 'soil_type_silt', 'Landslide': 'landslide_occurred',
    }

    NEAR_DUP_TOL = 1e-3     # two rows closer than this on every input are copies

    def load_data_from_csv(self, unified_path: str = None):
        """
        Build the SNAPSHOT training matrix (the 9 columns in
        config.TRAINING_FEATURE_COLS) with no label leakage.

        Why only 9 columns
        ------------------
        The tabular members used to be trained on all 14 TEMPORAL_FEATURE_COLS,
        with the 5 precursor columns filled with a literal 0.0 for every source
        that has no date history (Kaggle, unified, NER). That made
        `rainfall_7d_sum == 0.0` an exact fingerprint of "this row came from a
        legacy file" — and the legacy files have a very different class balance
        from the temporal dataset, so the model could read the label off the
        imputation pattern. It is a leak even though no single feature is
        derived from the target.

        The fix is to stop mixing: the tabular members train on the 9 snapshot
        features that every source genuinely has, and the sequence models
        (TemporalAttentionNet / ForecastAttentionNet) train on the temporal and
        forecast datasets, where all 14 columns are real. Nothing is imputed.

        Allowed sources here:
          1. Original balanced Kaggle dataset (real features + labels)
          2. Non-synthetic rows of landslide_unified.csv
             (feature_origin in {kaggle_original, original, inventory})
          3. temporal_dataset.csv — its 9 snapshot columns are real too

        Forbidden (removed):
          - kaggle_positive_sampled+jitter rows
          - risk_grid synthetic cells (features were pure functions of the label)
          - the NER "positives" block, which set every feature except slope to a
            shared constant (rainfall 150.0, soil 0.55, ...) on rows that were
            all label=1. A single split on `rainfall_mm == 150.0` recovered the
            label perfectly — the same class of leak the header claims to have
            removed.
        """
        feature_cols = list(config.TRAINING_FEATURE_COLS)
        target_col = getattr(config, 'TRAINING_TARGET_COL', 'landslide_occurred')
        frames, sources = [], []

        def take(df: pd.DataFrame, label: str):
            """Keep a frame only if every snapshot column is genuinely present."""
            df = df.rename(columns={k: v for k, v in self._RENAME.items() if k in df.columns})
            # A source that carries both `Landslide` and `landslide_occurred`
            # ends up with two identically-named columns after the rename, which
            # makes `df[cols]` return a 2-D block and breaks pd.concat with
            # "Reindexing only valid with uniquely valued Index objects".
            if df.columns.duplicated().any():
                dupes = sorted(set(df.columns[df.columns.duplicated()]))
                logger.info(f"{label}: dropping duplicate column(s) {dupes}, keeping the first")
                df = df.loc[:, ~df.columns.duplicated()]
            missing = [c for c in feature_cols if c not in df.columns]
            if missing:
                logger.warning(f"{label}: missing {missing} — skipped (values are NOT invented)")
                return
            if target_col not in df.columns:
                logger.warning(f"{label}: no '{target_col}' column — skipped (labels are NOT invented)")
                return
            sub = df[feature_cols + [target_col]].copy()
            sub['__source'] = label
            frames.append(sub)
            sources.append(label)

        # ---- 1) Clean Kaggle dataset (balanced, real features) ----
        kaggle_path = Path(getattr(config, 'KAGGLE_DATA_PATH', config.RAW_DIR / 'kaggle_dataset.csv'))
        if kaggle_path.exists():
            kg = pd.read_csv(kaggle_path)
            if target_col not in kg.columns:
                for alt in ('Landslide', 'landslide', 'target'):
                    if alt in kg.columns:
                        kg[target_col] = kg[alt]
                        break
            take(kg, 'kaggle')
        else:
            logger.warning(f"Kaggle dataset missing: {kaggle_path}")

        # ---- 2) Unified inventory – ONLY non-synthetic rows ----
        unified = Path(unified_path) if unified_path else Path(
            getattr(config, 'UNIFIED_CSV_PATH', config.RAW_DIR / 'landslide_unified.csv')
        )
        if unified.exists():
            df = pd.read_csv(unified)
            if 'feature_origin' in df.columns:
                before = len(df)
                df = df[df['feature_origin'].isin(['kaggle_original', 'original', 'inventory'])].copy()
                logger.info(
                    f"Unified: kept {len(df)}/{before} non-synthetic rows "
                    f"(dropped jittered/oversampled positives)"
                )
            if len(df):
                take(df, 'unified')
        else:
            logger.warning(f"Unified CSV missing: {unified}")

        # ---- 3) Temporal precursor dataset (its snapshot columns are real) ----
        temporal_path = Path(getattr(config, 'TEMPORAL_DATASET_PATH',
                                     config.PROCESSED_DIR / 'temporal_dataset.csv'))
        if temporal_path.exists():
            take(pd.read_csv(temporal_path), 'temporal')
        else:
            logger.info(
                f"No temporal dataset at {temporal_path} — run "
                "scripts/05_build_temporal_dataset.py first (it also feeds the attention models)"
            )

        if not frames:
            logger.error("No clean training sources found under data/raw/")
            return None, None, None

        combined = pd.concat(frames, ignore_index=True)

        # Type coercion & drop rows with any missing feature
        for c in feature_cols:
            combined[c] = pd.to_numeric(combined[c], errors='coerce')
        combined[target_col] = pd.to_numeric(combined[target_col], errors='coerce')

        # Inputs a real-data source could not provide for a row (e.g. NDVI when
        # every recent composite was cloud-flagged) are filled with the median
        # of the REAL NER rows (temporal source) — recorded, and applied the
        # same way at prediction time.
        self.tabular_impute = {}
        for c in feature_cols:
            ref = combined.loc[combined['__source'] == 'temporal', c]
            med = ref.median() if ref.notna().any() else combined[c].median()
            med = float(med) if med == med else 0.0
            self.tabular_impute[c] = med
            n_missing = int(combined[c].isna().sum())
            if n_missing:
                logger.info(f"{c}: {n_missing} missing value(s) filled with the NER median {med:.4g}")
                combined[c] = combined[c].fillna(med)
        # Rows whose label could not be parsed are DROPPED, not silently called
        # negative — `.fillna(0)` used to invent a majority-class label.
        combined = combined.dropna(subset=feature_cols + [target_col])
        combined[target_col] = combined[target_col].astype(int).clip(0, 1)

        # Deduplicate on the features+label only (ignore the bookkeeping column),
        # comparing features rounded to 4 decimals: the unified table carries the
        # Kaggle rows again at 4-decimal precision, and an exact comparison would
        # keep both copies (one could land in train and its twin in test).
        before_dup = len(combined)
        key = combined[feature_cols].round(4)
        key[target_col] = combined[target_col]
        combined = combined.loc[~key.duplicated()].copy()
        # Rounding misses copies that straddle a rounding boundary, so a second
        # pass drops any row within NEAR_DUP_TOL on EVERY input of an earlier row
        # with the same label (Chebyshev distance).
        from sklearn.neighbors import NearestNeighbors
        vals = combined[feature_cols].to_numpy(dtype=float)
        labels = combined[target_col].to_numpy()
        nbrs = NearestNeighbors(metric='chebyshev').fit(vals)
        _, idx = nbrs.radius_neighbors(vals, radius=self.NEAR_DUP_TOL)
        drop = np.zeros(len(vals), dtype=bool)
        for i, nb in enumerate(idx):
            if any(j < i and not drop[j] and labels[j] == labels[i] for j in nb):
                drop[i] = True
        combined = combined.loc[~drop].copy()
        if before_dup != len(combined):
            logger.info(f"Removed {before_dup - len(combined)} duplicate / near-duplicate rows "
                        f"(features rounded to 4 dp, then within {self.NEAR_DUP_TOL} on every input)")
        self.duplicates_removed = int(before_dup - len(combined))

        # Per-source class balance — if one source is ~all positives the model can
        # learn the source instead of the physics, so make it visible.
        logger.info("Class balance by source:")
        for src, grp in combined.groupby('__source'):
            pos = int(grp[target_col].sum())
            logger.info(f"   {src:<10} n={len(grp):<6} pos={pos:<6} neg={len(grp) - pos:<6} "
                        f"({pos / max(1, len(grp)):.1%} positive)")

        n_pos = int(combined[target_col].sum())
        n_neg = int((combined[target_col] == 0).sum())
        logger.info(f"Clean combined set: {len(combined)} rows | positives={n_pos} | negatives={n_neg}")

        if n_neg < 50 or n_pos < 50:
            logger.warning(
                "Very few samples of one class. Model may still overfit. "
                "Consider collecting more real negatives."
            )

        X = combined[feature_cols].astype(float).values
        y = combined[target_col].astype(int).values
        # The range each input was trained on. Predictions clamp to it, so a value
        # no training row had (e.g. a 72° DEM pixel when training stops at 60°)
        # is scored as the nearest seen value instead of being extrapolated.
        self.tabular_bounds = {c: [float(X[:, j].min()), float(X[:, j].max())]
                               for j, c in enumerate(feature_cols)}
        self.feature_names = feature_cols
        self.data_sources = sorted(set(sources))

        return X, y, self.feature_names

    # ------------------------------------------------------------------
    # Shared mini-batch loop.
    #
    # PINN/CNN/RNN previously ran FULL-BATCH gradient descent: one
    # `optimizer.zero_grad(); loss.backward(); optimizer.step()` per "epoch", so
    # 100 epochs meant 100 gradient steps total for a 128-wide 3-block residual
    # net, with no shuffling and no early stopping. They were barely trained.
    # ------------------------------------------------------------------
    def _fit_torch(self, model, forward, X, y, X_val, y_val, *, name: str,
                   epochs: int = 120, batch_size: int = 128, lr: float = 1e-3,
                   patience: int = 20, extra_loss=None, X_test=None, y_test=None,
                   augment=None, return_proba: bool = False):
        """
        Mini-batch AdamW training with shuffling, grad clipping, cosine LR decay
        and early stopping on the VALIDATION split. Restores the best weights,
        then scores the untouched TEST split once (X_test/y_test). The test
        split never influences training or model selection.
        `augment` (optional) transforms each training batch; validation and
        test data are never augmented.
        """
        crit = nn.BCELoss()
        opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        Xt = torch.FloatTensor(X).to(self.device)
        yt = torch.FloatTensor(y).reshape(-1, 1).to(self.device)
        Xv = torch.FloatTensor(X_val).to(self.device)
        yv = torch.FloatTensor(y_val).reshape(-1, 1).to(self.device)

        n = len(Xt)
        best_val, best_state, bad = float('inf'), None, 0
        for epoch in range(epochs):
            model.train()
            perm = torch.randperm(n, device=self.device)
            running, nb = 0.0, 0
            for i in range(0, n, batch_size):
                idx = perm[i:i + batch_size]
                if len(idx) < 2:        # BatchNorm needs >1 sample
                    continue
                opt.zero_grad()
                xb = Xt[idx] if augment is None else augment(Xt[idx])
                # Clamp away from the open interval's endpoints: BCELoss is
                # log(p), and a saturated softmax can underflow to exactly 0 in
                # float32, giving inf/NaN. Only tempnet used to guard this.
                p = forward(model, xb).clamp(1e-6, 1 - 1e-6)
                loss = crit(p, yt[idx])
                if extra_loss is not None:
                    loss = loss + extra_loss(model, xb, p)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                running += loss.item()
                nb += 1
            sched.step()

            model.eval()
            with torch.no_grad():
                vp = forward(model, Xv).clamp(1e-6, 1 - 1e-6)
                val_loss = float(crit(vp, yv).item())
            if val_loss < best_val - 1e-5:
                best_val, bad = val_loss, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    logger.info(f"{name}: early stop at epoch {epoch} (best val loss {best_val:.4f})")
                    break
            if epoch % 20 == 0:
                logger.info(f"{name} epoch {epoch}: train {running / max(1, nb):.4f} · val {val_loss:.4f}")

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        X_eval, y_eval = (X_test, y_test) if X_test is not None else (X_val, y_val)
        with torch.no_grad():
            proba = forward(model, torch.FloatTensor(X_eval).to(self.device)).cpu().numpy().ravel()
        metrics = self._score(y_eval, proba, name)
        metrics['best_val_loss'] = round(best_val, 5)
        if return_proba:
            return metrics, proba
        return metrics

    @staticmethod
    def _score(y_true, proba, name: str) -> Dict[str, Any]:
        """Accuracy alone is misleading under imbalance — report the full set."""
        pred = (proba >= 0.5).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, pred, average='binary', zero_division=0)
        try:
            auc = float(roc_auc_score(y_true, proba))
        except ValueError:
            auc = None      # only one class present in y_true
        acc = float(accuracy_score(y_true, pred))
        logger.info(f"{name} → Acc={acc:.4f} Prec={prec:.4f} Rec={rec:.4f} "
                    f"F1={f1:.4f} AUC={auc if auc is None else round(auc, 4)}")
        return {'accuracy': acc, 'precision': float(prec), 'recall': float(rec),
                'f1': float(f1), 'auc': auc, 'n': int(len(y_true))}

    def train_pinn(self, X_train, y_train, X_val, y_val, X_test=None, y_test=None):
        """Train the Physics-Informed Neural Network."""
        logger.info("Training PINN...")
        self.pinn = PhysicsInformedNN(input_dim=X_train.shape[1]).to(self.device)
        # Teach it how slope_angle_deg and soil_saturation were standardised so
        # the FS term works in physical units (see PhysicsInformedNN docstring).
        si, wi = PhysicsInformedNN.SLOPE_IDX, PhysicsInformedNN.SAT_IDX
        if getattr(self.scaler, 'mean_', None) is not None and len(self.scaler.mean_) > max(si, wi):
            self.pinn.set_feature_scaling(self.scaler.mean_[si], self.scaler.scale_[si],
                                          self.scaler.mean_[wi], self.scaler.scale_[wi])
        else:
            logger.warning("PINN: scaler not fitted — physics penalty will use raw inputs")

        def physics(model, xb, p):
            return model.physics_penalty(xb, p)

        metrics = self._fit_torch(self.pinn, lambda m, xb: m(xb), X_train, y_train,
                                  X_val, y_val, name="PINN", extra_loss=physics,
                                  X_test=X_test, y_test=y_test)
        # How much the physics term actually acts on the training rows.
        with torch.no_grad():
            xt = torch.FloatTensor(X_train).to(self.device)
            fs = self.pinn.compute_factor_of_safety(xt)
            pen = self.pinn.physics_penalty(xt, self.pinn(xt))
        metrics['physics'] = {
            'rows_with_fs_below_1': round(float((fs < 1).float().mean()), 4),
            'fs_median': round(float(fs.median()), 3),
            'penalty_after_training': round(float(pen), 5),
            'formula': "FS = (c' + (gamma - m*gamma_w) z cos^2(b) tan(phi')) / (gamma z sin(b) cos(b)); "
                       "L = 0.5 * mean(max(0, 1-FS) * (1-p))",
            'params': {'c_kpa': PhysicsInformedNN.COHESION_KPA, 'phi_deg': PhysicsInformedNN.FRICTION_DEG,
                       'gamma': PhysicsInformedNN.GAMMA_SOIL, 'gamma_w': PhysicsInformedNN.GAMMA_WATER,
                       'z_m': PhysicsInformedNN.DEPTH_M, 'weight': PhysicsInformedNN.PHYSICS_WEIGHT},
        }
        logger.info(f"PINN physics: {metrics['physics']['rows_with_fs_below_1']:.1%} of training rows "
                    f"have FS < 1; penalty after training {metrics['physics']['penalty_after_training']}")
        return metrics

    def train_cnn(self, X_train, y_train, X_val, y_val, X_test=None, y_test=None):
        """Train the Conv1D + attention-pooling model."""
        logger.info("Training CNN...")
        self.cnn = CNNLandslideDetector(input_size=X_train.shape[1]).to(self.device)
        return self._fit_torch(self.cnn, lambda m, xb: m(xb), X_train, y_train,
                               X_val, y_val, name="CNN", X_test=X_test, y_test=y_test)

    # The RNN reads the flat feature vector as a short pseudo-sequence — one
    # step per input. This is not a real time series (that is
    # TemporalAttentionNet's job); it is a differently-shaped view of the same
    # snapshot, kept for architectural diversity. One step per feature means no
    # zero padding (the old 3x3 reshape padded the 5-input schema with zeros).
    RNN_SEQ_LEN = 3            # legacy default, used only when nothing was fitted
    RNN_FEATURES = 3

    def _to_rnn_seq(self, X: np.ndarray) -> np.ndarray:
        return X.reshape(-1, X.shape[1], 1)

    def train_rnn(self, X_train, y_train, X_val, y_val, X_test=None, y_test=None):
        """Train the BiLSTM + attention model on the reshaped feature vector."""
        logger.info("Training RNN...")
        self.rnn_seq_len, self.rnn_input_size = X_train.shape[1], 1
        self.rnn = RNNWeatherAnalyzer(input_size=1).to(self.device)
        return self._fit_torch(self.rnn, lambda m, xb: m(xb),
                               self._to_rnn_seq(X_train), y_train,
                               self._to_rnn_seq(X_val), y_val, name="RNN",
                               X_test=None if X_test is None else self._to_rnn_seq(X_test), y_test=y_test)

    def train_cnn2d_if_available(self, use_reference: bool = False, cv_folds: int = 5):
        """
        Train the Sentinel-1 CNN-2D from a local manifest, if present.

        Expected: data/satellite_cache/train/manifest.json
            [{"npy": "patch_0001.npy", "label": 1}, ...]
        Each .npy is a (2, H, W) float32 array in [0, 1].

        Score: `cv_folds`-fold cross-validation BY SITE: every patch is scored
        once by a model that never saw its site (a single 20% test split of a
        few hundred patches moves by +/-0.07 AUC on luck alone). The deployed
        model is the mean of the fold models (CNN2DEnsemble).

        `use_reference` adds a same-season reference image of a quiet year as
        two extra channels (scripts/15 --baselines). Site cross-validation
        found it no better than the current image alone (AUC 0.517 vs 0.556),
        so it is off by default.
        """
        manifest = Path(config.SATELLITE_CACHE_TRAIN_DIR) / 'manifest.json'
        if not manifest.exists():
            logger.info("CNN-2D: no satellite_cache/train/manifest.json — skipping (heuristic fallback at inference)")
            return None
        try:
            entries = json.loads(manifest.read_text())
            # With reference images, train on (now, reference) samples only; a
            # pair without a reference has none on either side.
            use_ref = use_reference and any('baseline' in e for e in entries)
            if use_ref:
                entries = [e for e in entries if 'baseline' in e]
            root = Path(config.SATELLITE_CACHE_TRAIN_DIR)
            xs, ys, coords, sources = [], [], [], []
            for e in entries:
                p = root / e['npy']
                if not p.exists() or (use_ref and not (root / e['baseline']).exists()):
                    continue
                arr = np.load(p).astype(np.float32)
                if arr.ndim == 3 and arr.shape[0] >= 2:
                    arr = arr[:2]
                    if use_ref:
                        ref = np.load(root / e['baseline']).astype(np.float32)
                        if ref.ndim != 3 or ref.shape[0] < 2 or ref.shape[1:] != arr.shape[1:]:
                            continue
                        arr = np.concatenate([arr, ref[:2]], axis=0)
                    xs.append(arr)
                    ys.append(int(e['label']))
                    coords.append(self._patch_coords(e))
                    sources.append(e.get('source', 'temporal'))
            if len(xs) < 20:
                logger.warning(f"CNN-2D: only {len(xs)} usable patches — skipping training")
                return None

            # crop to a common square (the rotation views need H == W)
            s = min(min(a.shape[1], a.shape[2]) for a in xs)
            X = np.stack([a[:, :s, :s] for a in xs]).astype(np.float32)
            y = np.array(ys, dtype=np.float32)
            sources = np.array(sources)

            if len(set(ys)) < 2:
                logger.warning("CNN-2D: patches are all one class — skipping training")
                return None

            # Splits are BY SITE: patches whose footprints overlap (the event
            # image and its quiet-date image, repeat events, double-reported
            # ones) always land on the same side, so scores are on places the
            # model never saw.
            groups = self._site_groups(coords, self.CNN2D_SITE_DEG)

            def fit(tr, va, seed, name):
                torch.manual_seed(seed)
                m = SatelliteCNN2D(in_channels=X.shape[1]).to(self.device)   # variant 0: linear input
                v = self._fit_torch(m, lambda mm, xb: mm(xb), X[tr], y[tr], X[va], y[va], name=name,
                                    epochs=100, batch_size=32, patience=20, augment=dihedral_augment)
                return m, v

            # Out-of-fold estimate: every patch scored by a model blind to its
            # site. The fold models together are the deployed model.
            oof = np.full(len(y), np.nan)
            members, fold_val_auc, fold_sizes = [], [], []
            outer = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=42)
            for k, (tv, te) in enumerate(outer.split(X, y, groups)):
                inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=7)
                a, b = next(inner.split(X[tv], y[tv], groups[tv]))
                m, v = fit(tv[a], tv[b], 42 + k, f"CNN-2D fold {k + 1}/{cv_folds}")
                m.eval()
                with torch.no_grad():
                    oof[te] = m(torch.FloatTensor(X[te]).to(self.device)).cpu().numpy().ravel()
                members.append(m)
                fold_val_auc.append(None if v['auc'] is None else round(v['auc'], 4))
                fold_sizes.append([int(len(a)), int(len(b)), int(len(te))])
            metrics = self._score(y, oof, f"CNN-2D ({cv_folds}-fold, unseen sites)")
            metrics['auc_ci95'] = self._site_bootstrap_ci(y, oof, groups)
            ne = np.isin(sources, ['ner', 'temporal'])
            if ne.sum() >= 10 and len(set(y[ne])) == 2:
                metrics['ne_india'] = self._score(y[ne], oof[ne], "CNN-2D (unseen sites, NE India)")
                metrics['ne_india']['auc_ci95'] = self._site_bootstrap_ci(y[ne], oof[ne], groups[ne])

            model = CNN2DEnsemble(members).to(self.device)
            metrics.update({
                'fold_val_auc': fold_val_auc,
                'fold_sizes_fit_val_test': fold_sizes,
                'deployed': f"mean of the {cv_folds} fold models (on a new site every member is unseen)",
                'n_patches': int(len(X)), 'n_positive': int(y.sum()),
                'n_sites': int(len(set(groups.tolist()))),
                'sources': {k: int(v) for k, v in zip(*np.unique(sources, return_counts=True))},
                'protocol': (f"{cv_folds}-fold cross-validation by site: each patch scored once by a model "
                             "that never saw its site (overlapping footprints share a fold)"),
                'design': ("paired: each landslide image has a quiet-date image of the same spot, same "
                           "season, same Sentinel-1 years (Oct 2014 - Sep 2017)"),
                'augmentation': 'random rotation (0/90/180/270) + mirror per training patch',
                'input': ('linear backscatter [0,1]; '
                          + ('current VV/VH + same-season reference image' if X.shape[1] == 4
                             else 'current VV/VH')),
                'in_channels': int(X.shape[1]),
                'variant': 0,
            })
            self.cnn2d, self.cnn2d_metrics = model.eval(), metrics
            return self.cnn2d
        except Exception as e:  # noqa: BLE001
            logger.warning(f"CNN-2D training skipped: {e}")
            self.cnn2d = None
            return None

    # Two patches closer than this on both axes overlap (patch half-width 0.03 deg).
    CNN2D_SITE_DEG = 0.06

    @staticmethod
    def _site_bootstrap_ci(y, p, groups, n: int = 1000) -> Optional[List[float]]:
        """95% interval of the AUC, resampling whole sites (patches of a site move together)."""
        rng = np.random.default_rng(0)
        sites = np.unique(groups)
        idx_by = {s: np.where(groups == s)[0] for s in sites}
        vals = []
        for _ in range(n):
            idx = np.concatenate([idx_by[s] for s in rng.choice(sites, len(sites))])
            if len(set(y[idx])) == 2:
                vals.append(roc_auc_score(y[idx], p[idx]))
        return [round(float(v), 4) for v in np.percentile(vals, [2.5, 97.5])] if vals else None

    @staticmethod
    def _patch_coords(entry) -> Optional[tuple]:
        """(lat, lon) of a manifest entry; older entries carry it only in the file name."""
        if entry.get('lat') is not None and entry.get('lon') is not None:
            return float(entry['lat']), float(entry['lon'])
        parts = Path(entry['npy']).stem.split('_')        # s1_{lat}_{lon}_{size}_{date}
        try:
            return float(parts[1]), float(parts[2])
        except (IndexError, ValueError):
            return None

    @staticmethod
    def _site_groups(coords, tol: float) -> np.ndarray:
        """Union-find site ids: patches within `tol` deg on both axes are one site."""
        n = len(coords)
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        known = sorted((i for i in range(n) if coords[i] is not None), key=lambda i: coords[i][0])
        for a, i in enumerate(known):
            for j in known[a + 1:]:
                if coords[j][0] - coords[i][0] >= tol:
                    break
                if abs(coords[j][1] - coords[i][1]) < tol:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj
        return np.array([find(i) for i in range(n)])

    def train_random_forest(self, X_train, y_train):
        """Train Random Forest model with regularization to reduce overfitting."""
        logger.info("Training Random Forest...")

        self.rf = RandomForestClassifier(
            n_estimators=150,
            max_depth=10,               # reduced from 15
            min_samples_split=10,       # increased
            min_samples_leaf=4,         # increased
            max_features='sqrt',
            random_state=42,
            n_jobs=-1,
            class_weight='balanced',
            oob_score=True
        )

        self.rf.fit(X_train, y_train)

        if hasattr(self.rf, 'feature_importances_'):
            importance = self.rf.feature_importances_
            top_idx = np.argsort(importance)[-5:][::-1]
            top_features = [
                self.feature_names[i] if i < len(self.feature_names) else f'feature_{i}'
                for i in top_idx
            ]
            logger.info(f"Top 5 features: {top_features}")
            logger.info(f"OOB score: {getattr(self.rf, 'oob_score_', None)}")

        return self.rf

    def _evaluate(self, model, X, y, name: str = "RF"):
        """Richer evaluation – accuracy alone is misleading under imbalance."""
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X)[:, 1]
            pred = (proba >= 0.5).astype(int)
        else:
            pred = model.predict(X)
            proba = pred.astype(float)

        acc = accuracy_score(y, pred)
        prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0)
        try:
            auc = roc_auc_score(y, proba)
        except Exception:
            auc = float('nan')
        cm = confusion_matrix(y, pred)

        logger.info(
            f"{name} metrics → Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  "
            f"F1={f1:.4f}  AUC={auc:.4f}"
        )
        logger.info(f"{name} confusion matrix:\n{cm}")
        return {
            'accuracy': float(acc),
            'precision': float(prec),
            'recall': float(rec),
            'f1': float(f1),
            'auc': float(auc) if not np.isnan(auc) else None,
            'confusion_matrix': cm.tolist()
        }

    # ------------------------------------------------------------------
    # Time-series attention model (CNN -> BiLSTM -> Bahdanau -> softmax)
    # ------------------------------------------------------------------
    def load_sequence_data(self):
        """
        Load genuine per-day sequences from temporal_dataset.csv.
        Returns (seq (N,T,F), static (N,n_features), y (N,)) or (None, None, None).
        Only rows carrying a real `daily_sequence` participate — legacy sources
        have no date history and are excluded rather than padded with fiction.
        """
        path = Path(getattr(config, 'TEMPORAL_DATASET_PATH', config.PROCESSED_DIR / 'temporal_dataset.csv'))
        target_col = getattr(config, 'TRAINING_TARGET_COL', 'landslide_occurred')
        if not path.exists():
            logger.info("No temporal_dataset.csv — skipping the attention sequence model")
            return None, None, None
        df = pd.read_csv(path)
        if 'daily_sequence' not in df.columns or target_col not in df.columns:
            logger.warning("temporal_dataset.csv has no `daily_sequence` column — "
                           "re-run scripts/05_build_temporal_dataset.py to add sequences")
            return None, None, None
        self._check_static_columns(df, path)

        seqs, statics, ys = [], [], []
        for _, r in df.iterrows():
            try:
                s = np.asarray(json.loads(r['daily_sequence']), dtype=np.float32)
            except Exception:
                continue
            if s.ndim != 2 or s.size == 0:
                continue
            seqs.append(s)
            statics.append(self._static_row(r))
            ys.append(int(r[target_col]))

        if not seqs:
            return None, None, None
        T = min(s.shape[0] for s in seqs)
        F = min(s.shape[1] for s in seqs)
        seq = np.stack([s[-T:, :F] for s in seqs]).astype(np.float32)
        logger.info(f"Sequence data: {seq.shape[0]} rows, {T} timesteps x {F} daily vars")
        return seq, np.asarray(statics, dtype=np.float32), np.asarray(ys, dtype=np.int64)

    def _static_row(self, row) -> List[float]:
        """
        The static vector for a temporal/forecast dataset row. Missing values
        stay NaN here and are filled by _impute_static() from recorded medians —
        a missing Sentinel-1 reading is not the same thing as 0 dB.
        """
        out = []
        for c in self.static_feature_names:
            v = row.get(c)
            try:
                f = float(v)
            except (TypeError, ValueError):
                f = float('nan')
            out.append(f)
        return out

    def _check_static_columns(self, df: pd.DataFrame, path: Path) -> None:
        missing = [c for c in self.static_feature_names if c not in df.columns]
        if missing:
            raise RuntimeError(
                f"{path.name} lacks {missing} — run scripts/09_enrich_training_data.py "
                "to fetch the vegetation / terrain / satellite inputs (they are not invented)")

    def _impute_static(self, static_raw: np.ndarray) -> np.ndarray:
        """
        Fill NaN with per-column medians fitted on the first dataset seen (temporal).
        Also widens `static_bounds` (per-input training range, over every dataset
        the attention members see) — predictions clamp to it.
        """
        bounds = getattr(self, 'static_bounds', None) or {}
        for j, c in enumerate(self.static_feature_names):
            col = static_raw[:, j]
            if np.isfinite(col).any():
                lo, hi = float(np.nanmin(col)), float(np.nanmax(col))
                if c in bounds:
                    lo, hi = min(lo, bounds[c][0]), max(hi, bounds[c][1])
                bounds[c] = [lo, hi]
        self.static_bounds = bounds
        if not getattr(self, 'static_impute', None):
            meds = {}
            for j, c in enumerate(self.static_feature_names):
                col = static_raw[:, j]
                m = float(np.nanmedian(col)) if np.isfinite(col).any() else 0.0
                meds[c] = m
            self.static_impute = meds
            filled = {c: int(np.isnan(static_raw[:, j]).sum()) for j, c in enumerate(self.static_feature_names)}
            logger.info("Static inputs filled from medians: " +
                        (", ".join(f"{c}={n}" for c, n in filled.items() if n) or "none"))
        out = static_raw.copy()
        for j, c in enumerate(self.static_feature_names):
            nan = np.isnan(out[:, j])
            out[nan, j] = self.static_impute.get(c, 0.0)
        return out

    def train_temporal_attention(self, epochs: int = 220):
        """Train TemporalAttentionNet on real day-by-day precursor windows."""
        seq, static_raw, y = self.load_sequence_data()
        if seq is None or len(seq) < 40:
            logger.warning("Not enough sequence rows — TemporalAttentionNet skipped")
            self.tempnet = None
            return None
        if len(set(y.tolist())) < 2:
            logger.warning("Sequence data is single-class — TemporalAttentionNet skipped")
            self.tempnet = None
            return None

        N, T, F = seq.shape
        self.seq_shape = (T, F)
        # The attention nets use the FULL static schema and therefore their own
        # scaler. `self.scaler` is fitted on the snapshot columns only, so
        # reusing it here would transform the wrong number of features.
        static = self.static_scaler.fit_transform(self._impute_static(static_raw))
        self.seq_scaler = StandardScaler().fit(seq.reshape(-1, F))
        seq_s = self.seq_scaler.transform(seq.reshape(-1, F)).reshape(N, T, F).astype(np.float32)

        idx_tr, idx_te = train_test_split(
            np.arange(N), test_size=0.2, random_state=42, stratify=y
        )
        # SMOTE over the flattened [sequence | static] vector, then reshape back.
        flat_tr = np.hstack([seq_s[idx_tr].reshape(len(idx_tr), -1), static[idx_tr]])
        flat_bal, y_bal = self._smote_balance(flat_tr, y[idx_tr])
        seq_tr = flat_bal[:, :T * F].reshape(-1, T, F).astype(np.float32)
        sta_tr = flat_bal[:, T * F:].astype(np.float32)

        self.tempnet = TemporalAttentionNet(
            n_daily_features=F, n_static_features=static.shape[1]
        ).to(self.device)
        crit = nn.BCELoss()
        opt = optim.AdamW(self.tempnet.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        Xs = torch.FloatTensor(seq_tr).to(self.device)
        Xt = torch.FloatTensor(sta_tr).to(self.device)
        yt = torch.FloatTensor(y_bal * (1 - 2 * LABEL_SMOOTHING) + LABEL_SMOOTHING) \
            .reshape(-1, 1).to(self.device)

        batch = 64
        n = len(Xs)
        for epoch in range(epochs):
            self.tempnet.train()
            perm = torch.randperm(n, device=self.device)
            total = 0.0
            for i in range(0, n, batch):
                b = perm[i:i + batch]
                if len(b) < 2:            # BatchNorm needs >1 sample
                    continue
                opt.zero_grad()
                p, _ = self.tempnet(Xs[b], Xt[b])
                loss = crit(p.clamp(1e-6, 1 - 1e-6), yt[b])
                loss.backward()
                nn.utils.clip_grad_norm_(self.tempnet.parameters(), 1.0)
                opt.step()
                total += loss.item()
            sched.step()
            if epoch % 40 == 0:
                logger.info(f"TemporalAttentionNet epoch {epoch}, loss {total / max(1, n // batch):.4f}")

        # Evaluate on the untouched real test split
        self.tempnet.eval()
        with torch.no_grad():
            p, alpha = self.tempnet(
                torch.FloatTensor(seq_s[idx_te]).to(self.device),
                torch.FloatTensor(static[idx_te]).to(self.device),
            )
            proba = p.cpu().numpy().ravel()
        metrics = self._score(y[idx_te], proba, "TemporalAttentionNet")
        mean_attn = alpha.cpu().numpy().mean(axis=0)
        logger.info("Mean attention by day (oldest→newest): " +
                    ", ".join(f"d-{T - 1 - i}:{w:.3f}" for i, w in enumerate(mean_attn)))
        metrics.update({
            'n_train': int(len(seq_tr)), 'n_test': int(len(idx_te)),
            'mean_attention_by_day': [float(w) for w in mean_attn],
            'window': [int(T), int(F)],
        })
        return metrics

    # ------------------------------------------------------------------
    # Forecast model — lead-time conditioned prediction
    # ------------------------------------------------------------------
    def load_forecast_data(self):
        """
        Load the lead-time labelled dataset (scripts/06_build_forecast_dataset.py).
        Returns (seq (N,T,F), static (N,S), lead (N,), y (N,)) or 4x None.
        """
        path = Path(getattr(config, 'FORECAST_DATASET_PATH', config.PROCESSED_DIR / 'forecast_dataset.csv'))
        target_col = getattr(config, 'TRAINING_TARGET_COL', 'landslide_occurred')
        if not path.exists():
            logger.info("No forecast_dataset.csv — skipping the forecast model "
                        "(run scripts/06_build_forecast_dataset.py)")
            return None, None, None, None
        df = pd.read_csv(path)
        need = {'daily_sequence', 'lead_days', target_col}
        if not need.issubset(df.columns):
            logger.warning(f"forecast_dataset.csv missing {need - set(df.columns)} — skipping")
            return None, None, None, None
        self._check_static_columns(df, path)

        seqs, statics, leads, ys, sites = [], [], [], [], []
        for _, r in df.iterrows():
            try:
                s = np.asarray(json.loads(r['daily_sequence']), dtype=np.float32)
            except Exception:
                continue
            if s.ndim != 2 or s.size == 0:
                continue
            seqs.append(s)
            statics.append(self._static_row(r))
            leads.append(int(r['lead_days']))
            ys.append(int(r[target_col]))
            # Site key: every lead window of an event and of its same-site
            # negative share it, so the split keeps them on one side.
            sites.append(f"{float(r.get('latitude', 0)):.4f}_{float(r.get('longitude', 0)):.4f}")
        self.forecast_sites = np.asarray(sites)

        if not seqs:
            return None, None, None, None
        T = min(s.shape[0] for s in seqs)
        F = min(s.shape[1] for s in seqs)
        seq = np.stack([s[-T:, :F] for s in seqs]).astype(np.float32)
        logger.info(f"Forecast data: {len(seq)} rows, {T}x{F}, leads={sorted(set(leads))}")
        return (seq, np.asarray(statics, dtype=np.float32),
                np.asarray(leads, dtype=np.int64), np.asarray(ys, dtype=np.int64))

    def train_forecast_model(self, epochs: int = 200):
        """Train ForecastAttentionNet across all lead times; report per-lead AUC."""
        seq, static_raw, lead, y = self.load_forecast_data()
        if seq is None or len(seq) < 60:
            logger.warning("Not enough forecast rows — ForecastAttentionNet skipped")
            self.forecastnet = None
            return None

        if len(set(y.tolist())) < 2:
            logger.warning("Forecast data is single-class — ForecastAttentionNet skipped")
            self.forecastnet = None
            return None

        N, T, F = seq.shape
        self.forecast_seq_shape = (T, F)
        # Own scaler, fitted on THIS dataset. It used to reuse the nowcast
        # sequence scaler whenever that had already been fitted, so the forecast
        # windows were standardised with the wrong mean/variance, and inference
        # then read `seq_shape` rather than `forecast_seq_shape`.
        static_raw = self._impute_static(static_raw)
        if not hasattr(self.static_scaler, 'mean_') or self.static_scaler.mean_ is None:
            self.static_scaler.fit(static_raw)
        static = self.static_scaler.transform(static_raw)
        self.forecast_seq_scaler = StandardScaler().fit(seq.reshape(-1, F))
        seq_s = self.forecast_seq_scaler.transform(
            seq.reshape(-1, F)).reshape(N, T, F).astype(np.float32)

        # Split by SITE: the six lead windows of an event overlap by up to six
        # days, and its matched negative shares the site, so all of a site's
        # windows go to the same side. Every site carries both labels at every
        # lead, so both splits stay balanced across labels and horizons.
        from sklearn.model_selection import GroupShuffleSplit
        sites = getattr(self, 'forecast_sites', None)
        if sites is None or len(sites) != N:
            sites = np.arange(N).astype(str)
        idx_tr, idx_te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                              .split(np.arange(N), y, groups=sites))

        # SMOTE, balanced WITHIN each lead time.
        #
        # The previous version put `lead_days` into the interpolated vector and
        # rounded it afterwards, so a synthetic point halfway between a lead-0
        # and a lead-7 sample was labelled lead=4 — a fabricated lead attached to
        # a window that means nothing at that horizon, for the one model whose
        # entire job is lead conditioning. Balancing per lead keeps every
        # synthetic sample inside the horizon it was interpolated from.
        seq_parts, sta_parts, lead_parts, y_parts = [], [], [], []
        for L in sorted(set(lead[idx_tr].tolist())):
            sel = idx_tr[lead[idx_tr] == L]
            if len(sel) == 0:
                continue
            flat = np.hstack([seq_s[sel].reshape(len(sel), -1), static[sel]])
            flat_bal, y_bal_L = self._smote_balance(flat, y[sel], label=f"lead {L}d")
            seq_parts.append(flat_bal[:, :T * F].reshape(-1, T, F).astype(np.float32))
            sta_parts.append(flat_bal[:, T * F:].astype(np.float32))
            lead_parts.append(np.full(len(flat_bal), L, dtype=np.int64))
            y_parts.append(y_bal_L)

        seq_tr = np.concatenate(seq_parts).astype(np.float32)
        sta_tr = np.concatenate(sta_parts).astype(np.float32)
        lead_tr = np.concatenate(lead_parts).astype(np.int64)
        y_bal = np.concatenate(y_parts)

        max_lead = int(max(int(lead.max()), int(lead_tr.max())))
        lead_tr = np.clip(lead_tr, 0, max_lead)
        self.forecastnet = ForecastAttentionNet(
            n_daily_features=F, n_static_features=static.shape[1], max_lead=max_lead
        ).to(self.device)
        crit = nn.BCELoss()
        opt = optim.AdamW(self.forecastnet.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        Xs = torch.FloatTensor(seq_tr).to(self.device)
        Xt = torch.FloatTensor(sta_tr).to(self.device)
        Xl = torch.LongTensor(lead_tr).to(self.device)
        # Label smoothing: without it the net drives loss to ~0 and every output
        # saturates at 0.0/1.0, which destroys the forecast CURVE (everything
        # reads 100) and makes the score uninterpretable as a probability.
        yt = torch.FloatTensor(y_bal * (1 - 2 * LABEL_SMOOTHING) + LABEL_SMOOTHING) \
            .reshape(-1, 1).to(self.device)

        batch, n = 64, len(Xs)
        for epoch in range(epochs):
            self.forecastnet.train()
            perm = torch.randperm(n, device=self.device)
            total = 0.0
            for i in range(0, n, batch):
                b = perm[i:i + batch]
                if len(b) < 2:
                    continue
                opt.zero_grad()
                p, _ = self.forecastnet(Xs[b], Xt[b], Xl[b])
                loss = crit(p.clamp(1e-6, 1 - 1e-6), yt[b])
                loss.backward()
                nn.utils.clip_grad_norm_(self.forecastnet.parameters(), 1.0)
                opt.step()
                total += loss.item()
            sched.step()
            if epoch % 40 == 0:
                logger.info(f"ForecastAttentionNet epoch {epoch}, loss {total / max(1, n // batch):.4f}")

        # Evaluate overall and per lead on the untouched real split
        self.forecastnet.eval()
        with torch.no_grad():
            p, _ = self.forecastnet(
                torch.FloatTensor(seq_s[idx_te]).to(self.device),
                torch.FloatTensor(static[idx_te]).to(self.device),
                torch.LongTensor(lead[idx_te]).to(self.device),
            )
            proba = p.cpu().numpy().ravel()
        y_te, lead_te = y[idx_te], lead[idx_te]
        pred = (proba >= 0.5).astype(int)

        def _m(mask, label):
            if mask.sum() < 4 or len(set(y_te[mask])) < 2:
                return None
            return self._score(y_te[mask], proba[mask], label)

        overall = _m(np.ones(len(y_te), dtype=bool), "ForecastAttentionNet overall")
        per_lead = {
            int(L): _m(lead_te == L, f"ForecastAttentionNet lead {L}d")
            for L in sorted(set(lead_te.tolist()))
        }
        return {'overall': overall, 'per_lead': per_lead,
                'n_train': int(len(seq_tr)), 'n_test': int(len(idx_te)),
                'split': 'by site', 'test_sites': int(len(set(sites[idx_te].tolist()))),
                'leads': sorted(set(lead.tolist())),
                'window': [int(T), int(F)], 'max_lead': int(max_lead)}

    @staticmethod
    def _smote_balance(X_train: np.ndarray, y_train: np.ndarray, label: str = "train"):
        """
        SMOTE-balance the training split only. Falls back to the original
        (imbalanced) split — never raises — if imbalanced-learn isn't installed
        or a class has too few samples for SMOTE's neighbour graph.
        """
        try:
            from imblearn.over_sampling import SMOTE
        except ImportError:
            logger.warning("imbalanced-learn not installed — training on the raw (imbalanced) split. "
                           "pip install imbalanced-learn to enable SMOTE.")
            return X_train, y_train

        counts = np.bincount(y_train.astype(int), minlength=2)
        minority = int(counts.min())
        if len(counts) < 2 or minority < 2:
            logger.warning(f"SMOTE skipped for {label} — minority class has only {minority} sample(s).")
            return X_train, y_train

        k = max(1, min(5, minority - 1))
        try:
            sm = SMOTE(random_state=42, k_neighbors=k)
            X_bal, y_bal = sm.fit_resample(X_train, y_train)
            logger.info(
                f"SMOTE [{label}]: {len(X_train)} -> {len(X_bal)} rows "
                f"(pos/neg {int(y_train.sum())}/{int((y_train == 0).sum())} -> "
                f"{int(y_bal.sum())}/{int((y_bal == 0).sum())}, k_neighbors={k})"
            )
            return X_bal, y_bal
        except Exception as e:  # noqa: BLE001
            logger.warning(f"SMOTE failed for {label} ({e}) — training on the raw split instead.")
            return X_train, y_train

    def train_all_models(self, dataset_path: str = None):
        """Train the full ensemble and write real held-out metrics to disk."""
        logger.info("Starting model training (leakage sources removed)...")

        X, y, feature_names = self.load_data_from_csv()
        if X is None:
            raise RuntimeError("Failed to load clean dataset from raw/")
        if len(set(y.tolist())) < 2:
            raise RuntimeError("Training data has only one class — cannot fit a classifier")

        # Cap size while preserving class balance
        max_samples = 20000
        if len(X) > max_samples:
            X, _, y, _ = train_test_split(
                X, y, train_size=max_samples, stratify=y, random_state=42
            )
            logger.info(f"Subsampled to {len(X)} rows for training")

        # Stratified split – CRITICAL that this happens AFTER cleaning.
        # Test (20%) is held out and scored once; a validation split carved
        # from the training rows drives early stopping.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
        )

        # Fit scaler ONLY on the fitting rows
        X_fit_scaled = self.scaler.fit_transform(X_fit)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        X_train_scaled = self.scaler.transform(X_train)

        print("\n" + "=" * 60)
        print("TRAINING ALL MODELS (CLEAN DATA – NO LEAKAGE)")
        print("=" * 60)
        print(f"Sources: {', '.join(self.data_sources) or 'none'}")
        print(f"Train: {len(X_train)}  |  Test: {len(X_test)}")
        print(f"Train pos/neg (pre-SMOTE): {int(y_train.sum())}/{int((y_train == 0).sum())}")
        print(f"Test  pos/neg: {int(y_test.sum())}/{int((y_test == 0).sum())}")
        print(f"Snapshot features ({len(feature_names)}): {feature_names}")

        # Balance the FITTING rows only (validation and test stay real) with SMOTE.
        X_train_bal, y_train_bal = self._smote_balance(X_fit_scaled, y_fit, "tabular")

        # Every member early-stops on the validation split and is scored once on
        # the untouched test split, with the full metric set.
        member_metrics = {
            'pinn': self.train_pinn(X_train_bal, y_train_bal, X_val_scaled, y_val, X_test_scaled, y_test),
            'cnn': self.train_cnn(X_train_bal, y_train_bal, X_val_scaled, y_val, X_test_scaled, y_test),
            'rnn': self.train_rnn(X_train_bal, y_train_bal, X_val_scaled, y_val, X_test_scaled, y_test),
        }
        rf_model = self.train_random_forest(X_train_bal, y_train_bal)

        # CNN-2D is trained only if pre-fetched Sentinel-1 patches are available
        # offline. Absent that, it is left as None and inference falls back to a
        # patch-statistics heuristic.
        self.train_cnn2d_if_available()
        if getattr(self, 'cnn2d_metrics', None):
            member_metrics['cnn2d'] = self.cnn2d_metrics

        # Time-series attention model over genuine day-by-day precursor windows.
        temporal_metrics = self.train_temporal_attention()
        # Lead-time conditioned forecaster: P(event in L days).
        forecast_metrics = self.train_forecast_model()

        # Test set is the REAL, un-balanced split — never SMOTE'd.
        train_metrics = self._evaluate(rf_model, X_train_bal, y_train_bal, "RF-Train(SMOTE)")
        test_metrics = self._evaluate(rf_model, X_test_scaled, y_test, "RF-Test(real)")
        member_metrics['rf'] = test_metrics

        self.save_models()

        results = {
            'total_samples': int(len(X)),
            'train_samples': int(len(X_train)),
            'fit_samples': int(len(X_fit)),
            'val_samples': int(len(X_val)),
            'test_samples': int(len(X_test)),
            'duplicates_removed': getattr(self, 'duplicates_removed', 0),
            'protocol': ('80/20 stratified train/test (seed 42); 15% of train held out as validation for '
                         'early stopping; test scored once. Duplicates removed on features rounded to 4 dp. '
                         'Forecast set split by site (all windows of a site on one side).'),
            'sources': self.data_sources,
            'features': feature_names,
            'static_features': self.static_feature_names,
            'class_balance': {
                'train_positive': int(y_train.sum()),
                'train_negative': int((y_train == 0).sum()),
                'test_positive': int(y_test.sum()),
                'test_negative': int((y_test == 0).sum()),
            },
            'member_metrics': member_metrics,
            'rf_train_metrics': train_metrics,
            'rf_test_metrics': test_metrics,
            'temporal_attention_metrics': temporal_metrics,
            'forecast_metrics': forecast_metrics,
            'rf_test_accuracy': test_metrics['accuracy'],
            'training_date': datetime.now(timezone.utc).isoformat(),
            'note': (f'Schema 6: tabular members use the {len(feature_names)} snapshot inputs every source '
                     f'has for real; the attention members use all {len(self.static_feature_names)} — '
                     'rainfall, soil moisture (surface + root zone), seismicity, temporal precursors, '
                     'temperature, MODIS vegetation, DEM terrain and Sentinel-1 backscatter. Missing '
                     'real values are filled from recorded training medians (tabular_impute / '
                     'static_impute in model.pkg); values outside the training range are '
                     'clamped to it (tabular_bounds / static_bounds).'),
            'tabular_impute': getattr(self, 'tabular_impute', {}),
            'static_impute': getattr(self, 'static_impute', {}),
            'tabular_bounds': getattr(self, 'tabular_bounds', {}),
            'static_bounds': getattr(self, 'static_bounds', {}),
        }
        self._write_metrics(results)
        self._print_summary(results)
        return results

    def _write_metrics(self, results: Dict[str, Any]):
        """
        Persist the real held-out metrics.

        The dashboard used to display a hardcoded `model_accuracy: 94.2` because
        the numbers computed here were only ever printed to the training console.
        """
        try:
            path = Path(config.MODEL_METRICS_PATH)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(results, indent=2, default=str), encoding='utf-8')
            logger.info(f"Metrics written to {path}")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Could not write metrics file: {e}")

    @staticmethod
    def _print_summary(r: Dict[str, Any]):
        def fmt(v, spec='.4f'):
            return 'n/a' if v is None else format(v, spec)

        print("\n" + "=" * 60)
        print("MODEL TRAINING COMPLETE")
        print("=" * 60)
        print(f"Total samples: {r['total_samples']}  "
              f"(train {r['train_samples']} / test {r['test_samples']})")
        print("\nPer-member metrics on the untouched real test split:")
        print(f"  {'model':<10} {'acc':>7} {'prec':>7} {'rec':>7} {'f1':>7} {'auc':>7}")
        for name, m in (r.get('member_metrics') or {}).items():
            if not m:
                continue
            print(f"  {name:<10} {fmt(m.get('accuracy')):>7} {fmt(m.get('precision')):>7} "
                  f"{fmt(m.get('recall')):>7} {fmt(m.get('f1')):>7} {fmt(m.get('auc')):>7}")

        tm = r.get('temporal_attention_metrics')
        if tm:
            print("-" * 60)
            print("TemporalAttentionNet (CNN→BiLSTM→Bahdanau→softmax)")
            print(f"  Acc={fmt(tm.get('accuracy'))}  F1={fmt(tm.get('f1'))}  AUC={fmt(tm.get('auc'))}")
            attn = tm.get('mean_attention_by_day') or []
            if attn:
                n = len(attn)
                print("  Mean attention:   " +
                      "  ".join(f"d-{n - 1 - i}={w:.3f}" for i, w in enumerate(attn)))

        fm = r.get('forecast_metrics')
        if fm and fm.get('overall'):
            o = fm['overall']
            print("-" * 60)
            print("ForecastAttentionNet (lead-time conditioned prediction)")
            print(f"  Overall:  Acc={fmt(o.get('accuracy'))}  F1={fmt(o.get('f1'))}  "
                  f"AUC={fmt(o.get('auc'))}")
            print("  Per lead (how far ahead it can see):")
            for L, m in sorted((fm.get('per_lead') or {}).items()):
                if m:
                    print(f"    +{L}d ahead:  Acc={fmt(m.get('accuracy'), '.3f')}  "
                          f"F1={fmt(m.get('f1'), '.3f')}  AUC={fmt(m.get('auc'), '.3f')}  "
                          f"(n={m.get('n')})")
        print("=" * 60)

    def save_models(self):
        """Save all trained models into a single package."""
        try:
            model_path = self.model_dir / 'model.pkg'

            model_package = {
                'pinn_state_dict': self.pinn.state_dict() if self.pinn else None,
                'cnn_state_dict': self.cnn.state_dict() if self.cnn else None,
                'cnn2d_state_dict': self.cnn2d.state_dict() if self.cnn2d else None,
                'rnn_state_dict': self.rnn.state_dict() if self.rnn else None,
                'tempnet_state_dict': self.tempnet.state_dict() if self.tempnet else None,
                'forecastnet_state_dict': self.forecastnet.state_dict() if self.forecastnet else None,
                'forecast_seq_shape': self.forecast_seq_shape,
                'forecast_seq_scaler': self.forecast_seq_scaler,
                'forecast_max_lead': getattr(self.forecastnet, 'max_lead', None) if self.forecastnet else None,
                'seq_scaler': self.seq_scaler,
                'seq_shape': self.seq_shape,
                'rf_model': self.rf,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'static_scaler': self.static_scaler if self.tempnet or self.forecastnet else None,
                'static_feature_names': self.static_feature_names,
                'rnn_input_size': self.rnn_input_size,
                'rnn_seq_len': getattr(self, 'rnn_seq_len', self.RNN_SEQ_LEN),
                # Medians used for missing inputs at training — predictions fill
                # gaps with the same values (e.g. no Sentinel-1 scene, cloudy NDVI).
                'tabular_impute': getattr(self, 'tabular_impute', {}),
                'static_impute': getattr(self, 'static_impute', {}),
                # Training range per input — predictions clamp to it (no extrapolation).
                'tabular_bounds': getattr(self, 'tabular_bounds', {}),
                'static_bounds': getattr(self, 'static_bounds', {}),
                'training_date': datetime.now(timezone.utc).isoformat(),
                'schema_version': '6.0-all-inputs',
            }
            # NOTE: the model CLASSES are deliberately not pickled any more.
            # Storing `PhysicsInformedNN` (etc.) as a value made the package
            # depend on this module's exact import path, so any refactor broke
            # every saved model. State dicts plus the shapes above are enough.

            joblib.dump(model_package, model_path)
            logger.info(f"Model package saved to: {model_path}")

        except Exception as e:  # noqa: BLE001
            logger.error(f"Error saving models: {e}")

    def load_models(self):
        """
        Load a saved package back into this trainer.

        This used to restore only scaler/rf/pinn/cnn/rnn — cnn2d, tempnet,
        forecastnet and the sequence scalers were saved but never loaded, so a
        round-trip silently dropped half the ensemble.
        """
        try:
            model_path = self.model_dir / 'model.pkg'
            if not model_path.exists():
                logger.warning("Model package not found. Please train first.")
                return False

            pkg = joblib.load(model_path)

            self.scaler = pkg.get('scaler')
            self.rf = pkg.get('rf_model')
            self.feature_names = pkg.get('feature_names', self.feature_names)
            self.static_feature_names = pkg.get('static_feature_names', self.static_feature_names)
            self.static_scaler = pkg.get('static_scaler') or self.static_scaler
            self.seq_scaler = pkg.get('seq_scaler')
            self.seq_shape = pkg.get('seq_shape')
            self.forecast_seq_scaler = pkg.get('forecast_seq_scaler') or self.seq_scaler
            self.forecast_seq_shape = pkg.get('forecast_seq_shape') or self.seq_shape
            self.rnn_input_size = pkg.get('rnn_input_size', self.RNN_FEATURES)

            n_tab = len(self.feature_names)
            n_static = len(self.static_feature_names)

            if pkg.get('pinn_state_dict'):
                self.pinn = PhysicsInformedNN(input_dim=n_tab).to(self.device)
                self.pinn.load_state_dict(pkg['pinn_state_dict'], strict=False)
                self.pinn.eval()

            if pkg.get('cnn_state_dict'):
                self.cnn = CNNLandslideDetector(input_size=n_tab).to(self.device)
                self.cnn.load_state_dict(pkg['cnn_state_dict'])
                self.cnn.eval()

            if pkg.get('rnn_state_dict'):
                self.rnn = RNNWeatherAnalyzer(input_size=self.rnn_input_size).to(self.device)
                self.rnn.load_state_dict(pkg['rnn_state_dict'])
                self.rnn.eval()

            if pkg.get('cnn2d_state_dict'):
                self.cnn2d = load_cnn2d(pkg['cnn2d_state_dict'], self.device)

            if pkg.get('tempnet_state_dict') and self.seq_shape:
                _T, F = self.seq_shape
                self.tempnet = TemporalAttentionNet(
                    n_daily_features=F, n_static_features=n_static).to(self.device)
                self.tempnet.load_state_dict(pkg['tempnet_state_dict'])
                self.tempnet.eval()

            if pkg.get('forecastnet_state_dict') and self.forecast_seq_shape:
                _T, F = self.forecast_seq_shape
                self.forecastnet = ForecastAttentionNet(
                    n_daily_features=F, n_static_features=n_static,
                    max_lead=pkg.get('forecast_max_lead') or 7).to(self.device)
                self.forecastnet.load_state_dict(pkg['forecastnet_state_dict'])
                self.forecastnet.eval()

            logger.info("Models loaded successfully")
            return True

        except Exception as e:  # noqa: BLE001
            logger.error(f"Error loading models: {e}")
            return False

    def predict(self, features: np.ndarray) -> Dict:
        """
        Equal-weight ensemble over the tabular members. `features` must be
        (n_features,) or (1, n_features) matching self.feature_names.

        Serving uses PredictionService; this stays for offline checks.
        """
        try:
            if features.ndim == 1:
                features = features.reshape(1, -1)
            if features.shape[1] != len(self.feature_names):
                raise ValueError(
                    f"expected {len(self.feature_names)} features "
                    f"({self.feature_names}), got {features.shape[1]}"
                )

            fs = self.scaler.transform(features)
            ft = torch.FloatTensor(fs).to(self.device)

            predictions = {}
            for name, model in (('pinn', self.pinn), ('cnn', self.cnn)):
                if model is not None:
                    with torch.no_grad():
                        predictions[name] = float(model(ft).item())
            if self.rnn is not None:
                with torch.no_grad():
                    seq = torch.FloatTensor(self._to_rnn_seq(fs)).to(self.device)
                    predictions['rnn'] = float(self.rnn(seq).item())
            if self.rf is not None:
                predictions['rf'] = float(self.rf.predict_proba(fs)[0][1])

            # Mean over the members that are actually present.
            #
            # The old code multiplied each member by a fixed 0.25 and summed over
            # a hardcoded key list, so a package with only the RF loaded could
            # never score above 0.25 and every location read "SAFE".
            values = [v for v in predictions.values() if v is not None]
            ensemble_score = float(np.mean(values)) if values else 0.0

            return {
                'ensemble_score': ensemble_score,
                'individual_predictions': predictions,
                # Same 5-tier scale as the API and the frontend. This method used
                # to use its own HIGH/MEDIUM/LOW/SAFE thresholds.
                'risk_level': risk_level(ensemble_score),
                'members': sorted(predictions.keys()),
                'timestamp': datetime.now(timezone.utc).isoformat(),
            }

        except Exception as e:  # noqa: BLE001
            logger.error(f"Prediction error: {e}")
            return {'error': str(e)}
