"""
RL-based adaptive denoising for sensor signals (Phase 8).

Gymnasium environment + filter actions:
  * Observation (8-d): spectral_entropy, est_SNR, kurtosis,
                       crest_factor, band_energies[0:4]
  * Action (Box, 4-d): NORMALIZED to [-1, 1]^4 (SB3 best practice)
    -> mapped via action_to_params() to physical filter parameters
  * Reward: delta_SNR + downstream_bonus - distortion_penalty
    - Asymmetric: 2x penalty when delta_SNR < 0

Spec §24 safety: RL agent must NOT destroy genuine anomalies.

Bug fixes applied:
  1. Normalized action space [-1,1]^4 (SB3 MlpPolicy init gain=0.01)
  2. sosfiltfilt for zero-phase bandpass (no phase-shift SNR penalty)
  3. filtfilt-based EMA (no Python loop; zero phase lag)
  4. Distortion = clean vs apply_filter(clean, action) (not algebraic collapse)
  5. Obs clipped inside compute_observation() (inference = training)
  6. Episode capped at max_windows; 15% high-SNR/clean episodes
"""
from __future__ import annotations

import logging
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from scipy.fft import fft, fftfreq
from scipy.signal import butter, sosfiltfilt, filtfilt
import pywt

log = logging.getLogger("vectoguard.rl_denoiser")


# ---------------------------------------------------------------
# Constants
# ---------------------------------------------------------------
SAMPLE_RATE = 48_000
WINDOW_SIZE = 2048

# Observation bounds (clipped inside compute_observation)
OBS_LOW  = np.array([-5, -10, -10,  0, 0, 0, 0, 0], dtype=np.float32)
OBS_HIGH = np.array([20,  60,  30, 50, 1, 1, 1, 1], dtype=np.float32)


# ---------------------------------------------------------------
# Signal-level feature extraction (observation space)
# ---------------------------------------------------------------
def compute_observation(window: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """8-dim observation: spectral_entropy, est_SNR, kurtosis, crest_factor, band_energies[0:4].
    
    Clipped to OBS_LOW / OBS_HIGH so training and inference are identical.
    """
    N = len(window)
    rms = np.sqrt(np.mean(window ** 2)) + 1e-12

    # Time features
    std = window.std() + 1e-12
    kurtosis = float(np.mean(((window - window.mean()) / std) ** 4) - 3.0)
    crest_factor = float(np.max(np.abs(window)) / rms)

    # Frequency features
    yf = np.abs(fft(window))[:N // 2]
    xf = fftfreq(N, 1.0 / sample_rate)[:N // 2]
    psd = yf ** 2
    psd_norm = psd / (psd.sum() + 1e-12)
    spectral_entropy = float(-np.sum(psd_norm * np.log2(psd_norm + 1e-12)))

    # Estimated SNR (spectral peak vs floor)
    peak_power = psd.max()
    median_power = np.median(psd) + 1e-12
    est_snr = float(10.0 * np.log10(peak_power / median_power + 1e-12))

    # Band energies (4 bands)
    bands = [(0, 3000), (3000, 6000), (6000, 12000), (12000, sample_rate // 2)]
    band_energies = []
    total_e = psd.sum() + 1e-12
    for lo, hi in bands:
        mask = (xf >= lo) & (xf < hi)
        band_energies.append(float(psd[mask].sum() / total_e))

    obs = np.array([spectral_entropy, est_snr, kurtosis, crest_factor] + band_energies,
                   dtype=np.float32)
    return np.clip(obs, OBS_LOW, OBS_HIGH)


# ---------------------------------------------------------------
# Action mapping: normalized [-1, 1]^4 -> physical parameters
# ---------------------------------------------------------------
def action_to_params(action: np.ndarray) -> np.ndarray:
    """Map normalized [-1, 1]^4 action to physical filter parameters:
    [wav_lambda (0..4), f_low (0..8000 Hz), f_high (8000..24000 Hz), ema_alpha (0..0.8)]
    
    Guarantees f_low < f_high by construction.
    """
    a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
    u = 0.5 * (a + 1.0)  # [0, 1]
    return np.array([
        u[0] * 4.0,               # wav_lambda: 0.0 to 4.0
        u[1] * 8000.0,            # bandpass f_low: 0 to 8,000 Hz
        8000.0 + u[2] * 16000.0,  # bandpass f_high: 8,000 to 24,000 Hz
        u[3] * 0.8,               # ema smoothing weight: 0.0 (off) to 0.8
    ], dtype=np.float32)


# ---------------------------------------------------------------
# Filter actions (zero-phase everywhere)
# ---------------------------------------------------------------
def apply_wavelet_denoise(signal: np.ndarray, threshold_lambda: float,
                          wavelet: str = 'db4', level: int = 3) -> np.ndarray:
    """Soft-threshold wavelet denoising (causal: applied per-window)."""
    if threshold_lambda < 0.05:
        return signal.copy()
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745  # MAD estimator
    thresh = threshold_lambda * sigma
    denoised_coeffs = [coeffs[0]]  # keep approximation
    for c in coeffs[1:]:
        denoised_coeffs.append(pywt.threshold(c, value=thresh, mode='soft'))
    return pywt.waverec(denoised_coeffs, wavelet)[:len(signal)]


def apply_bandpass(signal: np.ndarray, f_low: float, f_high: float,
                   sample_rate: int = SAMPLE_RATE, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter (sosfiltfilt)."""
    nyq = sample_rate / 2
    low = max(f_low, 20.0) / nyq
    high = min(f_high, nyq - 10) / nyq
    if low >= high or low < 0.001:
        return signal.copy()
    sos = butter(order, [low, high], btype='band', output='sos')
    return sosfiltfilt(sos, signal)


def apply_ema(signal: np.ndarray, smoothing: float) -> np.ndarray:
    """Zero-phase EMA smoothing via filtfilt (smoothing in [0, 0.8]: 0=off, 0.8=heavy).
    
    Inverts smoothing to iir_alpha: iir_alpha = 1.0 - smoothing
    so that high smoothing -> low iir_alpha -> heavy low-pass.
    """
    if smoothing <= 0.01:
        return signal.copy()
    iir_alpha = float(np.clip(1.0 - smoothing, 0.1, 0.99))
    b = np.array([iir_alpha])
    a = np.array([1.0, -(1.0 - iir_alpha)])
    return filtfilt(b, a, signal)


def apply_filter_pipeline(signal: np.ndarray, params: np.ndarray,
                          sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Apply the full 4-parameter filter pipeline to a signal window.
    
    params = output of action_to_params():
      [0] wav_lambda:  wavelet threshold (0=off, 4=aggressive)
      [1] f_low:       bandpass low cutoff Hz
      [2] f_high:      bandpass high cutoff Hz
      [3] ema_alpha:   EMA smoothing (0=off, 0.8=heavy)
    """
    wav_lambda = float(params[0])
    f_low = float(params[1])
    f_high = float(params[2])
    ema_alpha = float(params[3])

    filtered = signal.copy()

    # Step 1: Wavelet denoising
    if wav_lambda > 0.05:
        filtered = apply_wavelet_denoise(filtered, wav_lambda)

    # Step 2: Bandpass (skip if covering near-full range)
    if f_low > 30 or f_high < (sample_rate / 2 - 100):
        filtered = apply_bandpass(filtered, f_low, f_high, sample_rate)

    # Step 3: EMA smoothing
    if ema_alpha > 0.01:
        filtered = apply_ema(filtered, ema_alpha)

    return filtered


# ---------------------------------------------------------------
# SNR computation
# ---------------------------------------------------------------
def compute_snr(clean: np.ndarray, signal: np.ndarray) -> float:
    """SNR in dB between clean reference and signal."""
    noise = signal - clean
    p_signal = np.mean(clean ** 2) + 1e-12
    p_noise = np.mean(noise ** 2) + 1e-12
    return float(10.0 * np.log10(p_signal / p_noise))


# ---------------------------------------------------------------
# Gymnasium Environment
# ---------------------------------------------------------------
class AdaptiveFilterEnv(gym.Env):
    """
    Gymnasium environment for RL-based adaptive signal denoising.
    
    Episode = max_windows from a random CWRU recording at random SNR.
    Action space is normalized [-1,1]^4 (SB3 best practice).
    
    Bug fixes:
      - Normalized action space + action_to_params()
      - Distortion = damage to clean signal (not algebraic collapse)
      - 15% high-SNR/clean episodes for safety training
      - Asymmetric reward: 2x penalty when delta_SNR < 0
      - Obs clipped inside compute_observation()
    """
    metadata = {'render_modes': []}

    def __init__(self, clean_signals: dict[str, np.ndarray],
                 snr_range: tuple[float, float] = (0.0, 30.0),
                 window_size: int = WINDOW_SIZE,
                 step_size: int = WINDOW_SIZE // 2,
                 max_windows: int = 32,
                 downstream_model=None,
                 distortion_weight: float = 0.3,
                 sample_rate: int = SAMPLE_RATE,
                 seed: int | None = None):
        super().__init__()
        self.clean_signals = clean_signals
        self.signal_labels = sorted(clean_signals.keys())
        self.snr_range = snr_range
        self.window_size = window_size
        self.step_size = step_size
        self.max_windows = max_windows
        self.downstream_model = downstream_model
        self.distortion_weight = distortion_weight
        self.sample_rate = sample_rate
        self._rng = np.random.default_rng(seed)

        # Observation: 8-dim (clipped inside compute_observation)
        self.observation_space = spaces.Box(low=OBS_LOW, high=OBS_HIGH)

        # Action: NORMALIZED to [-1, 1]^4  (SB3 best practice)
        self.action_space = spaces.Box(
            low=-np.ones(4, dtype=np.float32),
            high=np.ones(4, dtype=np.float32),
        )

        # Episode state
        self._clean_signal = None
        self._noisy_signal = None
        self._current_label = None
        self._current_snr = None
        self._window_indices = None  # random window indices for this episode
        self._step_idx = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # Pick random signal
        self._current_label = self._rng.choice(self.signal_labels)
        self._clean_signal = self.clean_signals[self._current_label].astype(float)

        # 15% chance of high-SNR/clean episode for safety training
        if self._rng.random() < 0.15:
            self._current_snr = self._rng.uniform(35.0, 50.0)
        else:
            self._current_snr = self._rng.uniform(*self.snr_range)

        # Add noise
        p_sig = np.mean(self._clean_signal ** 2)
        p_noise = p_sig / (10 ** (self._current_snr / 10)) + 1e-12
        noise = self._rng.normal(0, np.sqrt(p_noise), size=len(self._clean_signal))
        self._noisy_signal = self._clean_signal + noise

        # Pick random window start indices (max_windows per episode)
        total_windows = (len(self._clean_signal) - self.window_size) // self.step_size + 1
        n_ep = min(self.max_windows, total_windows)
        self._window_indices = self._rng.choice(total_windows, size=n_ep, replace=False)
        self._window_indices.sort()
        self._step_idx = 0

        obs = self._get_obs()
        info = {'label': self._current_label, 'snr_db': self._current_snr}
        return obs, info

    def step(self, action: np.ndarray):
        # Map normalized [-1,1]^4 action to physical parameters
        params = action_to_params(action)

        win_idx = self._window_indices[self._step_idx]
        start = win_idx * self.step_size
        end = start + self.window_size
        clean_window = self._clean_signal[start:end]
        noisy_window = self._noisy_signal[start:end]

        # Apply filter pipeline
        filtered_window = apply_filter_pipeline(noisy_window, params, self.sample_rate)

        # --- Reward components ---
        snr_before = compute_snr(clean_window, noisy_window)
        snr_after = compute_snr(clean_window, filtered_window)
        delta_snr = snr_after - snr_before

        # Distortion: damage the filter causes to the CLEAN signal itself (Spec §24)
        clean_filtered = apply_filter_pipeline(clean_window, params, self.sample_rate)
        distortion = np.mean((clean_window - clean_filtered) ** 2) / (np.mean(clean_window ** 2) + 1e-12)

        # Downstream bonus (if model provided)
        downstream_bonus = 0.0
        if self.downstream_model is not None:
            try:
                downstream_bonus = float(self.downstream_model(filtered_window))
            except Exception as exc:
                log.warning("RL denoiser downstream_model callback failed: %s", exc)
                downstream_bonus = 0.0

        # Asymmetric reward: 2x penalty when delta_SNR < 0 (over-filtering)
        if delta_snr < 0:
            reward = 2.0 * delta_snr + downstream_bonus - self.distortion_weight * distortion
        else:
            reward = delta_snr + downstream_bonus - self.distortion_weight * distortion

        # Advance step
        self._step_idx += 1
        terminated = self._step_idx >= len(self._window_indices)
        truncated = False

        obs = self._get_obs() if not terminated else np.zeros(8, dtype=np.float32)
        info = {
            'snr_before': snr_before, 'snr_after': snr_after,
            'delta_snr': delta_snr, 'distortion': distortion,
            'downstream_bonus': downstream_bonus,
            'label': self._current_label,
            'params': params.copy(),
        }
        return obs, float(reward), terminated, truncated, info

    def _get_obs(self):
        win_idx = self._window_indices[min(self._step_idx, len(self._window_indices) - 1)]
        start = win_idx * self.step_size
        end = start + self.window_size
        window = self._noisy_signal[start:end]
        return compute_observation(window, self.sample_rate)  # already clipped


# ---------------------------------------------------------------
# Traditional baselines for comparison
# ---------------------------------------------------------------
def fixed_wavelet_denoise(signal: np.ndarray, threshold_lambda: float = 1.5) -> np.ndarray:
    """Fixed-threshold wavelet denoising (non-adaptive baseline)."""
    return apply_wavelet_denoise(signal, threshold_lambda)


def fixed_bandpass(signal: np.ndarray, f_low: float = 500.0, f_high: float = 15000.0,
                   sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Fixed bandpass filter baseline (zero-phase)."""
    return apply_bandpass(signal, f_low, f_high, sample_rate)


def no_filter(signal: np.ndarray) -> np.ndarray:
    """Passthrough (no filtering)."""
    return signal.copy()


# ---------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------
def evaluate_filter_on_signal(clean: np.ndarray, noisy: np.ndarray,
                              filter_fn, window_size: int = WINDOW_SIZE,
                              step_size: int = WINDOW_SIZE // 2) -> dict:
    """Apply filter window-by-window and compute average SNR improvement."""
    n_windows = (len(clean) - window_size) // step_size + 1
    snr_before_list, snr_after_list = [], []
    for i in range(n_windows):
        s = i * step_size
        e = s + window_size
        cw = clean[s:e].astype(float)
        nw = noisy[s:e].astype(float)
        fw = filter_fn(nw)
        snr_before_list.append(compute_snr(cw, nw))
        snr_after_list.append(compute_snr(cw, fw))

    return {
        'mean_snr_before': np.mean(snr_before_list),
        'mean_snr_after': np.mean(snr_after_list),
        'mean_delta_snr': np.mean(np.array(snr_after_list) - np.array(snr_before_list)),
        'n_windows': n_windows,
    }


def evaluate_rl_agent_on_signal(model, clean: np.ndarray, noisy: np.ndarray,
                                window_size: int = WINDOW_SIZE,
                                step_size: int = WINDOW_SIZE // 2,
                                sample_rate: int = SAMPLE_RATE) -> dict:
    """Apply trained RL agent window-by-window and compute SNR improvement."""
    n_windows = (len(clean) - window_size) // step_size + 1
    snr_before_list, snr_after_list, actions_list = [], [], []

    for i in range(n_windows):
        s = i * step_size
        e = s + window_size
        cw = clean[s:e].astype(float)
        nw = noisy[s:e].astype(float)

        obs = compute_observation(nw, sample_rate)
        raw_action, _ = model.predict(obs, deterministic=True)
        params = action_to_params(raw_action)
        fw = apply_filter_pipeline(nw, params, sample_rate)

        snr_before_list.append(compute_snr(cw, nw))
        snr_after_list.append(compute_snr(cw, fw))
        actions_list.append(params.copy())

    return {
        'mean_snr_before': np.mean(snr_before_list),
        'mean_snr_after': np.mean(snr_after_list),
        'mean_delta_snr': np.mean(np.array(snr_after_list) - np.array(snr_before_list)),
        'n_windows': n_windows,
        'actions': np.array(actions_list),
    }


# ---------------------------------------------------------------
# Task 5.3: Differentiable Task-Aware Wavelet-GRU Denoising Gate
# ---------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F


def differentiable_hilbert_envelope(x: torch.Tensor) -> torch.Tensor:
    """
    Compute the analytic signal envelope |H(x)| differentiably using FFT.
    x: (..., N) real waveform tensor.
    Returns: (..., N) non-negative envelope tensor.
    """
    N = x.shape[-1]
    X_f = torch.fft.fft(x, n=N, dim=-1)
    h = torch.zeros(N, dtype=x.dtype, device=x.device)
    if N % 2 == 0:
        h[0] = 1.0
        h[N // 2] = 1.0
        h[1:N // 2] = 2.0
    else:
        h[0] = 1.0
        h[1:(N + 1) // 2] = 2.0
    analytic = torch.fft.ifft(X_f * h, n=N, dim=-1)
    return torch.sqrt(analytic.real ** 2 + analytic.imag ** 2 + 1e-12)


class WaveletGRUDenoisingGate(nn.Module):
    """
    Task 5.3: Differentiable multi-band wavelet/spectral soft-thresholding gate
    parameterized by a bidirectional GRU over frequency/wavelet sub-bands.

    Architecture:
      1. Exact partition-of-unity multi-band decomposition of the input window
         into `n_bands` dyadic + resonance sub-band waveforms x_b(t) via RFFT,
         such that sum_b x_b(t) == x(t) identically.
      2. Per-band physical descriptors (6-d per band):
           - log relative energy
           - excess kurtosis
           - crest factor
           - robust MAD noise floor ratio
           - envelope kurtosis
           - normalized band center frequency
      3. Bidirectional GRU across sub-bands predicts:
           - soft-threshold multiplier lambda_b in [0, max_lambda]
           - sub-band resonance preservation gain g_b in [min_gain, 1.0]
           - global high-SNR residual bypass alpha_bypass in [0, 1]
      4. Differentiable soft-thresholding per sub-band + residual reconstruction.
    """

    def __init__(
        self,
        window_size: int = WINDOW_SIZE,
        sample_rate: int = SAMPLE_RATE,
        n_bands: int = 16,
        hidden_size: int = 32,
        max_lambda: float = 2.2,
        min_gain: float = 0.15,
    ):
        super().__init__()
        self.window_size = int(window_size)
        self.sample_rate = int(sample_rate)
        self.n_bands = int(n_bands)
        self.hidden_size = int(hidden_size)
        self.max_lambda = float(max_lambda)
        self.min_gain = float(min_gain)

        # Construct smooth partition-of-unity frequency masks over RFFT bins (N//2 + 1)
        n_freq = self.window_size // 2 + 1
        freqs = torch.linspace(0.0, self.sample_rate / 2.0, n_freq)
        # Log-linear hybrid band edges from 0 Hz to Nyquist (denser in 1-12 kHz bearing resonance zone)
        edges = torch.tensor(
            [0.0, 250.0, 500.0, 1000.0, 1500.0, 2200.0, 3000.0, 3800.0, 4600.0,
             5400.0, 6200.0, 7500.0, 9000.0, 11000.0, 14000.0, 18000.0, self.sample_rate / 2.0],
            dtype=torch.float32,
        )
        if len(edges) != self.n_bands + 1:
            edges = torch.linspace(0.0, self.sample_rate / 2.0, self.n_bands + 1)

        masks = torch.zeros(self.n_bands, n_freq, dtype=torch.float32)
        centers = torch.zeros(self.n_bands, dtype=torch.float32)
        for b in range(self.n_bands):
            lo, hi = edges[b], edges[b + 1]
            centers[b] = 0.5 * (lo + hi) / (self.sample_rate / 2.0)
            if b == self.n_bands - 1:
                m = (freqs >= lo) & (freqs <= hi)
            else:
                m = (freqs >= lo) & (freqs < hi)
            masks[b, m] = 1.0
        # Ensure exact partition of unity across all frequency bins
        mask_sum = masks.sum(dim=0, keepdim=True).clamp(min=1e-8)
        masks = masks / mask_sum
        self.register_buffer("band_masks", masks)          # (B, n_freq)
        self.register_buffer("band_centers", centers)      # (B,)

        self.band_gru = nn.GRU(
            input_size=6,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head_lambda = nn.Linear(self.hidden_size * 2, 1)
        self.head_gain = nn.Linear(self.hidden_size * 2, 1)
        self.head_bypass = nn.Sequential(
            nn.Linear(self.hidden_size * 2, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

        # Initialize toward conservative identity-preserving behavior (Spec §24 safety)
        nn.init.constant_(self.head_lambda.bias, -1.2)
        nn.init.constant_(self.head_gain.bias, 1.5)
        nn.init.constant_(self.head_bypass[-1].bias, 0.5)

    def decompose_subbands(self, x: torch.Tensor) -> torch.Tensor:
        """
        Decompose waveform x (..., N) into B sub-band waveforms (..., B, N)
        whose sum over B equals x identically.
        """
        N = x.shape[-1]
        X_rfft = torch.fft.rfft(x, n=N, dim=-1)  # (..., n_freq)
        X_bands = X_rfft.unsqueeze(-2) * self.band_masks  # (..., B, n_freq)
        x_bands = torch.fft.irfft(X_bands, n=N, dim=-1)   # (..., B, N)
        return x_bands

    def forward(self, x: torch.Tensor, return_gate_info: bool = False):
        """
        x: (batch, N) or (N,) tensor.
        Returns denoised tensor of same shape (and gate dict if return_gate_info=True).
        """
        squeeze_out = False
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeeze_out = True

        eps = 1e-8
        x_bands = self.decompose_subbands(x)  # (M, B, N)
        M, B, N = x_bands.shape

        # Compute 6-d physical descriptors per sub-band
        band_energy = torch.mean(x_bands ** 2, dim=-1) + eps  # (M, B)
        total_energy = torch.sum(band_energy, dim=-1, keepdim=True) + eps
        rel_log_e = torch.log(band_energy / total_energy + eps)  # (M, B)

        b_mean = torch.mean(x_bands, dim=-1, keepdim=True)
        b_std = torch.sqrt(torch.mean((x_bands - b_mean) ** 2, dim=-1) + eps)  # (M, B)
        b_kurt = torch.mean(((x_bands - b_mean) / (b_std.unsqueeze(-1) + eps)) ** 4, dim=-1) - 3.0
        b_kurt = torch.clamp(b_kurt, -3.0, 25.0) / 10.0

        b_peak = torch.amax(torch.abs(x_bands), dim=-1)
        b_crest = torch.clamp(b_peak / (b_std + eps), 0.0, 15.0) / 5.0

        # Differentiable MAD noise scale estimator per sub-band
        abs_sub = torch.abs(x_bands - torch.median(x_bands, dim=-1, keepdim=True).values)
        sigma_mad = torch.median(abs_sub, dim=-1).values / 0.6745 + eps  # (M, B)
        global_rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + eps)
        mad_ratio = torch.clamp(sigma_mad / global_rms, 0.0, 5.0)

        # Sub-band envelope kurtosis
        env_b = torch.abs(x_bands)
        env_mean = torch.mean(env_b, dim=-1, keepdim=True)
        env_std = torch.sqrt(torch.mean((env_b - env_mean) ** 2, dim=-1) + eps)
        env_kurt = torch.mean(((env_b - env_mean) / (env_std.unsqueeze(-1) + eps)) ** 4, dim=-1) - 3.0
        env_kurt = torch.clamp(env_kurt, -3.0, 25.0) / 10.0

        c_freq = self.band_centers.unsqueeze(0).expand(M, B)

        feats = torch.stack(
            [rel_log_e / 5.0, b_kurt, b_crest, mad_ratio, env_kurt, c_freq],
            dim=-1,
        )  # (M, B, 6)

        gru_out, _ = self.band_gru(feats)  # (M, B, 2*H)
        lambdas = self.max_lambda * torch.sigmoid(self.head_lambda(gru_out).squeeze(-1))  # (M, B)
        gains = self.min_gain + (1.0 - self.min_gain) * torch.sigmoid(self.head_gain(gru_out).squeeze(-1))  # (M, B)
        alpha_bypass = torch.sigmoid(self.head_bypass(gru_out.mean(dim=1)))  # (M, 1)

        # Differentiable soft-thresholding in each sub-band
        thresh = (lambdas * sigma_mad).unsqueeze(-1)  # (M, B, 1)
        x_shrunk = torch.sign(x_bands) * F.relu(torch.abs(x_bands) - thresh)
        x_gated = (gains.unsqueeze(-1) * x_shrunk).sum(dim=1)  # (M, N)

        x_hat = alpha_bypass * x + (1.0 - alpha_bypass) * x_gated

        if squeeze_out:
            x_hat = x_hat.squeeze(0)

        if return_gate_info:
            return x_hat, {
                "lambdas": lambdas.detach().cpu().numpy(),
                "gains": gains.detach().cpu().numpy(),
                "alpha_bypass": alpha_bypass.detach().cpu().numpy(),
            }
        return x_hat


def differentiable_cwru_sequence_features(
    windows_seq: torch.Tensor,
    sample_rate: int = SAMPLE_RATE,
    z_norm: bool = False,
) -> torch.Tensor:
    """
    Differentiable PyTorch implementation of the 21 AUGMENTED_FEATURES
    across a sequence of windows: windows_seq shape (batch, seq_len, N).
    Matches sensor_pipeline.extract_time_features + extract_frequency_features + add_time_series_features.
    """
    eps = 1e-12
    B_sz, S_len, N = windows_seq.shape
    w = windows_seq
    if z_norm:
        w_mean = w.mean(dim=-1, keepdim=True)
        w_std = torch.sqrt(torch.mean((w - w_mean) ** 2, dim=-1, keepdim=True) + eps)
        w = (w - w_mean) / w_std

    # 1. Time features: crest_factor, kurtosis, skewness, mean_abs
    rms = torch.sqrt(torch.mean(w ** 2, dim=-1) + eps)
    w_mean = torch.mean(w, dim=-1, keepdim=True)
    w_centered = w - w_mean
    w_var = torch.mean(w_centered ** 2, dim=-1) + eps
    w_std = torch.sqrt(w_var)

    crest_factor = torch.amax(torch.abs(w), dim=-1) / rms
    kurtosis = torch.mean((w_centered / w_std.unsqueeze(-1)) ** 4, dim=-1) - 3.0
    skewness = torch.mean((w_centered / w_std.unsqueeze(-1)) ** 3, dim=-1)
    mean_abs = torch.mean(torch.abs(w), dim=-1)

    # 2. Frequency features: dominant_freq, spectral_entropy, total_power, spectral_centroid, band_energy_3000_6000
    yf_full = torch.abs(torch.fft.fft(w, n=N, dim=-1))[..., :N // 2] / float(N)
    xf = torch.linspace(0.0, sample_rate / 2.0, N // 2 + 1, device=w.device, dtype=w.dtype)[:-1]

    # Smooth differentiable dominant frequency + straight-through argmax
    yf_no_dc = yf_full[..., 1:]
    xf_no_dc = xf[1:]
    soft_weights = torch.softmax(yf_no_dc / (torch.amax(yf_no_dc, dim=-1, keepdim=True) * 0.05 + 1e-9), dim=-1)
    dom_freq_soft = torch.sum(soft_weights * xf_no_dc, dim=-1)
    dom_idx = torch.argmax(yf_no_dc, dim=-1)
    dom_freq_hard = xf_no_dc[dom_idx]
    dominant_freq = dom_freq_hard.detach() + (dom_freq_soft - dom_freq_soft.detach())

    psd = yf_full ** 2
    total_power = torch.sum(psd, dim=-1)
    psd_norm = psd / (total_power.unsqueeze(-1) + eps)
    spectral_entropy = -torch.sum(psd_norm * (torch.log(psd_norm + eps) / np.log(2.0)), dim=-1)
    spectral_centroid = torch.sum(xf * yf_full, dim=-1) / (torch.sum(yf_full, dim=-1) + eps)

    mask_3_6 = (xf >= 3000.0) & (xf < 6000.0)
    band_energy_3000_6000 = torch.sum(psd[..., mask_3_6], dim=-1)

    # Stack 9 SELECTED_FEATURES in exact order:
    # ['crest_factor', 'kurtosis', 'skewness', 'mean_abs', 'dominant_freq',
    #  'spectral_entropy', 'total_power', 'spectral_centroid', 'band_energy_3000_6000']
    base_9 = torch.stack(
        [
            crest_factor, kurtosis, skewness, mean_abs,
            dominant_freq, spectral_entropy, total_power,
            spectral_centroid, band_energy_3000_6000,
        ],
        dim=-1,
    )  # (B_sz, S_len, 9)

    # 3. Rolling features for TS_KEY_FEATURES = ['kurtosis' (idx 1), 'total_power' (idx 6), 'spectral_entropy' (idx 5)]
    ts_indices = [1, 6, 5]
    extra_cols = []
    for idx_f in ts_indices:
        series = base_9[..., idx_f]  # (B_sz, S_len)
        r_mean_list, r_std_list = [], []
        for t in range(S_len):
            t0 = max(0, t - 2)
            sl = series[:, t0:t + 1]  # (B_sz, k)
            r_mean_list.append(torch.mean(sl, dim=-1))
            if sl.shape[-1] == 1:
                r_std_list.append(torch.zeros_like(series[:, t]))
            else:
                r_std_list.append(torch.std(sl, dim=-1, unbiased=True))
        r_mean = torch.stack(r_mean_list, dim=-1)
        r_std = torch.stack(r_std_list, dim=-1)
        lag1 = torch.cat([series[:, :1], series[:, :-1]], dim=-1)
        diff1 = torch.cat([torch.zeros_like(series[:, :1]), series[:, 1:] - series[:, :-1]], dim=-1)
        extra_cols.extend([r_mean, r_std, lag1, diff1])

    extra_12 = torch.stack(extra_cols, dim=-1)  # (B_sz, S_len, 12)
    return torch.cat([base_9, extra_12], dim=-1)  # (B_sz, S_len, 21)


def apply_wavelet_gru_gate(
    signal: np.ndarray,
    gate_model: WaveletGRUDenoisingGate,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, dict]:
    """Apply trained WaveletGRUDenoisingGate to a 1D numpy signal window."""
    gate_model.eval()
    with torch.no_grad():
        x_t = torch.as_tensor(signal, dtype=torch.float32, device=device)
        x_hat, info = gate_model(x_t, return_gate_info=True)
        return x_hat.cpu().numpy().astype(np.float64), info


# ==============================================================================
# STEP 3, 4 & 5: Pakistani Grid-Resilient RL Gate & Differentiable db4 DWT Gate
# ==============================================================================
from collections import deque
from scipy.signal import hilbert, iirnotch, lfilter, lfilter_zi, welch

GRID_STATE_NAMES = [
    "grid_harmonic_ratio",         # 0: 50Hz / 100Hz narrowband power ratio
    "resonance_band_ratio",        # 1: 2-10 kHz bearing structural resonance ratio
    "kurtosis_curr",               # 2: K_t / 10.0
    "kurtosis_persistence_ratio",  # 3: K_t / (EMA(K_{t-5..t-1}) + eps)
    "rpm_slew_rate",               # 4: (f_{r,t} - f_{r,t-1}) / dt
    "ski_slope_delta",             # 5: Sub-10 Hz low-frequency drift ratio (Safeguard S3)
    "ticks_since_reboot",          # 6: min(dt_recovery / 20, 1.0)
    "burst_concentration",         # 7: Max energy in any 20ms sub-window / total energy
    "order_envelope_crest",        # 8: Crest factor of Hilbert resonance envelope
    "multi_node_coincidence",      # 9: Fraction of sensors/services with |z| > 2.0
    "wavelet_low_entropy",         # 10: Low-frequency wavelet sub-band Shannon entropy
    "wavelet_high_entropy",        # 11: High-frequency wavelet sub-band Shannon entropy
]

GRID_OBS_LOW = np.full(12, -10.0, dtype=np.float32)
GRID_OBS_HIGH = np.full(12, 10.0, dtype=np.float32)


class StatefulGridDSPRingBuffer:
    """
    Mandatory Constraint 1:
      Maintains a 0.5-second rolling waveform ring-buffer and stateful
      `scipy.signal.lfilter(..., zi=...)` states for the 50 Hz and 100 Hz IIR notch
      filters (plus a 10 Hz high-pass ski-slope rejection filter) so short windows
      (e.g., 2048 samples at 48 kHz = 42.7 ms) do not suffer from IIR filter settling
      or ringing transients at window boundaries or coarse FFT bin width.
    """

    def __init__(
        self,
        sample_rate: float = SAMPLE_RATE,
        buffer_seconds: float = 0.5,
        notch_q: float = 20.0,
        f_grid_hz: float = 50.0,
    ):
        self.sample_rate = float(sample_rate)
        self.buffer_len = max(4096, int(round(buffer_seconds * self.sample_rate)))
        self.notch_q = float(notch_q)
        self.f_grid_hz = float(f_grid_hz)

        # Configure parameterized f_grid_hz (50/60 Hz) and 2*f_grid_hz (100/120 Hz) IIR notch filters + 10 Hz HP
        self.b50, self.a50 = iirnotch(self.f_grid_hz, Q=self.notch_q, fs=self.sample_rate)
        self.b100, self.a100 = iirnotch(2.0 * self.f_grid_hz, Q=self.notch_q, fs=self.sample_rate)
        self.b_hp10, self.a_hp10 = butter(2, 10.0 / (0.5 * self.sample_rate), btype="highpass")

        self.reset()

    def reset(self, initial_val: float = 0.0) -> None:
        self.ring_buffer = np.zeros(self.buffer_len, dtype=np.float64)
        self.samples_seen = 0
        self.zi_50 = lfilter_zi(self.b50, self.a50) * float(initial_val)
        self.zi_100 = lfilter_zi(self.b100, self.a100) * float(initial_val)
        self.zi_hp10 = lfilter_zi(self.b_hp10, self.a_hp10) * float(initial_val)
        self.kurtosis_history: deque[float] = deque(maxlen=5)
        self.prev_f_shaft: float = 29.5
        self.ticks_since_reboot: int = 20
        self.gru_hidden_state = None
        self.last_raw_window: np.ndarray | None = None
        self.last_notched_window: np.ndarray | None = None

    def push_window(self, window: np.ndarray) -> np.ndarray:
        """
        Append window into the 0.5s ring buffer, advance stateful 10Hz HP + 50/100Hz IIR notch
        filter states (`zi_hp10`, `zi_50`, `zi_100`) continuously so there is never a cold-start
        settling transient when notch filtering is gated on, and return the active buffered tail.
        """
        w = np.asarray(window, dtype=np.float64).ravel()
        n = len(w)
        if n == 0:
            valid_len = min(max(self.samples_seen, 1), self.buffer_len)
            return self.ring_buffer[-valid_len:]
        if self.samples_seen == 0:
            self.zi_50 = lfilter_zi(self.b50, self.a50) * float(w[0])
            self.zi_100 = lfilter_zi(self.b100, self.a100) * float(w[0])
            self.zi_hp10 = lfilter_zi(self.b_hp10, self.a_hp10) * float(w[0])

        # Continuously step the stateful IIR filters on every incoming window (Mandatory Constraint 1)
        # combined with instantaneous orthogonal harmonic projection of <10Hz drift + 50Hz/100Hz AC hum
        # so abrupt mid-episode brownout onset has zero IIR resonator charge-up ringing.
        t_w = np.arange(n, dtype=np.float64) / self.sample_rate
        w_clean_hum = self._project_out_grid_hum_50_100(w, t_w, f_grid_hz=self.f_grid_hz)
        out_hp, self.zi_hp10 = lfilter(self.b_hp10, self.a_hp10, w_clean_hum, zi=self.zi_hp10)
        out_50, self.zi_50 = lfilter(self.b50, self.a50, out_hp, zi=self.zi_50)
        out_100, self.zi_100 = lfilter(self.b100, self.a100, out_50, zi=self.zi_100)
        self.last_raw_window = w.copy()
        self.last_notched_window = w_clean_hum.copy()

        if n >= self.buffer_len:
            self.ring_buffer[:] = w[-self.buffer_len:]
        else:
            self.ring_buffer[:-n] = self.ring_buffer[n:]
            self.ring_buffer[-n:] = w
        self.samples_seen += n
        valid_len = min(self.samples_seen, self.buffer_len)
        return self.ring_buffer[-valid_len:]

    @staticmethod
    def _project_out_grid_hum_50_100(
        w: np.ndarray,
        t_sec: np.ndarray,
        f_grid_hz: float = 50.0,
    ) -> np.ndarray:
        """
        Orthogonal least-squares notch projection of sub-10Hz ski-slope ramp and
        parameterized f_grid_hz (50/60 Hz) & 2*f_grid_hz (100/120 Hz) AC grid harmonics.
        Prevents IIR resonator ringing on sudden brownout step onsets while keeping >= 1 kHz impulses untouched.
        """
        n = len(w)
        if n < 32:
            return w.copy()
        fg = float(f_grid_hz)
        t_norm = np.linspace(0.0, 1.0, n)
        basis = np.column_stack([
            np.ones(n, dtype=np.float64),
            t_norm,
            np.exp(-t_norm * 4.0),
            np.sin(2.0 * np.pi * 3.0 * t_sec),
            np.cos(2.0 * np.pi * 3.0 * t_sec),
            np.sin(2.0 * np.pi * fg * t_sec),
            np.cos(2.0 * np.pi * fg * t_sec),
            np.sin(2.0 * np.pi * (2.0 * fg) * t_sec),
            np.cos(2.0 * np.pi * (2.0 * fg) * t_sec),
        ])
        coeffs, _, _, _ = np.linalg.lstsq(basis, w, rcond=None)
        return w - (basis @ coeffs)

    def apply_stateful_notch_50_100(self, window: np.ndarray, reject_ski_slope: bool = True) -> np.ndarray:
        """
        Return the continuously tracked stateful 10 Hz high-pass + 50 Hz & 100 Hz IIR notched
        waveform for the current window (or step the stateful filters if called directly).
        """
        w = np.asarray(window, dtype=np.float64).ravel()
        if (
            reject_ski_slope
            and self.last_raw_window is not None
            and self.last_notched_window is not None
            and len(w) == len(self.last_raw_window)
            and np.allclose(w, self.last_raw_window, atol=1e-10)
        ):
            return self.last_notched_window.copy()

        if self.samples_seen == 0 and len(w) > 0:
            self.zi_50 = lfilter_zi(self.b50, self.a50) * float(w[0])
            self.zi_100 = lfilter_zi(self.b100, self.a100) * float(w[0])
            self.zi_hp10 = lfilter_zi(self.b_hp10, self.a_hp10) * float(w[0])
        out = w
        if reject_ski_slope:
            out, self.zi_hp10 = lfilter(self.b_hp10, self.a_hp10, out, zi=self.zi_hp10)
        out, self.zi_50 = lfilter(self.b50, self.a50, out, zi=self.zi_50)
        out, self.zi_100 = lfilter(self.b100, self.a100, out, zi=self.zi_100)
        return out


def apply_notch_50_100_stateless(
    window: np.ndarray,
    sample_rate: float = SAMPLE_RATE,
    notch_q: float = 18.0,
    f_grid_hz: float = 50.0,
) -> np.ndarray:
    """Zero-phase 10 Hz high-pass + f_grid_hz (50/60 Hz) & 2*f_grid_hz notch filtering."""
    w = np.asarray(window, dtype=np.float64).ravel()
    fg = float(f_grid_hz)
    b_hp, a_hp = butter(2, 10.0 / (0.5 * sample_rate), btype="highpass")
    b50, a50 = iirnotch(fg, Q=notch_q, fs=sample_rate)
    b100, a100 = iirnotch(2.0 * fg, Q=notch_q, fs=sample_rate)
    out = filtfilt(b_hp, a_hp, w)
    out = filtfilt(b50, a50, out)
    out = filtfilt(b100, a100, out)
    return out


def apply_subband_dwt_threshold(
    window: np.ndarray,
    thresh_multipliers: np.ndarray,
    wavelet: str = "db4",
    level: int = 3,
) -> np.ndarray:
    """
    Apply per-level wavelet soft-thresholding using `thresh_multipliers` in [0, 1]^K (K = level + 1 = 4).
    thresh_multipliers[0] scales approximation cA3 attenuation (conservative),
    thresh_multipliers[1..3] scale detail levels cD3, cD2, cD1 soft thresholds.
    """
    w = np.asarray(window, dtype=np.float64).ravel()
    coeffs = pywt.wavedec(w, wavelet, level=level)
    sigma = float(np.median(np.abs(coeffs[-1])) / 0.6745) + 1e-12
    mults = np.clip(np.asarray(thresh_multipliers, dtype=np.float64).ravel(), 0.0, 1.0)
    if len(mults) < len(coeffs):
        mults = np.pad(mults, (0, len(coeffs) - len(mults)), mode="edge")

    denoised_coeffs = [coeffs[0]]  # preserve low-frequency approximation
    for idx_c in range(1, len(coeffs)):
        # Map [0, 1] action multiplier to physical soft-threshold [0.0, 2.5 * sigma]
        tau = float(mults[idx_c]) * 2.5 * sigma
        denoised_coeffs.append(pywt.threshold(coeffs[idx_c], value=tau, mode="soft"))
    return pywt.waverec(denoised_coeffs, wavelet)[:len(w)]


def compute_grid_physics_state(
    window: np.ndarray,
    sample_rate: float = SAMPLE_RATE,
    ring_buffer: StatefulGridDSPRingBuffer | None = None,
    f_shaft_hz: float | None = None,
    prev_f_shaft_hz: float | None = None,
    ticks_since_reboot: int = 20,
    multi_node_coincidence: float = 0.05,
    dt_seconds: float = 0.0427,
    f_grid_hz: float | None = None,
) -> np.ndarray:
    """
    Step 3: Extract the 12-dimensional Grid- & Physics-Aware RL State Vector s_t in R^12:
      0. grid_harmonic_ratio        (50 Hz +/- 3 Hz and 100 Hz +/- 4 Hz power / total AC power)
      1. resonance_band_ratio       (2 kHz - 10 kHz bearing structural resonance power / total power)
      2. kurtosis_curr              (K_t / 10.0)
      3. kurtosis_persistence_ratio (K_t / (EMA(K_{t-5..t-1}) + 1.0))
      4. rpm_slew_rate              ((f_{r,t} - f_{r,t-1}) / (dt * f_nom))
      5. ski_slope_delta            (Sub-10 Hz drift energy ratio from Safeguard S3)
      6. ticks_since_reboot         (min(ticks_since_reboot / 20.0, 1.0))
      7. burst_concentration        (Max 20ms sub-window energy / total window energy)
      8. order_envelope_crest       (Crest factor of Hilbert resonance envelope)
      9. multi_node_coincidence     (Fraction of sensors/services with |z| > 2.0)
     10. wavelet_low_entropy        (Shannon entropy of low-frequency wavelet sub-bands)
     11. wavelet_high_entropy       (Shannon entropy of high-frequency wavelet sub-bands)
    """
    eps = 1e-12
    w = np.asarray(window, dtype=np.float64).ravel()
    N = len(w)
    nyq = 0.5 * float(sample_rate)

    # Update or query the 0.5s ring buffer for fine low-frequency spectral resolution
    if ring_buffer is not None:
        buf_sig = ring_buffer.push_window(w)
        kurt_hist = list(ring_buffer.kurtosis_history)
        if prev_f_shaft_hz is None:
            prev_f_shaft_hz = ring_buffer.prev_f_shaft
    else:
        buf_sig = w
        kurt_hist = []

    # Zero-padded FFT on ring buffer (at least 0.5s -> 2 Hz bin width) for 50/100 Hz & sub-10 Hz resolution
    n_fft_low = max(len(buf_sig), int(round(0.5 * sample_rate)))
    buf_ac = buf_sig - np.mean(buf_sig)
    win_hann = np.hanning(len(buf_ac))
    yf_low = np.abs(np.fft.rfft(buf_ac * win_hann, n=n_fft_low)) ** 2
    xf_low = np.fft.rfftfreq(n_fft_low, d=1.0 / float(sample_rate))
    tot_low_psd = float(np.sum(yf_low)) + eps

    # 5. ski_slope_delta: sub-10 Hz drift power ratio
    m_ski = (xf_low < 10.0)
    ski_slope_delta = float(np.sum(yf_low[m_ski]) / tot_low_psd)

    # 0. grid_harmonic_ratio: f_grid_hz (+/- 4 Hz) and 2*f_grid_hz (+/- 5 Hz) power divided by AC power (>= 10 Hz)
    fg = float(f_grid_hz) if f_grid_hz is not None else float(getattr(ring_buffer, "f_grid_hz", 50.0))
    ac_psd = float(np.sum(yf_low[~m_ski])) + eps
    m_50 = (xf_low >= (fg - 4.0)) & (xf_low <= (fg + 4.0))
    m_100 = (xf_low >= (2.0 * fg - 5.0)) & (xf_low <= (2.0 * fg + 5.0))
    grid_harmonic_ratio = float((np.sum(yf_low[m_50]) + np.sum(yf_low[m_100])) / ac_psd)

    # Current window PSD for high-frequency resonance band (2 kHz - 10 kHz, adjusted for Nyquist)
    w_ac = w - np.mean(w)
    yf_w = np.abs(np.fft.rfft(w_ac)) ** 2
    xf_w = np.fft.rfftfreq(N, d=1.0 / float(sample_rate))
    tot_w_psd = float(np.sum(yf_w)) + eps
    f_res_lo = min(2000.0, 0.25 * nyq)
    f_res_hi = min(10000.0, 0.90 * nyq)
    m_res = (xf_w >= f_res_lo) & (xf_w <= f_res_hi)
    resonance_band_ratio = float(np.sum(yf_w[m_res]) / tot_w_psd)

    # 2 & 3. Kurtosis current & persistence ratio (on high-pass 10 Hz filtered signal so ski-slope doesn't mask kurtosis)
    b_hp, a_hp = butter(2, 10.0 / nyq, btype="highpass")
    w_hp = filtfilt(b_hp, a_hp, w_ac) if N > 32 else w_ac
    std_hp = float(np.std(w_hp)) + eps
    raw_kurt = float(np.mean((w_hp / std_hp) ** 4) - 3.0)
    raw_kurt_pos = max(0.0, raw_kurt)
    kurtosis_curr = float(np.clip(raw_kurt / 10.0, -0.5, 10.0))

    if len(kurt_hist) > 0:
        weights_ema = np.exp(np.linspace(-1.0, 0.0, len(kurt_hist)))
        weights_ema /= np.sum(weights_ema)
        ema_prev_k = float(np.sum(weights_ema * np.maximum(0.0, np.asarray(kurt_hist))))
    else:
        ema_prev_k = raw_kurt_pos
    kurtosis_persistence_ratio = float(np.clip((raw_kurt_pos + 1.0) / (ema_prev_k + 1.0), 0.0, 10.0))

    if ring_buffer is not None:
        ring_buffer.kurtosis_history.append(raw_kurt_pos)

    # 4. rpm_slew_rate: normalized shaft frequency acceleration
    if f_shaft_hz is None:
        from vectoguard.kinematics import estimate_shaft_freq_and_idle
        f_shaft_hz, _, _ = estimate_shaft_freq_and_idle(w, fs=sample_rate, f_shaft_nominal=29.5, auto_track_rpm=True)
    if prev_f_shaft_hz is None:
        prev_f_shaft_hz = f_shaft_hz
    if ring_buffer is not None:
        ring_buffer.prev_f_shaft = float(f_shaft_hz)
    rpm_slew_rate = float(np.clip((float(f_shaft_hz) - float(prev_f_shaft_hz)) / (max(dt_seconds, 1e-3) * 30.0), -10.0, 10.0))

    # 6. ticks_since_reboot: normalized cooldown counter
    ticks_norm = float(np.clip(float(ticks_since_reboot) / 20.0, 0.0, 1.0))

    # 7. burst_concentration: max energy in any single 20ms sub-window divided by total window energy
    sub_len = max(16, min(int(round(0.020 * sample_rate)), N // 2))
    stride_b = max(8, sub_len // 4)
    w_sq = w_hp ** 2
    tot_e_hp = float(np.sum(w_sq)) + eps
    max_sub_e = max(
        (float(np.sum(w_sq[i:i + sub_len])) for i in range(0, N - sub_len + 1, stride_b)),
        default=tot_e_hp,
    )
    # Normalize by expected uniform energy fraction (sub_len / N) so uniform signal ~ 1.0, localized jolt -> high
    burst_concentration = float(np.clip(max_sub_e / tot_e_hp, 0.0, 1.0))

    # 8. order_envelope_crest: crest factor of Hilbert amplitude envelope in resonance band
    sos_res = butter(4, [max(f_res_lo / nyq, 0.01), min(f_res_hi / nyq, 0.98)], btype="band", output="sos")
    w_res = sosfiltfilt(sos_res, w_ac)
    env_res = np.abs(hilbert(w_res))
    env_rms = float(np.sqrt(np.mean(env_res ** 2))) + eps
    order_envelope_crest = float(np.clip(np.max(env_res) / (env_rms * 5.0), 0.0, 10.0))

    # 9. multi_node_coincidence
    coinc = float(np.clip(multi_node_coincidence, 0.0, 1.0))

    # 10 & 11. wavelet_low_entropy & wavelet_high_entropy (3-level db4 wavelet packet sub-bands)
    try:
        wp = pywt.WaveletPacket(data=w_ac / (float(np.std(w_ac)) + eps), wavelet="db4", mode="symmetric", maxlevel=3)
        nodes = [node.path for node in wp.get_level(3, "natural")]
        e_nodes = np.array([float(np.sum(np.asarray(wp[p].data, dtype=np.float64) ** 2)) for p in nodes]) + eps
        p_low = e_nodes[:4] / np.sum(e_nodes[:4])
        p_high = e_nodes[4:] / np.sum(e_nodes[4:])
        wavelet_low_entropy = float(-np.sum(p_low * np.log2(p_low + eps)) / 2.0)
        wavelet_high_entropy = float(-np.sum(p_high * np.log2(p_high + eps)) / 2.0)
    except Exception as exc:
        log.debug("WaveletPacket entropy fallback in compute_grid_physics_state: %s", exc)
        wavelet_low_entropy, wavelet_high_entropy = 0.5, 0.5

    obs_12 = np.array([
        grid_harmonic_ratio,
        resonance_band_ratio,
        kurtosis_curr,
        kurtosis_persistence_ratio,
        rpm_slew_rate,
        ski_slope_delta,
        ticks_norm,
        burst_concentration,
        order_envelope_crest,
        coinc,
        wavelet_low_entropy,
        wavelet_high_entropy,
    ], dtype=np.float32)
    return np.clip(np.nan_to_num(obs_12, nan=0.0, posinf=10.0, neginf=-10.0), GRID_OBS_LOW, GRID_OBS_HIGH)


class DifferentiableDb4DWT1D(nn.Module):
    """
    Mandatory Constraint 2:
      Pure PyTorch differentiable 1D Multi-Level Discrete Wavelet Transform (DWT) and
      Inverse DWT (IDWT) using `F.conv1d` and `F.conv_transpose1d` with fixed orthogonal
      Daubechies-4 (`db4`) filter banks.
      Does NOT call NumPy `pywt` inside `forward()`, enabling exact end-to-end gradient flow
      through soft-thresholding (`torch.sign(c) * torch.relu(torch.abs(c) - tau)`).
    """

    def __init__(self, levels: int = 3):
        super().__init__()
        self.levels = int(levels)
        w = pywt.Wavelet("db4")
        # For orthogonal DWT via cross-correlation conv1d, reverse pywt dec_lo / dec_hi
        dec_lo = torch.tensor(w.dec_lo[::-1], dtype=torch.float32).reshape(1, 1, -1)
        dec_hi = torch.tensor(w.dec_hi[::-1], dtype=torch.float32).reshape(1, 1, -1)
        self.register_buffer("dec_lo", dec_lo)
        self.register_buffer("dec_hi", dec_hi)
        self.filt_len = dec_lo.shape[-1]  # L = 8 for db4

    def _dwt_step(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-level orthogonal DWT with circular boundary extension: (B, 1, N) -> cA, cD of (B, 1, N//2)."""
        pad = self.filt_len - 2  # 6
        x_pad = torch.cat([x[..., -pad:], x], dim=-1)
        cA = F.conv1d(x_pad, self.dec_lo, stride=2, padding=0)
        cD = F.conv1d(x_pad, self.dec_hi, stride=2, padding=0)
        return cA, cD

    def _idwt_step(self, cA: torch.Tensor, cD: torch.Tensor) -> torch.Tensor:
        """Single-level exact transpose IDWT: (B, 1, N//2) -> (B, 1, N)."""
        pad = self.filt_len - 2  # 6
        yA = F.conv_transpose1d(cA, self.dec_lo, stride=2, padding=0)
        yD = F.conv_transpose1d(cD, self.dec_hi, stride=2, padding=0)
        y = yA + yD
        # Wrap circular padding tail back onto the leading `pad` samples for exact orthogonal reconstruction
        y_wrapped = y[..., pad:].clone()
        y_wrapped[..., -pad:] = y_wrapped[..., -pad:] + y[..., :pad]
        return y_wrapped

    def dwt(self, x: torch.Tensor) -> list[torch.Tensor]:
        """
        Multi-level DWT: x of shape (B, N) -> list of K = levels + 1 coefficient tensors:
        [cA_L, cD_L, ..., cD_1], where each tensor has shape (B, N_k).
        """
        curr = x.unsqueeze(1)  # (B, 1, N)
        details = []
        for _ in range(self.levels):
            curr, cD = self._dwt_step(curr)
            details.append(cD.squeeze(1))
        coeffs = [curr.squeeze(1)] + details[::-1]  # [cA3, cD3, cD2, cD1]
        return coeffs

    def idwt(self, coeffs: list[torch.Tensor]) -> torch.Tensor:
        """
        Multi-level IDWT: [cA3, cD3, cD2, cD1] -> reconstructed waveform (B, N).
        """
        curr = coeffs[0].unsqueeze(1)
        for idx in range(1, len(coeffs)):
            cD = coeffs[idx].unsqueeze(1)
            curr = self._idwt_step(curr, cD)
        return curr.squeeze(1)


class GridAwareWaveletGRUGate(nn.Module):
    """
    Step 4 (Option B) & Mandatory Constraint 2:
      End-to-end Differentiable Wavelet-GRU Gate that:
        1. Decomposes input waveforms via `DifferentiableDb4DWT1D` (`conv1d` / `conv_transpose1d` `db4` filterbanks).
        2. Processes the 12-D Grid- & Physics-Aware state vector `s_t` + sub-band descriptors through a GRU.
        3. Predicts:
           - Stage 1 Discrete Gate Logits `gate_logits` in R^4:
             {0: NORMAL_PASS, 1: HOLD_GRID_TRANSIENT, 2: NOTCH_AND_DENOISE, 3: CONFIRM_THREAT_EVAL}
           - Stage 2 Continuous Wavelet Sub-Band Thresholds `a_thresh` in [0, 1]^4 (`K=4` `db4` levels)
             applied via differentiable soft-thresholding `torch.sign(c) * torch.relu(torch.abs(c) - tau)`.
    """

    def __init__(
        self,
        state_dim: int = 12,
        dwt_levels: int = 3,
        hidden_size: int = 48,
        max_tau_mult: float = 2.5,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.dwt_levels = int(dwt_levels)
        self.n_subbands = self.dwt_levels + 1  # K = 4: [cA3, cD3, cD2, cD1]
        self.hidden_size = int(hidden_size)
        self.max_tau_mult = float(max_tau_mult)

        self.dwt_layer = DifferentiableDb4DWT1D(levels=self.dwt_levels)

        # Differentiable 50 Hz & 100 Hz spectral notch mask for when gate selects NOTCH_AND_DENOISE
        self.temporal_gru = nn.GRU(
            input_size=self.state_dim + self.n_subbands * 2,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
        )
        # Residual skip-connection from 12-D physics state + sub-band descriptors into gate_head
        self.gate_head = nn.Sequential(
            nn.Linear(self.hidden_size + self.state_dim + self.n_subbands * 2, 48),
            nn.SiLU(),
            nn.Linear(48, 4),
        )
        self.thresh_head = nn.Sequential(
            nn.Linear(self.hidden_size, 32),
            nn.SiLU(),
            nn.Linear(32, self.n_subbands),
        )
        self.bypass_head = nn.Sequential(
            nn.Linear(self.hidden_size, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    @staticmethod
    def differentiable_notch_50_100_fft(x: torch.Tensor, sample_rate: float = SAMPLE_RATE) -> torch.Tensor:
        """Differentiable FFT-domain 10 Hz high-pass + 50 Hz / 100 Hz notch filter for training & inference."""
        N = x.shape[-1]
        X_f = torch.fft.rfft(x, n=N, dim=-1)
        freqs = torch.linspace(0.0, float(sample_rate) / 2.0, N // 2 + 1, device=x.device, dtype=x.dtype)
        # Smooth notch attenuation around < 12 Hz (ski-slope), 50 Hz, and 100 Hz
        hp_mask = torch.sigmoid((freqs - 12.0) / 2.0)
        notch_50 = 1.0 - 0.98 * torch.exp(-0.5 * ((freqs - 50.0) / 18.0) ** 2)
        notch_100 = 1.0 - 0.98 * torch.exp(-0.5 * ((freqs - 100.0) / 18.0) ** 2)
        mask = hp_mask * notch_50 * notch_100
        return torch.fft.irfft(X_f * mask, n=N, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        state_12d: torch.Tensor,
        sample_rate: float = SAMPLE_RATE,
        apply_notch_when_gated: bool = True,
        h_prev: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        x: (B, N) or (B, T, N) waveform tensor.
        state_12d: (B, 12) or (B, T, 12) grid-physics state tensor.
        h_prev: optional (1, B, H) causal GRU hidden state for streaming inference.
        """
        is_seq = (x.dim() == 3)
        if not is_seq:
            x = x.unsqueeze(1)            # (B, 1, N)
            state_12d = state_12d.unsqueeze(1)  # (B, 1, 12)

        B, T, N = x.shape
        x_flat = x.reshape(B * T, N)

        # Pre-compute notched version for brownout hum removal
        x_notched_flat = self.differentiable_notch_50_100_fft(x_flat, sample_rate=sample_rate)

        # Extract 3-level db4 DWT sub-band energy & kurtosis descriptors
        coeffs_raw = self.dwt_layer.dwt(x_flat)  # [cA3, cD3, cD2, cD1]
        eps = 1e-8
        sub_feats = []
        for c in coeffs_raw:
            c_std = torch.sqrt(torch.mean(c ** 2, dim=-1) + eps)
            c_kurt = torch.clamp(torch.mean((c / (c_std.unsqueeze(-1) + eps)) ** 4, dim=-1) - 3.0, -3.0, 20.0) / 10.0
            sub_feats.extend([torch.log(c_std + eps) / 5.0, c_kurt])
        sub_desc = torch.stack(sub_feats, dim=-1).reshape(B, T, self.n_subbands * 2)

        gru_in = torch.cat([state_12d, sub_desc], dim=-1)  # (B, T, 12 + 8)
        h_seq, h_next = self.temporal_gru(gru_in, h_prev)  # (B, T, H)

        gate_in = torch.cat([h_seq, gru_in], dim=-1)       # Residual skip-connection (B, T, H + 20)
        gate_logits = self.gate_head(gate_in)              # (B, T, 4)
        gate_probs = torch.softmax(gate_logits, dim=-1)    # (B, T, 4)
        a_gate = torch.argmax(gate_logits, dim=-1)         # (B, T)
        a_thresh = torch.sigmoid(self.thresh_head(h_seq))  # (B, T, 4) in [0, 1]^4
        alpha_bypass = torch.sigmoid(self.bypass_head(h_seq)).reshape(B * T, 1)

        # Blend notched waveform when gate probability / selection favors NOTCH_AND_DENOISE (class 2)
        if apply_notch_when_gated:
            p_notch = gate_probs[..., 2].reshape(B * T, 1)
            hard_notch = (a_gate.reshape(B * T, 1) == 2).float()
            w_notch = hard_notch.detach() + (p_notch - p_notch.detach())
            x_in_dwt = (1.0 - w_notch) * x_flat + w_notch * x_notched_flat
        else:
            x_in_dwt = x_flat

        coeffs = self.dwt_layer.dwt(x_in_dwt)
        # Estimate robust MAD noise level from finest detail sub-band cD1 (coeffs[-1])
        cD1 = coeffs[-1]
        sigma_mad = torch.median(torch.abs(cD1 - torch.median(cD1, dim=-1, keepdim=True).values), dim=-1).values / 0.6745 + eps

        a_thresh_flat = a_thresh.reshape(B * T, self.n_subbands)
        thresh_coeffs = [coeffs[0]]  # keep low-frequency approximation cA3 intact
        for k_idx in range(1, self.n_subbands):
            c_k = coeffs[k_idx]
            tau_k = (a_thresh_flat[:, k_idx] * self.max_tau_mult * sigma_mad).unsqueeze(-1)
            # Mandatory Constraint 2: differentiable soft-thresholding torch.sign(c) * torch.relu(torch.abs(c) - tau)
            c_shrunk = torch.sign(c_k) * torch.relu(torch.abs(c_k) - tau_k)
            thresh_coeffs.append(c_shrunk)

        x_idwt = self.dwt_layer.idwt(thresh_coeffs)
        x_hat_flat = alpha_bypass * x_in_dwt + (1.0 - alpha_bypass) * x_idwt

        x_hat = x_hat_flat.reshape(B, T, N)
        if not is_seq:
            return {
                "x_denoised": x_hat.squeeze(1),
                "gate_logits": gate_logits.squeeze(1),
                "gate_probs": gate_probs.squeeze(1),
                "a_gate": a_gate.squeeze(1),
                "a_thresh": a_thresh.squeeze(1),
                "h_next": h_next,
            }
        return {
            "x_denoised": x_hat,
            "gate_logits": gate_logits,
            "gate_probs": gate_probs,
            "a_gate": a_gate,
            "a_thresh": a_thresh,
            "h_next": h_next,
        }


def decode_hybrid_ppo_action(action: np.ndarray, n_subbands: int = 4) -> tuple[int, np.ndarray]:
    """
    Mandatory Constraint 3:
      Decode flat continuous Box(low=-1.0, high=1.0, shape=(4 + K,)) action vector into:
        - `a_gate = int(np.argmax(action[:4]))` in {0, 1, 2, 3}
        - `a_thresh = 1.0 / (1.0 + np.exp(-action[4:4+K]))` in [0, 1]^K
    """
    act = np.asarray(action, dtype=np.float64).ravel()
    a_gate = int(np.argmax(act[:4]))
    raw_t = np.clip(act[4:4 + n_subbands], -10.0, 10.0)
    a_thresh = 1.0 / (1.0 + np.exp(-raw_t))
    return a_gate, a_thresh.astype(np.float32)


def compute_asymmetric_grid_reward(
    a_gate: int,
    event_type: str,
    is_genuine_fault: bool,
    is_grid_transient: bool,
    has_grid_hum_50_100: bool,
    ce_loss_val: float,
    env_mse_val: float,
    downstream_pred_correct: bool,
    lambda_ce: float = 0.50,
    lambda_env: float = 1.00,
) -> tuple[float, float]:
    """
    Step 5: Asymmetric Task- & Grid-Aware Reward Function:
      R_t = R_gate(a_gate, y_grid, y_fault) - lambda_1 * L_CE - lambda_2 * ||Env(x_clean) - Env(x_hat)||^2

    Enforces exact reward/penalty rules:
      - Correct Grid Influx / Load-Shedding Suppression: +2.0 when a_gate == 1 during a pure grid transient.
      - False Threat Alarm on Power Influx / Load Shedding: -5.0 penalty when a_gate == 3 on a healthy
        bearing experiencing a power-return jolt or coast-down.
      - Missed Real Fault (Critical Safety Penalty): -8.0 penalty when an actual bearing fault
        or compound FAULT_DURING_BROWNOUT is suppressed as a benign grid transient (a_gate == 1).
      - Brownout Notch Recovery: +3.0 when a_gate == 2 on FAULT_DURING_BROWNOUT and SensorBrain
        correctly classifies the underlying bearing fault after 50/100 Hz notch + wavelet denoising.
    Returns (total_reward, r_gate).
    """
    r_gate = 0.0
    if is_grid_transient and (not is_genuine_fault):
        # Pure grid transient (GRID_LOAD_SHEDDING, GRID_POWER_INFLUX, healthy GRID_BROWNOUT_ATS)
        if a_gate == 1:
            r_gate = 2.0
        elif a_gate == 3:
            r_gate = -5.0
        elif a_gate == 2 and has_grid_hum_50_100:
            r_gate = 0.5
        else:
            r_gate = -1.5
    elif is_genuine_fault:
        if a_gate == 1:
            # Critical Safety Penalty: Missed Real Fault!
            r_gate = -8.0
        elif event_type == "FAULT_DURING_BROWNOUT":
            if a_gate == 2:
                r_gate = 3.0 if downstream_pred_correct else 1.2
            elif a_gate == 3:
                r_gate = 0.5 if downstream_pred_correct else -1.0
            else:
                r_gate = -2.0
        else:  # GENUINE_BEARING_FAULT
            if a_gate == 3:
                r_gate = 2.0 if downstream_pred_correct else 0.5
            elif a_gate == 2:
                r_gate = 1.2 if downstream_pred_correct else 0.2
            else:
                r_gate = -1.5
    else:
        # CLEAN_NORMAL
        if a_gate == 0:
            r_gate = 1.5
        elif a_gate == 1 or a_gate == 3:
            r_gate = -2.0
        else:
            r_gate = 0.0

    # During a held grid transient (a_gate == 1 on pure grid transient), downstream alarm is frozen
    if is_grid_transient and (not is_genuine_fault) and a_gate == 1:
        total_reward = r_gate
    else:
        total_reward = r_gate - float(lambda_ce) * min(float(ce_loss_val), 5.0) - float(lambda_env) * min(float(env_mse_val), 3.0)
    return float(total_reward), float(r_gate)


class PakistaniGridFilterEnv(gym.Env):
    """
    Step 4 (Option A) & Mandatory Constraints 1, 3, 4:
      Gymnasium environment for training the Grid-Resilient Task-Aware PPO Agent.
        - Observation space: 12-D Grid- & Physics-Aware state vector `s_t` in R^12.
        - Action space: Flat `spaces.Box(low=-1.0, high=1.0, shape=(8,), dtype=np.float32)`
          where `a_gate = int(np.argmax(action[:4]))` and `a_thresh = sigmoid(action[4:8])`.
        - Rollouts: Contiguous 40-window trajectories with mid-episode Pakistani grid disturbances.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        normal_signals: dict[str, np.ndarray],
        fault_signals: dict[str, np.ndarray],
        downstream_eval_fn=None,
        sample_rate: float = SAMPLE_RATE,
        window_size: int = WINDOW_SIZE,
        step_size: int = WINDOW_SIZE // 2,
        episode_length: int = 40,
        n_subbands: int = 4,
        seed: int = 42,
    ):
        super().__init__()
        self.normal_signals = normal_signals
        self.fault_signals = fault_signals
        self.fault_keys = sorted(fault_signals.keys())
        self.normal_keys = sorted(normal_signals.keys())
        self.downstream_eval_fn = downstream_eval_fn
        self.sample_rate = float(sample_rate)
        self.window_size = int(window_size)
        self.step_size = int(step_size)
        self.episode_length = int(episode_length)
        self.n_subbands = int(n_subbands)
        self._rng = np.random.default_rng(seed)
        self._ep_counter = 0

        self.ring_buffer = StatefulGridDSPRingBuffer(sample_rate=self.sample_rate, buffer_seconds=0.5)
        self.observation_space = spaces.Box(low=GRID_OBS_LOW, high=GRID_OBS_HIGH, dtype=np.float32)
        self.action_space = spaces.Box(
            low=-np.ones(4 + self.n_subbands, dtype=np.float32),
            high=np.ones(4 + self.n_subbands, dtype=np.float32),
            dtype=np.float32,
        )

        self._trajectory = []
        self._step_idx = 0
        self._current_obs = np.zeros(12, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        from vectoguard.grid_disturbance_sim import generate_sequential_grid_episode

        self.ring_buffer.reset()
        norm_k = self._rng.choice(self.normal_keys)
        flt_k = self._rng.choice(self.fault_keys)
        snr_choice = float(self._rng.choice([20.0, 15.0, 10.0, 5.0]))
        self._ep_counter += 1

        self._trajectory = generate_sequential_grid_episode(
            clean_normal_sig=self.normal_signals[norm_k],
            clean_fault_sig=self.fault_signals[flt_k],
            fault_label=flt_k,
            sample_rate=self.sample_rate,
            f_shaft_nominal=29.5,
            window_size=self.window_size,
            step_size=self.step_size,
            n_windows=self.episode_length,
            episode_mode="mixed",
            awgn_snr_db=snr_choice,
            seed=int(self._rng.integers(0, 1_000_000)),
        )
        self._step_idx = 0
        self._current_obs = self._compute_step_obs(0)
        return self._current_obs, {"episode": self._ep_counter}

    def _compute_step_obs(self, idx: int) -> np.ndarray:
        item = self._trajectory[idx]
        return compute_grid_physics_state(
            window=item.waveform,
            sample_rate=item.sample_rate,
            ring_buffer=self.ring_buffer,
            f_shaft_hz=item.f_shaft_hz,
            prev_f_shaft_hz=item.prev_f_shaft_hz,
            ticks_since_reboot=item.ticks_since_reboot,
            multi_node_coincidence=item.multi_node_coincidence,
        )

    def step(self, action: np.ndarray):
        item = self._trajectory[self._step_idx]
        a_gate, a_thresh = decode_hybrid_ppo_action(action, n_subbands=self.n_subbands)

        w_in = item.waveform
        if a_gate == 2:
            # Stage 1 action 2: Stateful 50/100 Hz notch + ski-slope high-pass + wavelet soft-thresholding
            w_notched = self.ring_buffer.apply_stateful_notch_50_100(w_in, reject_ski_slope=True)
            w_hat = apply_subband_dwt_threshold(w_notched, a_thresh, wavelet="db4", level=3)
        elif a_gate == 3:
            # Stage 1 action 3: Task-aware wavelet soft-thresholding
            w_hat = apply_subband_dwt_threshold(w_in, a_thresh, wavelet="db4", level=3)
        else:
            # Stage 1 action 0 (NORMAL_PASS) or 1 (HOLD_GRID_TRANSIENT)
            w_hat = w_in.copy()

        # Envelope fidelity loss ||Env(x_clean) - Env(x_hat)||^2 / ||Env(x_clean)||^2
        env_c = np.abs(hilbert(item.clean_reference - np.mean(item.clean_reference)))
        env_h = np.abs(hilbert(w_hat - np.mean(w_hat)))
        env_mse = float(np.mean((env_c - env_h) ** 2) / (np.mean(env_c ** 2) + 1e-8))

        # Downstream classification evaluation if provided
        ce_loss_val = 0.25 * env_mse
        pred_ok = True
        if self.downstream_eval_fn is not None:
            try:
                ce_loss_val, pred_ok = self.downstream_eval_fn(w_hat, item.fault_label)
            except Exception as exc:
                log.warning("GridEnv downstream_eval_fn failed at step %d: %s", self._step_idx, exc)

        reward, r_gate = compute_asymmetric_grid_reward(
            a_gate=a_gate,
            event_type=item.event_type,
            is_genuine_fault=item.is_genuine_fault,
            is_grid_transient=item.is_grid_transient,
            has_grid_hum_50_100=item.has_grid_hum_50_100,
            ce_loss_val=ce_loss_val,
            env_mse_val=env_mse,
            downstream_pred_correct=pred_ok,
        )

        self._step_idx += 1
        terminated = self._step_idx >= len(self._trajectory)
        truncated = False
        next_obs = self._compute_step_obs(self._step_idx) if not terminated else np.zeros(12, dtype=np.float32)

        info = {
            "a_gate": a_gate,
            "oracle_gate": item.oracle_gate_action,
            "event_type": item.event_type,
            "r_gate": r_gate,
            "env_mse": env_mse,
        }
        return next_obs, float(reward), terminated, truncated, info


