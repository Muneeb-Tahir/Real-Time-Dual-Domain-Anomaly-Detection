"""
Verifies physical 48,000 Hz sampling-rate alignment (BPFO/BPFI peaks and ~10s recording duration)
across raw CWRU `.mat` recordings so 4x sampling-rate corruption (P0-3) can never recur.
"""
import numpy as np
import scipy.io as sio
from scipy.signal import butter, hilbert, sosfiltfilt


def _envelope_peak_in_band(sig: np.ndarray, fs: float, f_lo: float, f_hi: float) -> float:
    w = sig - np.mean(sig)
    sos = butter(4, [2000.0, 12000.0], btype="bandpass", fs=fs, output="sos")
    wf = sosfiltfilt(sos, w)
    env = np.abs(hilbert(wf))
    env = env - np.mean(env)
    freqs = np.fft.rfftfreq(len(env), d=1.0 / fs)
    mag = np.abs(np.fft.rfft(env))
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    return float(freqs[mask][int(np.argmax(mag[mask]))])


def test_cwru_raw_files_are_48khz_duration(project_root):
    raw_dir = project_root / "CWRU_dataset" / "raw"
    mat_files = sorted(raw_dir.glob("*.mat"))
    assert len(mat_files) >= 10
    for mp in mat_files:
        m = sio.loadmat(str(mp))
        de_k = next(k for k in m.keys() if "DE_time" in k)
        n = int(m[de_k].size)
        # All 10 CWRU 48 kHz recordings span ~10.0 - 10.3 seconds (~483k - 492k samples)
        assert 470_000 <= n <= 510_000, f"{mp.name} has unexpected sample count {n}"


def test_cwru_or007_bpfo_aligns_at_48khz(project_root):
    m = sio.loadmat(str(project_root / "CWRU_dataset" / "raw" / "OR007_6_1_136.mat"))
    de_k = next(k for k in m.keys() if "DE_time" in k)
    sig = m[de_k].ravel()[:96000].astype(np.float64)
    # SKF 6205-2RS at ~1772 RPM (29.53 Hz): theoretical BPFO = 3.5848 * 29.53 = 105.9 Hz
    pk_48k = _envelope_peak_in_band(sig, fs=48000.0, f_lo=90.0, f_hi=125.0)
    assert 102.0 <= pk_48k <= 110.0, f"OR007 BPFO at 48kHz = {pk_48k:.2f} Hz (expected ~106 Hz)"


def test_cwru_ir007_bpfi_aligns_at_48khz(project_root):
    m = sio.loadmat(str(project_root / "CWRU_dataset" / "raw" / "IR007_1_110.mat"))
    de_k = next(k for k in m.keys() if "DE_time" in k)
    sig = m[de_k].ravel()[:96000].astype(np.float64)
    # SKF 6205-2RS at ~1772 RPM (29.53 Hz): theoretical BPFI = 5.4152 * 29.53 = 159.9 Hz
    pk_48k = _envelope_peak_in_band(sig, fs=48000.0, f_lo=140.0, f_hi=180.0)
    assert 154.0 <= pk_48k <= 165.0, f"IR007 BPFI at 48kHz = {pk_48k:.2f} Hz (expected ~160 Hz)"
