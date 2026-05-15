import numpy as np
from scipy import fft
from dataclasses import dataclass


@dataclass
class SpectrumResult:
    frequencies: np.ndarray
    power_spectrum: np.ndarray
    peak_frequencies: list[float]
    occupied_bandwidth: float
    center_frequency: float
    peak_power: float


def compute_spectrum(
    signal_data: np.ndarray,
    fs: float,
    fft_size: int = 2048,
    window: str = "hann",
) -> SpectrumResult:
    """Compute power spectrum using Welch's method or FFT."""
    if len(signal_data) < fft_size:
        fft_size = 2 ** int(np.log2(len(signal_data)))

    window_fn = np.hanning(fft_size)
    freqs = fft.fftfreq(fft_size, 1 / fs)[:fft_size // 2]
    spectrum = fft.fft(signal_data[:fft_size] * window_fn)
    power = np.abs(spectrum[:fft_size // 2]) ** 2
    power_db = 10 * np.log10(power + 1e-12)

    peak_idx = np.argmax(power_db)
    threshold = np.max(power_db) - 20
    occupied_indices = np.where(power_db > threshold)[0]
    occupied_bw = (freqs[occupied_indices[-1]] - freqs[occupied_indices[0]]) if len(occupied_indices) > 1 else 0

    peaks = _find_peaks(power_db, threshold, freqs)

    return SpectrumResult(
        frequencies=freqs,
        power_spectrum=power_db,
        peak_frequencies=peaks[:5],
        occupied_bandwidth=occupied_bw,
        center_frequency=freqs[peak_idx],
        peak_power=power_db[peak_idx],
    )


def _find_peaks(power_db: np.ndarray, threshold: float, freqs: np.ndarray) -> list[float]:
    """Simple peak detection in power spectrum."""
    peaks = []
    for i in range(1, len(power_db) - 1):
        if power_db[i] > threshold and power_db[i] > power_db[i - 1] and power_db[i] > power_db[i + 1]:
            peaks.append(freqs[i])
    return sorted(peaks, key=lambda f: abs(f), reverse=True)


def compute_spectrogram(
    signal_data: np.ndarray, fs: float, nperseg: int = 256, noverlap: int = 192
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute spectrogram for time-frequency analysis."""
    from scipy import signal as sig
    f, t, Sxx = sig.spectrogram(signal_data, fs, nperseg=nperseg, noverlap=noverlap, return_onesided=True)
    return f, t, 10 * np.log10(Sxx + 1e-12)


def cyclic_autocorrelation(signal_data: np.ndarray, alpha: float, max_lag: int) -> np.ndarray:
    """Compute cyclic autocorrelation for cyclostationary feature detection."""
    n = len(signal_data)
    lags = np.arange(-max_lag, max_lag + 1)
    r = np.zeros(len(lags), dtype=complex)

    for k, lag in enumerate(lags):
        idx1 = np.arange(max(0, -lag), min(n, n - lag))
        idx2 = idx1 + lag
        if len(idx1) == 0:
            continue
        r[k] = np.mean(
            signal_data[idx1] * np.conj(signal_data[idx2]) *
            np.exp(-2j * np.pi * alpha * idx1)
        )
    return lags, r
