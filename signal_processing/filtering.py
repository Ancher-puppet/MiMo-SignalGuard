import numpy as np
from scipy import signal
from typing import Literal


def design_fir_filter(
    cutoff: float,
    fs: float,
    num_taps: int = 101,
    filter_type: Literal["lowpass", "highpass", "bandpass", "bandstop"] = "lowpass",
    cutoff2: float | None = None,
    window: str = "hamming",
) -> np.ndarray:
    """Design an FIR filter for communication signal processing."""
    nyquist = fs / 2
    if filter_type in ("bandpass", "bandstop") and cutoff2 is not None:
        bands = [0, cutoff / nyquist, cutoff2 / nyquist, 1] if filter_type == "bandstop" else [0, 0, cutoff / nyquist, cutoff2 / nyquist]
        desired = [1, 0] if filter_type == "bandstop" else [0, 1]
        return signal.firwin2(num_taps, [0, cutoff / nyquist, cutoff2 / nyquist, 1],
                              [1, 1, 0, 0] if filter_type == "bandpass" else [0, 0, 1, 1],
                              window=window, fs=fs)

    cutoff_norm = cutoff / nyquist
    return signal.firwin(num_taps, cutoff_norm, window=window, pass_zero=filter_type == "lowpass", fs=fs)


def raised_cosine_filter(
    beta: float, sps: int, span: int = 10
) -> np.ndarray:
    """Design a raised-cosine pulse-shaping filter."""
    t = np.arange(-span * sps, span * sps + 1) / sps
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.sinc(t) * np.cos(np.pi * beta * t) / (1 - (2 * beta * t) ** 2)
    h[np.isnan(h)] = 1.0
    h[span * sps] = beta / 2 * np.sin(np.pi / (2 * beta))
    return h / np.sqrt(np.sum(h**2))


def matched_filter(signal_data: np.ndarray, pulse_shape: np.ndarray, sps: int) -> np.ndarray:
    """Apply matched filter (correlator) to received signal."""
    return signal.correlate(signal_data, pulse_shape, mode="same")[::sps]


def estimate_snr(signal_data: np.ndarray, silent_period: np.ndarray | None = None) -> float:
    """Estimate SNR from received signal. Uses silent period for noise estimation if provided."""
    if silent_period is not None:
        noise_power = np.mean(np.abs(silent_period) ** 2)
    else:
        sorted_power = np.sort(np.abs(signal_data) ** 2)
        noise_power = np.mean(sorted_power[:max(1, len(sorted_power) // 10)])

    total_power = np.mean(np.abs(signal_data) ** 2)
    signal_power = max(total_power - noise_power, 1e-12)
    return 10 * np.log10(signal_power / noise_power)
