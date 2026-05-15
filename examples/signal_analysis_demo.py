"""
Demo 1: MIMO Signal Processing without API (Local Simulation)

Demonstrates the signal processing and channel modeling capabilities
using synthetic data. No MiMo API key required.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from signal_processing.modulation import (
    generate_qam_symbols, modulate_bits, add_awgn, compute_evm, compute_ber,
)
from signal_processing.filtering import (
    design_fir_filter, raised_cosine_filter, matched_filter, estimate_snr,
)
from signal_processing.fft_analyzer import compute_spectrum, compute_spectrogram
from signal_processing.channel_models import (
    rayleigh_channel, rician_channel, apply_channel,
    ls_estimate, mmse_estimate, water_filling_power, MIMOChannel,
)
from tools.visualization import Visualizer

print("=" * 60)
print("  MiMo-SignalGuard: MIMO Signal Processing Demo")
print("=" * 60)

# 1. Generate QAM-modulated signal
print("\n[1] Generating 64QAM modulated signal...")
constellation = generate_qam_symbols("64QAM")
num_symbols = 10000
bits = np.random.randint(0, 2, num_symbols * 6)
tx_symbols = modulate_bits(bits, "64QAM")

# 2. Create MIMO channel (4x4)
print("\n[2] Creating 4x4 MIMO Rayleigh fading channel...")
channel = rayleigh_channel(num_rx=4, num_tx=4, correlation=0.3)
print(f"    Channel rank: {channel.rank}")
print(f"    Condition number: {channel.condition_number():.2f}")
print(f"    Capacity at 20dB SNR: {channel.capacity(100):.2f} bps/Hz")

# Reshape symbols for MIMO transmission
num_tx = 4
symbols_per_stream = len(tx_symbols) // num_tx
tx_matrix = tx_symbols[:symbols_per_stream * num_tx].reshape(num_tx, -1)

# 3. Apply channel and add noise
print("\n[3] Transmitting through MIMO channel with AWGN...")
rx_matrix = apply_channel(tx_matrix, channel)
rx_noisy = add_awgn(rx_matrix.flatten(), snr_db=15)
rx_matrix_noisy = rx_noisy.reshape(num_tx, -1)

# 4. Channel estimation
print("\n[4] Performing channel estimation...")
pilots = np.eye(num_tx, dtype=complex)
rx_pilots = apply_channel(pilots, channel)
h_ls = ls_estimate(rx_pilots, pilots)
print(f"    LS estimation Frobenius error: {np.linalg.norm(h_ls - channel.h_matrix, 'fro'):.4f}")

# 5. Spectrum analysis
print("\n[5] Analyzing signal spectrum...")
spectrum = compute_spectrum(rx_noisy, fs=30.72e6, fft_size=2048)
print(f"    Peak frequency: {spectrum.center_frequency / 1e6:.2f} MHz")
print(f"    Occupied bandwidth: {spectrum.occupied_bandwidth / 1e6:.2f} MHz")
print(f"    Peak power: {spectrum.peak_power:.1f} dB")
print(f"    Detected peaks at: {[f'{f/1e6:.1f} MHz' for f in spectrum.peak_frequencies[:3]]}")

# 6. SNR estimation
snr_est = estimate_snr(rx_noisy)
print(f"\n[6] Estimated SNR: {snr_est:.1f} dB")

# 7. Water-filling power allocation
print("\n[7] Computing water-filling power allocation...")
_, s, _ = np.linalg.svd(channel.h_matrix)
power_alloc = water_filling_power(s, total_power=1.0, noise_power=0.01)
print(f"    Power allocation across {len(s)} eigenmodes: {power_alloc}")

# 8. Generate visualizations
print("\n[8] Generating visualizations...")
path1 = Visualizer.plot_spectrum(spectrum, title="MIMO Signal Power Spectrum")
print(f"    Spectrum plot: {path1}")

path2 = Visualizer.plot_constellation(rx_noisy[:2000], title="Received Constellation (4x4 MIMO, 15dB SNR)")
print(f"    Constellation plot: {path2}")

_, _, Sxx = compute_spectrogram(rx_noisy[:10000], fs=30.72e6)
path3 = Visualizer.plot_spectrogram(*compute_spectrogram(rx_noisy[:10000], fs=30.72e6))
print(f"    Spectrogram plot: {path3}")

# 9. MIMO capacity curve
snr_range = np.arange(-5, 31, 5)
capacity_vals = [channel.capacity(10 ** (snr / 10)) for snr in snr_range]
path4 = Visualizer.plot_mimo_capacity(snr_range, np.array(capacity_vals), num_tx=4, num_rx=4)
print(f"    Capacity plot: {path4}")

print("\n" + "=" * 60)
print("  Demo complete! All figures saved to outputs/figures/")
print("=" * 60)
