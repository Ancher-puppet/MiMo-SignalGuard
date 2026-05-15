import numpy as np
from dataclasses import dataclass
from scipy import special


@dataclass
class MIMOChannel:
    """MIMO channel matrix H of shape (num_rx, num_tx)."""
    h_matrix: np.ndarray

    @property
    def num_tx(self) -> int:
        return self.h_matrix.shape[1]

    @property
    def num_rx(self) -> int:
        return self.h_matrix.shape[0]

    @property
    def rank(self) -> int:
        return np.linalg.matrix_rank(self.h_matrix)

    def condition_number(self) -> float:
        s = np.linalg.svd(self.h_matrix, compute_uv=False)
        return s[0] / s[-1] if s[-1] > 1e-12 else float("inf")

    def capacity(self, snr_linear: float) -> float:
        hh = self.h_matrix @ self.h_matrix.conj().T
        if self.num_rx <= self.num_tx:
            eigenvals = np.linalg.eigvalsh(hh)
        else:
            eigenvals = np.linalg.eigvalsh(self.h_matrix.conj().T @ self.h_matrix)
        eigenvals = np.maximum(eigenvals.real, 0)
        return float(np.sum(np.log2(1 + snr_linear / self.num_tx * eigenvals)))


def rayleigh_channel(num_rx: int, num_tx: int, correlation: float = 0.0) -> MIMOChannel:
    """Generate i.i.d. Rayleigh fading MIMO channel."""
    h = (np.random.randn(num_rx, num_tx) + 1j * np.random.randn(num_rx, num_tx)) / np.sqrt(2)
    if correlation > 0:
        r_tx = correlation ** np.abs(np.subtract.outer(np.arange(num_tx), np.arange(num_tx)))
        r_rx = correlation ** np.abs(np.subtract.outer(np.arange(num_rx), np.arange(num_rx)))
        r_tx_sqrt = np.linalg.cholesky(r_tx)
        r_rx_sqrt = np.linalg.cholesky(r_rx)
        h = r_rx_sqrt @ h @ r_tx_sqrt.T
    return MIMOChannel(h_matrix=h)


def rician_channel(num_rx: int, num_tx: int, k_factor_db: float,
                   los_angle_deg: float = 0.0) -> MIMOChannel:
    """Generate Rician fading MIMO channel with LOS component."""
    k_linear = 10 ** (k_factor_db / 10)
    los_power = np.sqrt(k_linear / (k_linear + 1))
    nlos_power = np.sqrt(1 / (k_linear + 1))

    los_angle_rad = np.deg2rad(los_angle_deg)
    h_los = np.ones((num_rx, num_tx), dtype=complex) * np.exp(1j * los_angle_rad)

    h_nlos = (np.random.randn(num_rx, num_tx) + 1j * np.random.randn(num_rx, num_tx)) / np.sqrt(2)
    h = los_power * h_los + nlos_power * h_nlos
    return MIMOChannel(h_matrix=h)


def apply_channel(signal: np.ndarray, channel: MIMOChannel) -> np.ndarray:
    """Pass signal through MIMO channel H. signal shape: (num_tx, samples)."""
    return channel.h_matrix @ signal


def ls_estimate(received: np.ndarray, pilots: np.ndarray) -> np.ndarray:
    """Least Squares channel estimation using known pilots."""
    return received @ np.linalg.pinv(pilots)


def mmse_estimate(received: np.ndarray, pilots: np.ndarray, noise_var: float,
                  channel_cov: np.ndarray | None = None) -> np.ndarray:
    """MMSE channel estimation."""
    num_rx = received.shape[0]
    if channel_cov is None:
        channel_cov = np.eye(num_rx)

    pilot_corr = pilots @ pilots.conj().T
    h_ls = ls_estimate(received, pilots)
    h_mmse = channel_cov @ np.linalg.inv(
        channel_cov + noise_var * np.linalg.inv(pilot_corr)
    ) @ h_ls
    return h_mmse


def water_filling_power(singular_values: np.ndarray, total_power: float,
                        noise_power: float) -> np.ndarray:
    """Water-filling power allocation across eigenmodes."""
    gains = singular_values ** 2 / noise_power
    level = total_power
    sorted_gains = np.sort(gains)[::-1]
    num_modes = len(sorted_gains)

    for k in range(num_modes, 0, -1):
        level = (total_power + np.sum(1 / sorted_gains[:k])) / k
        if level > 1 / sorted_gains[k - 1]:
            break

    allocated = np.maximum(level - 1 / gains, 0)
    return allocated
