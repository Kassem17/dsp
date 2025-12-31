import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import get_window, freqz, firwin, filtfilt


def part_a_truncated_sine_pulse():
    fs = 8000          # sampling frequency (Hz)
    N = 40             # period of sine (samples)
    L = 5 * N          # non-zero samples (pulse length)
    A = 1.0            # amplitude
    delay_s = 0.015    # delay in seconds
    D = int(round(delay_s * fs))  # delay in samples
    alpha = 0.995      # exponential decay factor
    noise_amp = 0.1    # noise amplitude

    total_len = L + D + 100
    n = np.arange(total_len)
    t = n / fs

    # Original truncated sine pulse x[n]
    x = np.zeros(total_len)
    idx = np.arange(L)
    x[idx] = A * np.sin(2.0 * np.pi * idx / N)

    # Delayed, decayed, noisy version y[n]
    y = np.zeros(total_len)
    idx_delayed = idx + D
    valid = idx_delayed < total_len
    idx_delayed = idx_delayed[valid]
    idx_valid = idx[valid]

    decay = alpha ** idx_delayed
    y[idx_delayed] = decay * x[idx_valid]
    y += noise_amp * (2.0 * np.random.rand(total_len) - 1.0)

    # Cross-correlation between y and x
    rxy = np.correlate(y, x, mode='full')
    lags = np.arange(-len(x) + 1, len(y))
    max_idx = np.argmax(np.abs(rxy))
    lag_max = lags[max_idx]
    time_lag = lag_max / fs

    print("=== Part A ===")
    print(f"Estimated delay: {lag_max} samples, {time_lag:.6f} s")

    # Plots
    plt.figure(figsize=(10, 8))
    plt.subplot(3, 1, 1)
    plt.plot(t, x)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.title('Part A - Original truncated sine pulse x[n]')

    plt.subplot(3, 1, 2)
    plt.plot(t, y)
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.title('Part A - Delayed, decayed, noisy pulse y[n]')

    plt.subplot(3, 1, 3)
    plt.plot(lags, rxy)
    plt.axvline(lag_max, color='r', linestyle='--',
                label=f'Lag = {lag_max} ({time_lag:.4f} s)')
    plt.xlabel('Lag (samples)')
    plt.ylabel('Correlation')
    plt.title('Part A - Cross-correlation r_yx[k]')
    plt.legend()
    plt.tight_layout()
    plt.show()




# =========================================================
# Main entry point
# =========================================================

if __name__ == '__main__':
    part_a_truncated_sine_pulse()

