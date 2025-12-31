import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import firwin, freqz, convolve, get_window

# --- 🎯 Global Constants for Filter Design (Example Values) ---
# Assuming the dominant tone is near 1000 Hz for this example.
FS = 600  # Example Sampling Frequency (Hz)

# Bandstop Frequencies (Normalized by FS/2)
WS1_NORM = 950 / (FS / 2)  # Normalized Lower Stopband Edge (950 Hz)
WS2_NORM = 1050 / (FS / 2)  # Normalized Upper Stopband Edge (1050 Hz)
WP1_NORM = 900 / (FS / 2)  # Normalized Lower Passband Edge (900 Hz)
WP2_NORM = 1100 / (FS / 2)  # Normalized Upper Passband Edge (1100 Hz)

# Desired Stopband Attenuation (in dB)
A_STOP_DB = 45  # Minimum Stopband Attenuation (e.g., -45 dB)


# --- 1. Read and Plot the Audio Signal ---

def read_and_plot_audio(filename):
    """Loads audio data, extracts information, and plots the time-domain signal."""
    # fs: The sampling frequency. audio_data: Raw audio samples.
    fs, audio_data = wavfile.read(filename)

    # Convert to mono if stereo
    if audio_data.ndim > 1:
        audio_data = audio_data[:, 0]

    # Store the original data type and normalization factor before converting to float
    dtype = audio_data.dtype
    max_val = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else 1.0

    # Normalize data to float type for processing
    data = audio_data / max_val

    # N: Total number of samples. t: Time vector.
    N = len(data)
    t = np.arange(N) / fs

    plt.figure(figsize=(10, 8))
    plt.subplot(3, 2, 1)
    plt.plot(t, data)
    plt.title('original audio signal')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.grid(True)

    # Return fs, normalized data, and the original data type for saving later
    return fs, data, dtype, max_val


# --- 2. Compute and Plot the Magnitude Spectrum ---

def compute_and_plot_spectrum(fs, data, subplot_pos=2):
    """Computes and plots the magnitude spectrum using FFT."""
    N = len(data)
    fft_result = np.fft.fft(data)
    fft_shifted = np.fft.fftshift(fft_result)
    mag_spectrum_dB = 20 * np.log10(np.abs(fft_shifted) + 1e-6)
    freq_axis = np.fft.fftshift(np.fft.fftfreq(N, 1 / fs))

    plt.subplot(3, 2, subplot_pos)
    positive_freq_mask = freq_axis >= 0
    plt.plot(freq_axis[positive_freq_mask], mag_spectrum_dB[positive_freq_mask])
    plt.title('Centered FFT Magnitude (dB)')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Amplitude (dB)')
    plt.xlim(0, fs / 2)
    plt.grid(True)

    return freq_axis, mag_spectrum_dB


# --- 3. Design a Bandstop FIR Filter (Window Method) ---

def design_bandstop_fir_filter(fs, a_stop_db, wp1_norm, ws1_norm, ws2_norm, wp2_norm):
    """Designs a bandstop FIR filter using the windowing method."""

    # Corrected window selection: using 'hann' for Hanning
    if a_stop_db <= 25:
        window_name = 'boxcar'
        B_factor = 0.9
    elif a_stop_db <= 55:
        window_name = 'hann'  # CORRECTED: Use 'hann'
        B_factor = 3.1
    else:
        window_name = 'hann'
        B_factor = 3.1

    # BW_norm: The narrowest transition width (normalized).
    BW_norm = min(
        abs(ws1_norm - wp1_norm),
        abs(wp2_norm - ws2_norm)
    )

    # M: The Filter Length (number of taps). Must be odd for linear phase.
    M = int(np.ceil(B_factor / BW_norm))
    if M % 2 == 0:
        M += 1

    # Cutoff Frequencies (average of pass/stop edges)
    f_cutoff1_norm = (wp1_norm + ws1_norm) / 2
    f_cutoff2_norm = (wp2_norm + ws2_norm) / 2

    # h: The filter coefficients (impulse response).
    h = firwin(
        numtaps=M,
        cutoff=[f_cutoff1_norm, f_cutoff2_norm],
        pass_zero=False,  # Bandstop filter
        window=window_name,
        fs=fs
    )

    # --- Plot Filter Design Details (Figure 1-2 equivalent) ---
    plt.figure(figsize=(10, 8))

    # 1. Window Sequence Plot
    w = get_window(window_name, M)
    plt.subplot(2, 2, 2)
    plt.plot(w)
    plt.title(f'{window_name.capitalize()} Window Sequence w[n]')
    plt.xlabel('Sample Index (n)')
    plt.ylabel('Amplitude')
    plt.grid(True)

    # 2. Windowed Impulse Response (h[n]) Plot (FIXED: removed use_line_collection)
    plt.subplot(2, 2, 3)
    plt.stem(np.arange(M), h)
    plt.title(f'Windowed Impulse Response h[n] (M={M})')
    plt.xlabel('Sample Index (n)')
    plt.ylabel('Amplitude')
    plt.grid(True)

    # 3. Log Magnitude Frequency Response H(w)
    W, H = freqz(h, worN=2048, fs=fs)
    H_mag_dB = 20 * np.log10(np.abs(H) + 1e-6)

    plt.subplot(2, 2, 4)
    plt.plot(W, H_mag_dB)
    plt.title('Log Magnitude Frequency Response H(w)')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Magnitude (dB)')
    plt.ylim(-100, 5)
    plt.xlim(0, fs / 2)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    print(f"\n--- Filter Design Parameters ---")
    print(f"Sampling Frequency (fs): {fs} Hz")
    print(f"Window Type Selected: {window_name.capitalize()} (Attenuation $\\approx$ {a_stop_db} dB)")
    print(f"Calculated Filter Length (M): {M} taps")

    return h


# --- 4. Filter the Audio Signal ---

def filter_audio_signal(data, h):
    """Convolves the input signal with the designed filter's impulse response."""
    # filtered_data: The tone-suppressed audio signal.
    filtered_data = convolve(data, h, mode='same')
    return filtered_data


# --- 5. Program Output (Main Execution) ---

def main_program_output(input_filename, output_filename):
    """Executes all tasks, generates plots, and saves the filtered audio."""

    # Read Audio and get original metadata
    # original_data: Normalized time-domain signal. dtype: Original numpy data type.
    fs, original_data, dtype, max_val = read_and_plot_audio(input_filename)

    global FS
    FS = fs

    # Original Signal Spectrum
    compute_and_plot_spectrum(fs, original_data, subplot_pos=2)

    # Design Filter
    h = design_bandstop_fir_filter(fs, A_STOP_DB, WP1_NORM, WS1_NORM, WS2_NORM, WP2_NORM)

    # Filter Audio
    filtered_data = filter_audio_signal(original_data, h)

    # --- 💾 Save Filtered Audio File ---
    # Rescale the filtered data back to the original integer range and data type.
    # audio_out: Data ready to be written to WAV file.
    audio_out = np.asarray(filtered_data * max_val, dtype=dtype)

    # Write the new WAV file
    wavfile.write(output_filename, fs, audio_out)
    print(f"\n🎉 Filtered audio successfully saved to: {output_filename}")

    # --- 📊 Final Plots ---
    t_final = np.arange(len(original_data)) / fs

    # 1. Filtered Signal Time Domain
    plt.subplot(3, 2, 5)
    plt.plot(t_final, filtered_data)
    plt.title('filtered signal')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.grid(True)

    # 2. Filtered Signal Spectrum
    compute_and_plot_spectrum(fs, filtered_data, subplot_pos=6)
    plt.title('Centered FFT Magnitude (dB) - Filtered')

    # Final Plot Display
    plt.suptitle("Audio Signal Processing: Tone Suppression", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


# --- Execution Example ---
if __name__ == "__main__":
    INPUT_FILE = 'audio_v6.wav'  # ⬅️ CHANGE THIS TO YOUR INPUT FILE
    OUTPUT_FILE = 'filtered_audio_output.wav'  # ⬅️ This is the new, clean file

    try:
        main_program_output(INPUT_FILE, OUTPUT_FILE)
    except FileNotFoundError:
        print(f"\n*** ERROR: Input file '{INPUT_FILE}' not found. Please ensure the path is correct. ***")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")