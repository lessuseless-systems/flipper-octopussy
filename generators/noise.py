"""
Noise and Channel Impairments Module

Provides realistic channel impairments for RF signal training data:
- AWGN (Additive White Gaussian Noise)
- Multipath fading (Rayleigh, Rician)
- Frequency offset and carrier drift
- Phase noise
- Timing jitter
- Amplitude variations

These impairments simulate real-world conditions for robust ML model training.
"""

import numpy as np
from typing import Union, Optional
from scipy import signal as scipy_signal


def add_awgn(signal: np.ndarray, snr_db: float) -> np.ndarray:
    """Add Additive White Gaussian Noise at specified SNR

    Args:
        signal: Input signal (real or complex)
        snr_db: Signal-to-Noise Ratio in dB

    Returns:
        Noisy signal
    """
    # Calculate signal power
    signal_power = np.mean(np.abs(signal)**2)

    # Calculate noise power from SNR
    snr_linear = 10**(snr_db / 10.0)
    noise_power = signal_power / snr_linear

    # Generate noise
    if np.iscomplexobj(signal):
        # Complex signal: add noise to both I and Q
        noise = np.sqrt(noise_power/2) * (
            np.random.randn(len(signal)) + 1j * np.random.randn(len(signal))
        )
    else:
        # Real signal
        noise = np.sqrt(noise_power) * np.random.randn(len(signal))

    return signal + noise


def add_multipath_fading(signal: np.ndarray, n_paths: int = 3,
                        max_delay_samples: int = 10,
                        fading_type: str = "rayleigh") -> np.ndarray:
    """Add multipath fading effects

    Args:
        signal: Input signal (complex recommended)
        n_paths: Number of propagation paths
        max_delay_samples: Maximum delay in samples
        fading_type: 'rayleigh' or 'rician'

    Returns:
        Signal with multipath fading
    """
    output = np.zeros(len(signal) + max_delay_samples, dtype=complex)

    # Ensure signal is complex
    if not np.iscomplexobj(signal):
        signal = signal.astype(complex)

    for path_idx in range(n_paths):
        # Random delay
        delay = np.random.randint(0, max_delay_samples + 1)

        # Random attenuation
        if fading_type == "rayleigh":
            # Rayleigh fading (no direct path)
            attenuation = np.random.rayleigh(1.0 / np.sqrt(n_paths))
        elif fading_type == "rician":
            # Rician fading (includes direct path)
            k_factor = 3  # Rician K-factor
            los = np.sqrt(k_factor / (k_factor + 1))
            nlos = np.sqrt(1 / (k_factor + 1)) * np.random.rayleigh(1.0)
            attenuation = los + nlos
        else:
            raise ValueError(f"Unknown fading type: {fading_type}")

        # Random phase shift
        phase = np.random.uniform(0, 2*np.pi)

        # Apply path
        delayed_signal = attenuation * signal * np.exp(1j * phase)
        output[delay:delay+len(signal)] += delayed_signal

    return output[:len(signal)]


def add_frequency_offset(signal: np.ndarray, offset_hz: float,
                        sample_rate: float) -> np.ndarray:
    """Add frequency offset (Doppler, oscillator drift)

    Args:
        signal: Input signal (complex)
        offset_hz: Frequency offset in Hz
        sample_rate: Sample rate in Hz

    Returns:
        Signal with frequency offset
    """
    if not np.iscomplexobj(signal):
        signal = signal.astype(complex)

    t = np.arange(len(signal)) / sample_rate
    offset_phasor = np.exp(1j * 2 * np.pi * offset_hz * t)

    return signal * offset_phasor


def add_phase_noise(signal: np.ndarray, phase_std_deg: float = 5.0,
                   corner_freq_ratio: float = 0.01) -> np.ndarray:
    """Add phase noise via random walk

    Args:
        signal: Input signal (complex)
        phase_std_deg: Standard deviation of phase noise in degrees
        corner_freq_ratio: Corner frequency as ratio of sample rate (for colored noise)

    Returns:
        Signal with phase noise
    """
    if not np.iscomplexobj(signal):
        signal = signal.astype(complex)

    # Generate white phase noise
    phase_noise_white = np.random.randn(len(signal)) * np.deg2rad(phase_std_deg)

    # Apply 1/f characteristic (colored noise)
    if corner_freq_ratio > 0:
        # Design low-pass filter for colored phase noise
        b, a = scipy_signal.butter(2, corner_freq_ratio, btype='low')
        phase_noise = scipy_signal.lfilter(b, a, phase_noise_white)
    else:
        phase_noise = phase_noise_white

    # Cumulative sum for random walk
    phase_cumulative = np.cumsum(phase_noise)

    # Apply phase noise
    return signal * np.exp(1j * phase_cumulative)


def add_carrier_offset(signal: np.ndarray, offset_ppm: float,
                      carrier_freq: float, sample_rate: float) -> np.ndarray:
    """Add carrier frequency offset in parts-per-million

    Args:
        signal: Input signal (complex)
        offset_ppm: Frequency offset in PPM
        carrier_freq: Carrier frequency in Hz
        sample_rate: Sample rate in Hz

    Returns:
        Signal with carrier offset
    """
    offset_hz = carrier_freq * offset_ppm / 1e6
    return add_frequency_offset(signal, offset_hz, sample_rate)


def add_iq_imbalance(signal: np.ndarray, amplitude_imbalance_db: float = 0.5,
                    phase_imbalance_deg: float = 2.0) -> np.ndarray:
    """Add IQ imbalance (amplitude and phase mismatch)

    Args:
        signal: Complex input signal
        amplitude_imbalance_db: Amplitude imbalance in dB
        phase_imbalance_deg: Phase imbalance in degrees

    Returns:
        Signal with IQ imbalance
    """
    if not np.iscomplexobj(signal):
        raise ValueError("Signal must be complex for IQ imbalance")

    # Separate I and Q
    i = np.real(signal)
    q = np.imag(signal)

    # Apply amplitude imbalance
    amp_factor = 10**(amplitude_imbalance_db / 20.0)
    i_imbalanced = i * amp_factor

    # Apply phase imbalance
    phase_rad = np.deg2rad(phase_imbalance_deg)
    q_imbalanced = q * np.cos(phase_rad) + i * np.sin(phase_rad)

    return i_imbalanced + 1j * q_imbalanced


def add_dc_offset(signal: np.ndarray, dc_level: float = 0.1) -> np.ndarray:
    """Add DC offset to signal

    Args:
        signal: Input signal
        dc_level: DC offset level (fraction of signal power)

    Returns:
        Signal with DC offset
    """
    signal_power = np.sqrt(np.mean(np.abs(signal)**2))
    dc = dc_level * signal_power

    if np.iscomplexobj(signal):
        # Add to both I and Q
        return signal + dc * (1 + 1j)
    else:
        return signal + dc


def add_clipping(signal: np.ndarray, threshold_db: float = -3.0) -> np.ndarray:
    """Add clipping distortion (saturation)

    Args:
        signal: Input signal
        threshold_db: Clipping threshold in dB relative to signal peak

    Returns:
        Clipped signal
    """
    signal_peak = np.max(np.abs(signal))
    threshold = signal_peak * 10**(threshold_db / 20.0)

    if np.iscomplexobj(signal):
        # Clip magnitude
        magnitude = np.abs(signal)
        phase = np.angle(signal)
        magnitude_clipped = np.minimum(magnitude, threshold)
        return magnitude_clipped * np.exp(1j * phase)
    else:
        return np.clip(signal, -threshold, threshold)


def add_quantization_noise(signal: np.ndarray, n_bits: int = 8) -> np.ndarray:
    """Add quantization noise (ADC simulation)

    Args:
        signal: Input signal
        n_bits: Number of quantization bits

    Returns:
        Quantized signal
    """
    # Normalize to [-1, 1]
    signal_norm = signal / (np.max(np.abs(signal)) + 1e-10)

    # Quantize
    levels = 2**n_bits
    quantized = np.round(signal_norm * (levels // 2)) / (levels // 2)

    # Restore original scale
    return quantized * np.max(np.abs(signal))


def add_selective_fading(signal: np.ndarray, sample_rate: float,
                        doppler_spread_hz: float = 100.0) -> np.ndarray:
    """Add frequency-selective fading (Jakes model)

    Args:
        signal: Input signal (complex)
        sample_rate: Sample rate in Hz
        doppler_spread_hz: Maximum Doppler spread in Hz

    Returns:
        Signal with frequency-selective fading
    """
    if not np.iscomplexobj(signal):
        signal = signal.astype(complex)

    # Generate Jakes fading coefficients
    n_samples = len(signal)
    t = np.arange(n_samples) / sample_rate

    # Simplified Jakes model: sum of sinusoids
    n_oscillators = 8
    fading = np.zeros(n_samples, dtype=complex)

    for i in range(n_oscillators):
        freq = doppler_spread_hz * np.cos(2 * np.pi * i / n_oscillators)
        phase = np.random.uniform(0, 2*np.pi)
        fading += np.exp(1j * (2 * np.pi * freq * t + phase))

    fading /= np.sqrt(n_oscillators)

    return signal * fading


class ChannelSimulator:
    """Complete channel simulator with multiple impairments"""

    def __init__(self, sample_rate: float, carrier_freq: Optional[float] = None):
        self.sample_rate = sample_rate
        self.carrier_freq = carrier_freq

    def apply(self, signal: np.ndarray, **impairments) -> np.ndarray:
        """Apply multiple channel impairments

        Args:
            signal: Input signal
            **impairments: Dictionary of impairment parameters

        Available impairments:
            - snr_db: SNR in dB
            - multipath: Dict with 'n_paths', 'max_delay', 'type'
            - freq_offset_hz: Frequency offset in Hz
            - freq_offset_ppm: Frequency offset in PPM (requires carrier_freq)
            - phase_noise_deg: Phase noise std in degrees
            - iq_imbalance: Dict with 'amplitude_db', 'phase_deg'
            - dc_offset: DC offset level
            - clipping_db: Clipping threshold in dB
            - quantization_bits: Number of ADC bits
            - doppler_hz: Doppler spread in Hz

        Returns:
            Signal with applied impairments
        """
        result = signal.copy()

        # Multipath fading
        if 'multipath' in impairments:
            mp = impairments['multipath']
            result = add_multipath_fading(
                result,
                n_paths=mp.get('n_paths', 3),
                max_delay_samples=mp.get('max_delay', 10),
                fading_type=mp.get('type', 'rayleigh')
            )

        # Frequency offset
        if 'freq_offset_hz' in impairments:
            result = add_frequency_offset(
                result,
                impairments['freq_offset_hz'],
                self.sample_rate
            )

        if 'freq_offset_ppm' in impairments:
            if self.carrier_freq is None:
                raise ValueError("carrier_freq required for PPM offset")
            result = add_carrier_offset(
                result,
                impairments['freq_offset_ppm'],
                self.carrier_freq,
                self.sample_rate
            )

        # Phase noise
        if 'phase_noise_deg' in impairments:
            result = add_phase_noise(result, impairments['phase_noise_deg'])

        # IQ imbalance
        if 'iq_imbalance' in impairments:
            iq = impairments['iq_imbalance']
            result = add_iq_imbalance(
                result,
                amplitude_imbalance_db=iq.get('amplitude_db', 0.5),
                phase_imbalance_deg=iq.get('phase_deg', 2.0)
            )

        # DC offset
        if 'dc_offset' in impairments:
            result = add_dc_offset(result, impairments['dc_offset'])

        # Doppler spread
        if 'doppler_hz' in impairments:
            result = add_selective_fading(
                result,
                self.sample_rate,
                impairments['doppler_hz']
            )

        # AWGN (apply last for proper SNR)
        if 'snr_db' in impairments:
            result = add_awgn(result, impairments['snr_db'])

        # Clipping (after noise)
        if 'clipping_db' in impairments:
            result = add_clipping(result, impairments['clipping_db'])

        # Quantization (last step)
        if 'quantization_bits' in impairments:
            result = add_quantization_noise(result, impairments['quantization_bits'])

        return result


if __name__ == "__main__":
    # Example usage
    print("=== Channel Impairments Test ===")

    # Generate test signal
    sample_rate = 1e6
    duration = 0.01
    t = np.arange(int(sample_rate * duration)) / sample_rate

    # Complex sinusoid
    signal = np.exp(1j * 2 * np.pi * 10e3 * t)

    print(f"Original signal: {len(signal)} samples")
    print(f"Signal power: {10*np.log10(np.mean(np.abs(signal)**2)):.2f} dB")

    # Test individual impairments
    noisy = add_awgn(signal, snr_db=10)
    print(f"\nWith AWGN (10 dB SNR):")
    print(f"  Noisy power: {10*np.log10(np.mean(np.abs(noisy)**2)):.2f} dB")

    multipath = add_multipath_fading(signal, n_paths=3)
    print(f"\nWith multipath fading:")
    print(f"  Power: {10*np.log10(np.mean(np.abs(multipath)**2)):.2f} dB")

    freq_offset = add_frequency_offset(signal, offset_hz=1000, sample_rate=sample_rate)
    print(f"\nWith frequency offset (1 kHz):")
    print(f"  Applied successfully")

    # Test channel simulator
    print("\n=== Complete Channel Simulation ===")
    channel = ChannelSimulator(sample_rate=sample_rate, carrier_freq=433.92e6)

    impaired = channel.apply(
        signal,
        snr_db=5,
        multipath={'n_paths': 3, 'max_delay': 10, 'type': 'rayleigh'},
        freq_offset_ppm=10,
        phase_noise_deg=3.0,
        dc_offset=0.05
    )

    print(f"Final signal power: {10*np.log10(np.mean(np.abs(impaired)**2)):.2f} dB")
    print("All impairments applied successfully!")
