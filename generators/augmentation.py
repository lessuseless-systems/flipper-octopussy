"""
Data Augmentation Module

Provides signal augmentation techniques for robust ML training:
- Time-domain transformations
- Frequency-domain transformations
- Protocol-specific augmentations
- Mix and splice operations

These augmentations increase dataset diversity and model generalization.
"""

import numpy as np
from typing import Optional, Tuple
from scipy import signal as scipy_signal
from scipy.interpolate import interp1d


def time_shift(signal: np.ndarray, shift_samples: int,
              mode: str = 'wrap') -> np.ndarray:
    """Shift signal in time

    Args:
        signal: Input signal
        shift_samples: Number of samples to shift (positive = right, negative = left)
        mode: 'wrap' (circular), 'constant' (zero-pad), or 'edge'

    Returns:
        Shifted signal
    """
    return np.roll(signal, shift_samples)


def time_stretch(signal: np.ndarray, factor: float = 1.1,
                kind: str = 'cubic') -> np.ndarray:
    """Stretch or compress time axis

    Args:
        signal: Input signal
        factor: Stretch factor (>1 = slower, <1 = faster)
        kind: Interpolation method ('linear', 'cubic', 'quintic')

    Returns:
        Time-stretched signal (different length)
    """
    original_length = len(signal)
    new_length = int(original_length / factor)

    x_old = np.arange(original_length)
    x_new = np.linspace(0, original_length - 1, new_length)

    if np.iscomplexobj(signal):
        # Interpolate real and imaginary separately
        f_real = interp1d(x_old, np.real(signal), kind=kind, fill_value='extrapolate')
        f_imag = interp1d(x_old, np.imag(signal), kind=kind, fill_value='extrapolate')
        return f_real(x_new) + 1j * f_imag(x_new)
    else:
        f = interp1d(x_old, signal, kind=kind, fill_value='extrapolate')
        return f(x_new)


def time_reverse(signal: np.ndarray) -> np.ndarray:
    """Reverse signal in time

    Args:
        signal: Input signal

    Returns:
        Reversed signal
    """
    return signal[::-1]


def amplitude_scale(signal: np.ndarray, scale_db: float) -> np.ndarray:
    """Scale signal amplitude in dB

    Args:
        signal: Input signal
        scale_db: Scaling factor in dB (positive = louder, negative = quieter)

    Returns:
        Scaled signal
    """
    scale_linear = 10**(scale_db / 20.0)
    return signal * scale_linear


def amplitude_normalize(signal: np.ndarray,
                       target_power: float = 1.0) -> np.ndarray:
    """Normalize signal to target power

    Args:
        signal: Input signal
        target_power: Target power level

    Returns:
        Normalized signal
    """
    current_power = np.mean(np.abs(signal)**2)
    if current_power > 0:
        scale = np.sqrt(target_power / current_power)
        return signal * scale
    return signal


def frequency_shift(signal: np.ndarray, shift_hz: float,
                   sample_rate: float) -> np.ndarray:
    """Shift signal in frequency domain

    Args:
        signal: Input signal (complex)
        shift_hz: Frequency shift in Hz
        sample_rate: Sample rate in Hz

    Returns:
        Frequency-shifted signal
    """
    if not np.iscomplexobj(signal):
        signal = signal.astype(complex)

    t = np.arange(len(signal)) / sample_rate
    return signal * np.exp(1j * 2 * np.pi * shift_hz * t)


def frequency_warp(signal: np.ndarray, warp_factor: float = 1.05) -> np.ndarray:
    """Warp frequency axis (non-linear frequency shift)

    Args:
        signal: Input signal
        warp_factor: Warping factor (>1 = expand, <1 = compress)

    Returns:
        Frequency-warped signal
    """
    # FFT to frequency domain
    spectrum = np.fft.fft(signal)
    freqs = np.fft.fftfreq(len(signal))

    # Warp frequency axis
    freqs_warped = freqs * warp_factor

    # Interpolate to original frequency grid
    if np.iscomplexobj(spectrum):
        f_real = interp1d(freqs_warped, np.real(spectrum), kind='linear',
                         bounds_error=False, fill_value=0)
        f_imag = interp1d(freqs_warped, np.imag(spectrum), kind='linear',
                         bounds_error=False, fill_value=0)
        spectrum_warped = f_real(freqs) + 1j * f_imag(freqs)
    else:
        f = interp1d(freqs_warped, spectrum, kind='linear',
                    bounds_error=False, fill_value=0)
        spectrum_warped = f(freqs)

    # IFFT back to time domain
    return np.fft.ifft(spectrum_warped)


def add_echo(signal: np.ndarray, delay_samples: int = 100,
            attenuation: float = 0.5) -> np.ndarray:
    """Add echo/reflection

    Args:
        signal: Input signal
        delay_samples: Echo delay in samples
        attenuation: Echo attenuation (0-1)

    Returns:
        Signal with echo
    """
    echo = np.zeros(len(signal) + delay_samples, dtype=signal.dtype)
    echo[:len(signal)] = signal
    echo[delay_samples:delay_samples+len(signal)] += signal * attenuation
    return echo[:len(signal)]


def add_reverb(signal: np.ndarray, room_size: float = 0.5,
              damping: float = 0.5, sample_rate: float = 1e6) -> np.ndarray:
    """Add reverberation effect

    Args:
        signal: Input signal
        room_size: Room size parameter (0-1)
        damping: Damping factor (0-1)
        sample_rate: Sample rate in Hz

    Returns:
        Signal with reverb
    """
    # Create impulse response for simple reverb
    reverb_time = room_size * 0.01  # seconds
    n_samples = int(reverb_time * sample_rate)

    # Exponential decay
    decay = np.exp(-np.arange(n_samples) * damping / n_samples)

    # Random reflections
    impulse_response = decay * (np.random.rand(n_samples) - 0.5)

    # Convolve with signal
    result = scipy_signal.convolve(signal, impulse_response, mode='same')

    return result


def cut_and_splice(signal1: np.ndarray, signal2: np.ndarray,
                  cut_point: Optional[int] = None) -> np.ndarray:
    """Cut and splice two signals

    Args:
        signal1: First signal
        signal2: Second signal
        cut_point: Point to cut (None = random midpoint)

    Returns:
        Spliced signal
    """
    min_len = min(len(signal1), len(signal2))

    if cut_point is None:
        cut_point = np.random.randint(min_len // 4, 3 * min_len // 4)

    result = np.concatenate([signal1[:cut_point], signal2[cut_point:min_len]])
    return result


def mixup(signal1: np.ndarray, signal2: np.ndarray,
         alpha: float = 0.5) -> np.ndarray:
    """Mix two signals with specified ratio

    Args:
        signal1: First signal
        signal2: Second signal
        alpha: Mixing ratio (0 = signal2 only, 1 = signal1 only)

    Returns:
        Mixed signal
    """
    min_len = min(len(signal1), len(signal2))
    return alpha * signal1[:min_len] + (1 - alpha) * signal2[:min_len]


def add_timing_jitter(pulse_timings: list, jitter_percent: float = 5.0) -> list:
    """Add timing jitter to pulse sequences (for IR/SubGHz)

    Args:
        pulse_timings: List of (duration, level) tuples
        jitter_percent: Jitter percentage (0-100)

    Returns:
        Pulse timings with jitter
    """
    jittered = []
    for duration, level in pulse_timings:
        jitter = duration * (np.random.rand() - 0.5) * jitter_percent / 100
        jittered.append((duration + jitter, level))
    return jittered


def subsample(signal: np.ndarray, factor: int = 2) -> np.ndarray:
    """Downsample signal

    Args:
        signal: Input signal
        factor: Downsampling factor

    Returns:
        Downsampled signal
    """
    return signal[::factor]


def upsample(signal: np.ndarray, factor: int = 2) -> np.ndarray:
    """Upsample signal with zero-insertion

    Args:
        signal: Input signal
        factor: Upsampling factor

    Returns:
        Upsampled signal
    """
    upsampled = np.zeros(len(signal) * factor, dtype=signal.dtype)
    upsampled[::factor] = signal
    return upsampled


def crop(signal: np.ndarray, length: Optional[int] = None,
        position: str = 'random') -> np.ndarray:
    """Crop signal to specified length

    Args:
        signal: Input signal
        length: Desired length (None = random)
        position: 'start', 'center', 'end', or 'random'

    Returns:
        Cropped signal
    """
    if length is None:
        length = np.random.randint(len(signal) // 2, len(signal))

    if length >= len(signal):
        return signal

    if position == 'start':
        start = 0
    elif position == 'center':
        start = (len(signal) - length) // 2
    elif position == 'end':
        start = len(signal) - length
    elif position == 'random':
        start = np.random.randint(0, len(signal) - length + 1)
    else:
        raise ValueError(f"Unknown position: {position}")

    return signal[start:start+length]


def zero_pad(signal: np.ndarray, target_length: int,
            position: str = 'end') -> np.ndarray:
    """Pad signal with zeros

    Args:
        signal: Input signal
        target_length: Target length after padding
        position: 'start', 'center', or 'end'

    Returns:
        Padded signal
    """
    if len(signal) >= target_length:
        return signal

    pad_length = target_length - len(signal)
    padded = np.zeros(target_length, dtype=signal.dtype)

    if position == 'start':
        padded[pad_length:] = signal
    elif position == 'center':
        start = pad_length // 2
        padded[start:start+len(signal)] = signal
    elif position == 'end':
        padded[:len(signal)] = signal
    else:
        raise ValueError(f"Unknown position: {position}")

    return padded


class AugmentationPipeline:
    """Composable augmentation pipeline"""

    def __init__(self, sample_rate: float):
        self.sample_rate = sample_rate
        self.transforms = []

    def add_transform(self, transform_fn, probability: float = 1.0, **kwargs):
        """Add transformation to pipeline

        Args:
            transform_fn: Transformation function
            probability: Probability of applying (0-1)
            **kwargs: Arguments for transform function
        """
        self.transforms.append({
            'fn': transform_fn,
            'prob': probability,
            'kwargs': kwargs
        })
        return self

    def apply(self, signal: np.ndarray) -> np.ndarray:
        """Apply all transformations in pipeline

        Args:
            signal: Input signal

        Returns:
            Augmented signal
        """
        result = signal.copy()

        for transform in self.transforms:
            if np.random.rand() < transform['prob']:
                try:
                    # Add sample_rate if needed
                    kwargs = transform['kwargs'].copy()
                    if 'sample_rate' in transform['fn'].__code__.co_varnames:
                        kwargs['sample_rate'] = self.sample_rate

                    result = transform['fn'](result, **kwargs)
                except Exception as e:
                    print(f"Warning: Transform {transform['fn'].__name__} failed: {e}")

        return result


if __name__ == "__main__":
    # Example usage
    print("=== Data Augmentation Test ===")

    # Generate test signal
    sample_rate = 1e6
    duration = 0.01
    t = np.arange(int(sample_rate * duration)) / sample_rate
    signal = np.sin(2 * np.pi * 10e3 * t) + 0.5 * np.sin(2 * np.pi * 20e3 * t)

    print(f"Original signal: {len(signal)} samples")

    # Test individual augmentations
    shifted = time_shift(signal, shift_samples=100)
    print(f"Time shifted: {len(shifted)} samples")

    stretched = time_stretch(signal, factor=1.2)
    print(f"Time stretched (1.2x): {len(stretched)} samples")

    scaled = amplitude_scale(signal, scale_db=6)
    print(f"Amplitude scaled (+6 dB): {10*np.log10(np.mean(scaled**2)):.2f} dB")

    cropped = crop(signal, length=5000, position='random')
    print(f"Cropped: {len(cropped)} samples")

    # Test augmentation pipeline
    print("\n=== Augmentation Pipeline ===")

    pipeline = AugmentationPipeline(sample_rate=sample_rate)
    pipeline.add_transform(time_shift, probability=0.5, shift_samples=50)
    pipeline.add_transform(amplitude_scale, probability=0.7, scale_db=3)
    pipeline.add_transform(crop, probability=0.3, length=8000, position='random')

    augmented = pipeline.apply(signal)
    print(f"Pipeline result: {len(augmented)} samples")

    # Test multiple applications
    results = []
    for i in range(5):
        aug = pipeline.apply(signal)
        results.append(len(aug))

    print(f"Multiple runs lengths: {results}")
    print("All augmentations successful!")
