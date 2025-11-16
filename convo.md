# Comprehensive Guide: Enhancing Flipper Zero with BitNet+RL and RWKV for Advanced Signal Processing

**A complete technical framework for ML-enhanced RF protocol analysis**

## Critical findings

Machine learning enhancement of Flipper Zero requires **hybrid architecture** due to hardware constraints. The Flipper Zero's STM32WB55 MCU (256KB RAM, 64MHz) cannot directly run modern neural networks—even heavily quantized BitNet models require 100MB+ memory. The practical solution combines Flipper Zero for signal capture with external processing on companion devices (ESP32, Raspberry Pi, or smartphones) running optimized BitNet 1.58b or RWKV models. BitNet offers dramatic advantages: **3.55x memory reduction and 2.71x speedup** versus FP16 at scale, making real-time RF classification viable on sub-$10 hardware. RWKV excels at protocol sequence modeling with **150x faster inference** than Transformers on ARM processors, but smallest deployable models require 400MB+ (INT8 quantized), necessitating smartphone or Raspberry Pi deployment.

## Understanding Flipper Zero's RF capabilities

The Flipper Zero operates as a multi-protocol RF analysis platform built around four core subsystems. The **Sub-GHz module** uses Texas Instruments' CC1101 transceiver covering 300-348, 387-464, and 779-928 MHz bands with support for ASK/OOK, 2-FSK, 4-FSK, GFSK, and MSK modulations at data rates up to 600 kbps. Common protocols include Princeton (PT2262-style OOK with 390μs timing), KeeLoq rolling codes (66-bit encrypted transmissions), and numerous proprietary remotes. The CC1101 achieves -116 dBm sensitivity with programmable output power up to +12 dBm.

**RFID capabilities** span two frequency ranges. Low-frequency (125 kHz) uses software-defined radio techniques for EM4100/EM4102 (64-bit Manchester-encoded IDs), HID Prox (FSK-modulated 26-bit Wiegand), and Indala formats. High-frequency (13.56 MHz) employs ST's ST25R3916 NFC controller supporting ISO14443A/B (Mifare Classic with Crypto-1, Mifare Ultralight, DESFire with AES-128), ISO15693 vicinity cards, and FeliCa. ISO14443A uses 100% ASK modulation with Modified Miller encoding at 106 kbps baseband, while tags respond via 847.5 kHz load modulation with Manchester encoding.

The **infrared subsystem** features a TSOP-75338 receiver optimized for 38 kHz ± 5% carriers and three 940nm transmit LEDs capable of 300mW total output with programmable carriers from DC to 2 MHz. Major protocol support includes NEC (9ms+4.5ms leader, PWM data), RC5/RC6 (Manchester/bi-phase at 36 kHz), SIRC (Sony's 40 kHz PPM), Samsung, and Kaseikyo variants. Timing precision reaches microsecond-level accuracy for capturing and replaying complex remotes.

**iButton functionality** implements Dallas Semiconductor's 1-Wire protocol for DS1990A and compatible devices. The protocol demands precise timing: 480μs minimum reset pulses, 60-240μs presence detection, and 60-120μs bit periods with write-1 requiring only 1-15μs low time versus 60-120μs for write-0. The 64-bit ROM structure includes 8-bit family code, 48-bit unique serial, and 8-bit CRC using polynomial X^8 + X^5 + X^4 + 1.

## BitNet architecture for extreme efficiency

BitNet 1.58b represents a breakthrough in neural network quantization, constraining weights to ternary values {-1, 0, +1} while maintaining 8-bit integer activations. This **1.58 bits per parameter** encoding—versus 16 bits for FP16—delivers 10.1x compression with minimal accuracy loss above 3B parameter thresholds. The quantization formula W_quant = RoundClip(W × γ / mean(|W|), -1, +1) uses absmean scaling for stable training.

Memory advantages scale dramatically: a 3B parameter BitNet model requires **2.22 GB versus 7.89 GB for FP16** (3.55x reduction), while 700M models compress to 800MB from 2.08GB. Inference speed improvements reach **2.71x on ARM and up to 6.17x on x86** processors due to elimination of floating-point operations—matrix multiplication reduces to integer addition only. Energy consumption drops 71.4x for matrix operations, with 55-83% total energy reduction depending on platform.

The architecture employs **RMSNorm** (not LayerNorm), SwiGLU or ReLU² activations, Rotary Position Embeddings, and eliminates all bias terms. This design enables bitnet.cpp implementations achieving 1.37-5.07x ARM speedups and proves particularly effective for resource-constrained inference.

### Reinforcement learning integration for adaptive signal processing

While supervised learning dominates RF classification (90-99% accuracy on RadioML datasets), reinforcement learning offers value for **adaptive spectrum management and dynamic parameter selection**. DQN variants achieve 96.34% interference avoidance in TV Whitespace scenarios with 1-3ms decision latency. PPO (Proximal Policy Optimization) excels at resource allocation with more stable training than TRPO and better hyperparameter robustness.

For Flipper Zero applications, RL enables adaptive feature selection (which frequency bands/time windows to analyze), protocol identification via sequential decision-making, and jamming detection with reward maximization. A practical reward structure balances R(t) = α·accuracy - β·energy - γ·latency + δ·novelty, where α=1.0, β=0.1, γ=0.05, δ=0.2 encourages accurate, efficient, responsive classification while exploring unknown signals.

The state space includes spectrogram features (128×128 STFT), RSSI, classification confidence history, and FFT frequency domain features. Actions select frequency ranges (300-928 MHz), demodulation parameters (bandwidth, deviation), sampling windows, or model selection for ensembles.

**Critical limitation**: Pure RL approaches for signal classification remain uncommon versus supervised CNNs. Recommended strategy: **supervised pre-training followed by optional RL fine-tuning** for specific adaptive tasks. Train a BitNet classifier to 85-90% baseline accuracy, then apply PPO for field adaptation if needed.

### Autoencoder architectures for denoising and compression

BitNet-quantized convolutional denoising autoencoders (CDAE) excel at RF signal enhancement. A typical architecture progresses: Input(1024×2 IQ) → Conv1D(32,k=3) → ReLU² → MaxPool(2) → Conv1D(16,k=3) → ReLU² → MaxPool(2) → Dense(128) for encoding, with transposed convolutions for decoding. Replacing Dense layers with BitLinear (ternary weights), adding RMSNorm between layers, and using 8-bit activations reduces memory 3-5x while maintaining performance.

ECG studies demonstrate 64:1 compression with PSNR >15.61 dB, directly applicable to RF signals. Denoising achieves **10-15 dB SNR improvement** for white noise and 8-12 dB for pink noise with ~6ms latency on ARM Cortex-M4 @168MHz. Latent space dimensions of 64-128 capture protocol features (modulation type, baud rate, frequency offset), enabling K-means clustering for protocol families and Mahalanobis distance anomaly detection for unknown signals.

### Practical deployment constraints

**Flipper Zero native execution** faces severe limitations: 256KB SRAM and 64MHz clock permit only 500KB-2MB models (3-12M parameters) with 8-12 layers for real-time operation. Realistic BitNet models would achieve 20-100ms inference using 128-200KB RAM, but with restricted capabilities.

**ESP32-S3 co-processor** (recommended) provides dual-core Xtensa LX7 @240MHz, 512KB SRAM + 8MB PSRAM, enabling 10-30MB BitNet models (60-190M parameters) with 20-30 layers. This configuration achieves 10-30ms inference at ~100mW power consumption, processing 20+ classifications/second. Interface via UART @2Mbps or SPI @10Mbps with <2ms transfer latency.

Model performance benchmarks for modulation classification show BitNet-CNN achieving 90-92% accuracy with 50K parameters and 8-12ms inference on Cortex-M4, outperforming larger ResNet-8 (92.6%, 80K params, 15ms) in efficiency while maintaining competitive accuracy.

## RWKV architecture for sequence modeling

RWKV (Receptance Weighted Key Value) combines Transformer-style parallelizable training with RNN-efficient O(T) time and **O(1) space complexity** for inference—ideal for streaming RF protocol analysis. Unlike Transformers with O(T²) attention and growing KV-cache, RWKV maintains constant memory regardless of sequence length, enabling processing of arbitrarily long captures.

Architecture evolution spans RWKV-4 (2023), RWKV-5, RWKV-6 (2024), and current RWKV-7 (2025). The core mechanism uses receptance-weighted key-value attention with linear complexity. Performance advantages are dramatic: **RWKV 7B achieves 16.39 tokens/s on ARM Cortex-A76 versus Llama-7B's 0.11 tokens/s (150x faster)**, primarily due to matrix-vector operations instead of matrix-matrix multiplication and elimination of KV-cache memory overhead.

### Memory requirements and quantization

Smallest viable RWKV models require substantial memory even with aggressive quantization:

- **0.1B model**: 400MB (FP16), 200MB (INT8), 100MB (INT4)
- **0.4B model**: 1GB (FP16), 500MB (INT8), 250MB (INT4)
- **1.5B model**: 4GB (FP16), 2GB (INT8), 1GB (INT4)

RWKV-Lite compression techniques (SVD, sparsity predictors, hierarchical heads) achieve additional 3.4-5x reduction, potentially bringing 0.4B INT8 models to **50-100MB**, but this remains **400x larger** than Flipper Zero's 256KB RAM.

Fine-tuning strategies include **LoRA (Low-Rank Adaptation)** requiring only 0.16-0.5% parameter updates with 5.7GB GPU for 0.4B models, and **State Tuning** (RWKV-specific) which tunes only initial state for extreme efficiency. Protocol-aware tokenization vocabularies (256-4096 tokens) enable direct RF signal processing after replacing text embedding layers.

### Deployment architecture for RWKV

Direct Flipper Zero deployment is impossible due to 400x memory gap. Recommended tiered architecture:

**Tier 1 - Flipper Zero (STM32WB55)**: RF capture (433/868/915 MHz), basic filtering, feature extraction, buffering, Bluetooth/USB streaming to companion device.

**Tier 2 - Companion Device (Smartphone/RPi)**: RWKV inference (0.4-1.5B INT8), real-time pattern recognition, anomaly detection, local caching. Smartphones achieve 20-30 tokens/s with 0.4B INT8 models (~500MB), providing 50-200ms latency per RF packet with 4-8 hour battery life.

**Tier 3 - Cloud Server (Optional)**: Large RWKV models (3-7B), deep analysis, reverse engineering, protocol learning.

**Raspberry Pi 5** deployment handles RWKV 1.5B INT8 at 4-6 tokens/s, supporting 4-6 concurrent RF streams at 5-15W continuous power—ideal for permanent monitoring installations.

### Applications to RF protocol modeling

RWKV's streaming capability naturally fits RF applications: protocol pattern recognition from raw captures, temporal dependency modeling (short/medium/long-term signal patterns), sequence generation for protocol fuzzing, and perplexity-based anomaly detection for protocol violations. The linear complexity prevents memory growth during long captures, unlike Transformers which accumulate KV-cache indefinitely.

Limitations include weaker look-back ability versus full attention, more critical prompt engineering requirements, custom CUDA kernels complicating deployment, and domain mismatch between text pre-training and RF signals requiring extensive fine-tuning. For success, target **protocol recognition accuracy >75%, inference latency <500ms per packet**, memory footprint <1GB on companion device, and battery life >4 hours continuous use.

## Datasets for training and evaluation

### Existing academic datasets

**RadioML 2016.10** contains 220,000 signals across 11 modulation types (8PSK, WBFM, AM-DSB, QPSK, etc.) with SNR ranging -20dB to +18dB in 2dB steps. Each modulation-SNR combination includes 1,000 samples of 128 IQ samples each, with realistic impairments: multipath fading and local oscillator drift. Access via IEEE DataPort (doi: 10.21227/wz93-h307) or Kaggle.

**RadioML 2018.01A** expands to 2.5M+ signals with 24 digital/analog modulation types across -20dB to +30dB SNR (26 levels). Each SNR level contains 4,096 frames of 1024 IQ samples, providing comprehensive training data for deep learning classifiers.

**TorchSig/Sig53** offers 53 modulation types (ASK, PAM, PSK, QAM, FSK, OFDM) with wideband scenarios and built-in augmentation pipeline. Open-source availability via https://github.com/TorchSIG/torchsig enables immediate experimentation.

### Flipper Zero community resources

**FlipperZero-Subghz-DB** (Zero-Sploit/FlipperZero-Subghz-DB) aggregates 13,717 .sub files across 721 folders covering 315/433/868/915 MHz captures with ASK, OOK, and FSK modulations—real-world protocol examples from garage doors, remotes, and sensors.

**Flipper-IRDB** (Lucaslhm/Flipper-IRDB) compiles infrared remote signals for 50+ protocols including NEC, RC5, Samsung, Sony variants. These files provide ground truth for IR classification tasks.

Additional community repositories (ADolbyB/flipper-zero-files, apertureless/flipper-de) offer curated multi-protocol collections with European 868 MHz emphasis and Python generation scripts for custom datasets.

## Synthetic data generation framework

### Sub-GHz signal synthesis

OOK/ASK generation for Flipper .sub format:

```python
def generate_ook_flipper(bitstream, freq=433.92e6, pulse_us=333):
    """Generate Flipper .sub file for OOK modulation"""
    output = f"""Filetype: Flipper SubGhz RAW File
Version: 1
Frequency: {int(freq)}
Preset: FuriHalSubGhzPresetOok650Async
Protocol: RAW
RAW_Data: """
    
    for bit in bitstream:
        if bit == '1':
            output += f"{pulse_us} -{pulse_us} "
        else:
            output += f"{pulse_us//3} -{pulse_us*2} "
    
    return output
```

GNU Radio FSK generation enables complex modulations:

```python
from gnuradio import gr, blocks, digital

class FSKGenerator(gr.top_block):
    def __init__(self):
        gr.top_block.__init__(self)
        self.src = blocks.vector_source_b([0,1,0,1], True)
        self.mod = digital.gfsk_mod(samples_per_symbol=4, bt=0.35)
        self.sink = blocks.file_sink(gr.sizeof_gr_complex, "fsk.dat")
        self.connect(self.src, self.mod, self.sink)
```

### RFID/NFC signal generation

EM4100 (125 kHz) Manchester encoding with parity:

```python
def generate_em4100(card_id_hex, sample_rate=125000):
    """Generate EM4100 signal with Manchester encoding"""
    # Header: 9 ones
    header = [1] * 9
    
    # Convert ID to bits (40 bits from 10 hex chars)
    data_bits = [int(b) for b in bin(int(card_id_hex, 16))[2:].zfill(40)]
    
    # Calculate row/column parity (even parity)
    parity_bits = []
    for i in range(10):
        row = data_bits[i*4:(i+1)*4]
        parity_bits.append(sum(row) % 2)
    for i in range(4):
        col = [data_bits[j*4+i] for j in range(10)]
        parity_bits.append(sum(col) % 2)
    
    # Stop bits
    stop_bits = [0] * 4
    
    # Combine all bits
    all_bits = header + data_bits + parity_bits + stop_bits
    
    # Manchester encode: 0→01, 1→10
    manchester = []
    for bit in all_bits:
        manchester.extend([1-bit, bit])
    
    # Generate 125 kHz carrier modulated by Manchester
    bit_duration = 64 / 125000  # 64 RF cycles per bit
    samples_per_bit = int(bit_duration * sample_rate)
    signal = []
    
    for bit in manchester:
        if bit == 1:
            t = np.linspace(0, bit_duration/2, samples_per_bit//2)
            signal.extend(np.sin(2 * np.pi * 125000 * t))
        else:
            signal.extend([0] * (samples_per_bit//2))
    
    return np.array(signal)
```

### Infrared protocol synthesis

NEC protocol with 38 kHz carrier:

```python
def generate_nec_ir(address, command, sample_rate=1e6):
    """NEC IR protocol generator with timing specifications"""
    def pulse_train(duration_us, level):
        samples = int(duration_us * sample_rate / 1e6)
        if level:
            # 38 kHz carrier with 33% duty cycle
            t = np.arange(samples) / sample_rate
            return np.sin(2 * np.pi * 38000 * t)
        return np.zeros(samples)
    
    # Build NEC frame
    signal = []
    
    # Leading pulse: 9ms on, 4.5ms off
    signal.extend(pulse_train(9000, 1))
    signal.extend(pulse_train(4500, 0))
    
    # Construct 32-bit data: addr + ~addr + cmd + ~cmd
    frame = (address & 0xFF) | \
            ((~address & 0xFF) << 8) | \
            ((command & 0xFF) << 16) | \
            ((~command & 0xFF) << 24)
    
    # Encode 32 bits
    for i in range(32):
        bit = (frame >> i) & 1
        signal.extend(pulse_train(562.5, 1))
        if bit:
            signal.extend(pulse_train(1687.5, 0))
        else:
            signal.extend(pulse_train(562.5, 0))
    
    # Trailing pulse
    signal.extend(pulse_train(562.5, 1))
    
    return np.array(signal)
```

### Noise and channel impairments

AWGN injection with SNR control:

```python
def add_awgn(signal, snr_db):
    """Add Additive White Gaussian Noise at specified SNR"""
    signal_power = np.mean(np.abs(signal)**2)
    snr_linear = 10**(snr_db / 10.0)
    noise_power = signal_power / snr_linear
    
    if np.iscomplexobj(signal):
        noise = np.sqrt(noise_power/2) * \
                (np.random.randn(len(signal)) + 
                 1j*np.random.randn(len(signal)))
    else:
        noise = np.sqrt(noise_power) * np.random.randn(len(signal))
    
    return signal + noise
```

Multipath fading simulation:

```python
def add_multipath_fading(signal, n_paths=3, max_delay=10):
    """Rayleigh fading with multipath propagation"""
    output = np.zeros(len(signal) + max_delay, dtype=complex)
    
    for _ in range(n_paths):
        delay = np.random.randint(0, max_delay)
        attenuation = np.random.rayleigh(1.0)
        phase = np.random.uniform(0, 2*np.pi)
        
        path_signal = attenuation * signal * np.exp(1j*phase)
        output[delay:delay+len(signal)] += path_signal
    
    return output[:len(signal)]
```

Frequency offset and phase noise:

```python
def add_frequency_offset(signal, offset_hz, sample_rate):
    """Carrier frequency offset (Doppler, oscillator drift)"""
    t = np.arange(len(signal)) / sample_rate
    return signal * np.exp(1j * 2 * np.pi * offset_hz * t)

def add_phase_noise(signal, phase_std_deg=5):
    """Phase noise via random walk"""
    phase = np.cumsum(np.random.randn(len(signal))) * np.deg2rad(phase_std_deg)
    return signal * np.exp(1j * phase)
```

### Data augmentation techniques

Time-domain transformations:

```python
def time_stretch(signal, factor=1.1):
    """Stretch/compress time axis via interpolation"""
    from scipy.interpolate import interp1d
    x_old = np.arange(len(signal))
    x_new = np.linspace(0, len(signal)-1, int(len(signal)/factor))
    f = interp1d(x_old, signal, kind='cubic')
    return f(x_new)

def amplitude_scale(signal, scale_db):
    """Scale signal amplitude in dB"""
    scale_linear = 10**(scale_db / 20.0)
    return signal * scale_linear
```

Protocol-specific augmentation:

```python
def add_timing_jitter(pulse_sequence, jitter_percent=5):
    """Add timing jitter to pulse trains for IR/SubGHz"""
    jittered = []
    for duration, level in pulse_sequence:
        jitter = duration * (np.random.rand() - 0.5) * jitter_percent / 100
        jittered.append((duration + jitter, level))
    return jittered
```

## Unified data generation framework

Modular architecture for scalable dataset creation:

```python
class FlipperDataGenerator:
    """Unified framework for Flipper Zero training data generation"""
    
    def __init__(self, config):
        self.config = config
        self.protocols = {
            'subghz': SubGhzGenerator(),
            'rfid': RFIDGenerator(),
            'nfc': NFCGenerator(),
            'infrared': InfraredGenerator(),
            'ibutton': iButtonGenerator()
        }
    
    def generate_dataset(self, protocol_type, n_samples, **kwargs):
        """Generate dataset for specific protocol with augmentation"""
        generator = self.protocols[protocol_type]
        dataset = []
        
        for i in range(n_samples):
            # Generate clean signal
            signal = generator.generate_signal(**kwargs)
            
            # Apply augmentations
            signal = self.apply_augmentations(signal)
            
            # Add noise/impairments
            signal = self.add_impairments(signal)
            
            # Extract features or save
            dataset.append({
                'signal': signal,
                'label': kwargs.get('label'),
                'metadata': self.get_metadata(signal, **kwargs)
            })
        
        return dataset
    
    def apply_augmentations(self, signal):
        """Apply random augmentations from configured pool"""
        augmentations = [
            lambda s: time_shift(s, np.random.randint(-10, 10)),
            lambda s: amplitude_scale(s, np.random.uniform(-3, 3)),
            lambda s: add_frequency_offset(s, np.random.uniform(-1000, 1000), 1e6)
        ]
        
        for aug in augmentations:
            if np.random.rand() < self.config['aug_probability']:
                signal = aug(signal)
        
        return signal
    
    def add_impairments(self, signal):
        """Add realistic channel impairments"""
        # AWGN
        snr = np.random.uniform(self.config['snr_range'][0], 
                                self.config['snr_range'][1])
        signal = add_awgn(signal, snr)
        
        # Multipath fading
        if np.random.rand() < 0.3:
            signal = add_multipath_fading(signal)
        
        # Frequency offset
        offset = np.random.uniform(-5000, 5000)
        signal = add_frequency_offset(signal, offset, 1e6)
        
        return signal
```

Configuration example (YAML):

```yaml
dataset:
  name: "flipper_subghz_v1"
  output_dir: "./datasets/"
  format: "hdf5"

protocols:
  subghz:
    enabled: true
    modulations: ["ook", "fsk", "ask"]
    frequencies: [315e6, 433.92e6, 868e6, 915e6]
    samples_per_signal: 10000
    n_signals: 50000
    
  rfid:
    enabled: true
    protocols: ["em4100", "hid", "indala"]
    frequencies: [125e3, 134e3]
    n_signals: 20000

augmentation:
  probability: 0.8
  time_shift: [-50, 50]
  amplitude_scale: [-6, 6]
  frequency_warp: [0.95, 1.05]
  
impairments:
  snr_range: [-10, 30]
  multipath_prob: 0.3
  frequency_offset: [-10000, 10000]
  phase_noise_std: 5
```

Usage example:

```python
# Load configuration
import yaml
with open('dataset_config.yaml') as f:
    config = yaml.safe_load(f)

# Initialize generator
generator = FlipperDataGenerator(config)

# Generate Sub-GHz dataset
subghz_data = generator.generate_dataset(
    protocol_type='subghz',
    n_samples=50000,
    modulation='ook',
    frequency=433.92e6,
    bitstream_length=100
)

# Save to disk
generator.save_dataset(subghz_data, 'subghz_dataset.h5')
```

### Python libraries ecosystem

**Core libraries**:
- **GNU Radio**: SDR signal processing framework, flow graph design, comprehensive modulation blocks
- **SciPy/NumPy**: Fundamental signal processing (FFT, filtering, interpolation)
- **scikit-rf**: RF/microwave engineering, S-parameters, network analysis
- **liquid-dsp**: High-performance DSP library (C with Python wrappers), used by Intel RF Generator

**RF-specific tools**:
- **TorchSig**: Signal generation with built-in augmentation pipeline
- **setigen**: Signal injection framework originally for SETI
- **irgen**: Infrared protocol generation library

**Flipper-specific**:
- **evilpete/flipper_toolbox**: Python scripts for .sub/.nfc/.ir file generation and manipulation
- **flipper-raw-rfid**: RFID signal processing and conversion
- **Intel RF Data Generator**: JSON-configured synthetic dataset creation using liquid-dsp

Installation quickstart:

```bash
pip install numpy scipy matplotlib scikit-rf
pip install gnuradio  # Or: conda install gnuradio
pip install irgen ndeflib

# Clone community tools
git clone https://github.com/evilpete/flipper_toolbox.git
git clone https://github.com/IntelLabs/Synthetic-Radio-Frequency-Data-Generator.git

# Install liquid-dsp
git clone https://github.com/jgaeddert/liquid-dsp.git
cd liquid-dsp && ./bootstrap.sh && ./configure && make && sudo make install
```

## Integration and deployment architecture

### Communication with Flipper Zero

**flipper-rpc (Rust)** provides ergonomic RPC communication over serial:

```rust
use flipper_rpc::*;
let ports = list_flipper_ports()?;
let mut cli = SerialRpcTransport::new(ports[0].port_name.clone())?;
let response = cli.send_and_receive(Request::SystemPlayAudiovisualAlert)?;
```

**PyFlipper (Python)** offers high-level API:

```python
from pyflipper import PyFlipper
flipper = PyFlipper(com="/dev/ttyACM0")  # or ws="ws://IP:1337"

# SubGHz operations
flipper.subghz.tx(frequency=433920000, data="DEADBEEF")

# Storage operations
files = flipper.storage.list("/ext/subghz")
```

Serial protocol operates at 115200 baud with CLI commands:

```bash
device_info
storage list /ext/subghz
subghz tx 433920000 DEADBEEF
ir tx NEC 0x40 0x1A
log info
```

### File format specifications

All Flipper files follow key-value plain text format with specific headers.

**Sub-GHz (.sub)** parsed format:

```
Filetype: Flipper SubGhz Key File
Version: 1
Frequency: 433920000
Preset: FuriHalSubGhzPresetOok650Async
Protocol: Princeton
Bit: 24
Key: 00 00 00 00 00 95 D5 D4
TE: 400
```

**Sub-GHz RAW** with timing arrays (positive=HIGH, negative=LOW, microseconds):

```
Filetype: Flipper SubGhz RAW File
Version: 1
Frequency: 433920000
Preset: FuriHalSubGhzPresetOok650Async
Protocol: RAW
RAW_Data: 29262 361 -68 2635 -66 24113 -134...
```

**NFC (.nfc)** Mifare Classic example:

```
Filetype: Flipper NFC device
Version: 4
Device type: Mifare Classic
UID: BA E2 7C 9D
ATQA: 00 02
SAK: 18
Mifare Classic type: 4K
Data format version: 2
Block 0: BA E2 7C 9D B9 18 02 00...
```

**Infrared (.ir)** supports parsed and RAW formats:

```
Filetype: IR signals file
Version: 1
name: Power
type: parsed
protocol: NECext
address: EE 87 00 00
command: 5D A0 00 00
```

### ESP32 co-processor integration

Pin mapping for serial communication:

```
ESP32 GPIO 28 (TX) → Flipper Pin 14 (RX)
ESP32 GPIO 27 (RX) → Flipper Pin 13 (TX)
ESP32 GND → Flipper Pin 18 (GND)
ESP32 3V3 → Flipper Pin 9 (3V3)
```

ESP32-S3 specifications ideal for ML:
- Dual-core Xtensa LX7 @240MHz
- 512KB SRAM + 8MB PSRAM (critical for model weights)
- 8-16MB Flash storage
- WiFi 802.11n, Bluetooth 5.0 BLE
- ~100mW inference power consumption

TensorFlow Lite Micro implementation:

```cpp
#include "tensorflow/lite/micro/micro_interpreter.h"

tflite::MicroInterpreter* interpreter;

void setup() {
    const tflite::Model* model = tflite::GetModel(g_model);
    static tflite::MicroMutableOpResolver<5> resolver;
    resolver.AddFullyConnected();
    resolver.AddRelu();
    // ... add ops
    
    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interpreter;
    interpreter->AllocateTensors();
}

void loop() {
    if (Serial.available()) {
        // Read IQ samples from Flipper
        read_samples(interpreter->input(0)->data.f, 128);
        
        // Run inference
        interpreter->Invoke();
        
        // Send prediction back to Flipper
        int prediction = argmax(interpreter->output(0)->data.f, 10);
        Serial.write(prediction);
    }
}
```

### Raspberry Pi deployment

FastAPI inference server with ONNX Runtime:

```python
from fastapi import FastAPI, WebSocket
import onnxruntime as ort
import asyncio

app = FastAPI()
session = ort.InferenceSession("model.onnx")

@app.websocket("/stream")
async def stream_inference(websocket: WebSocket):
    await websocket.accept()
    while True:
        # Receive signal data
        data = await websocket.receive_json()
        
        # Preprocess
        features = preprocess(data['signal'])
        
        # Inference
        result = session.run(None, {'input': features})[0]
        
        # Send result
        await websocket.send_json({
            'prediction': int(result.argmax()),
            'confidence': float(result.max())
        })

@app.post("/batch")
async def batch_inference(signals: list):
    features = np.array([preprocess(s) for s in signals])
    results = session.run(None, {'input': features})[0]
    return [{'pred': int(r.argmax()), 'conf': float(r.max())} 
            for r in results]
```

**Advantages**: Low cost ($35-75), full Linux stack, Docker support, GPIO for hardware interfacing, USB host for Flipper connection.

**Performance**: Raspberry Pi 5 handles BitNet 150-500K models at 10-30ms latency, RWKV 1.5B INT8 at 4-6 tokens/s, supporting 4-6 concurrent RF streams.

### Mobile deployment

**Android via Termux**:

```bash
pkg update && pkg upgrade
pkg install python numpy scipy -y
pip install scikit-learn torch --no-build-isolation
pip install pyflipper onnxruntime
```

**Challenges**: Long compilation times (torch takes hours), CPU-only execution, memory constraints on mid-range devices.

**iOS**: Convert models to Core ML format for native execution:

```python
import coremltools as ct
model = ct.convert(torch_model, inputs=[ct.TensorType(shape=(1, 128))])
model.save("signal_classifier.mlmodel")
```

### ML inference frameworks comparison

**ONNX Runtime** (recommended):
- **Performance**: 5-10x faster than native PyTorch/TensorFlow
- **Portability**: Single model format runs on CPU, GPU, mobile, embedded
- **Conversion**: `torch.onnx.export(model, dummy_input, "model.onnx")`
- **Inference**: `session = ort.InferenceSession("model.onnx"); result = session.run(None, {input_name: data})[0]`

**TorchServe** (production PyTorch):
```bash
torch-model-archiver --model-name classifier \
    --model-file model.py --serialized-file model.pt
torchserve --start --models classifier=classifier.mar
```

**TensorFlow Serving** (high throughput):
```bash
docker run -p 8501:8501 \
    --mount type=bind,source=/models/signal_model,target=/models/signal_model \
    -e MODEL_NAME=signal_model tensorflow/serving
```

## Complete training pipeline

### PyTorch Lightning structure

Clean, boilerplate-free training:

```python
import pytorch_lightning as pl
import torch.nn as nn

class SignalClassifier(pl.LightningModule):
    def __init__(self, input_dim=128, num_classes=10):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        self.criterion = nn.CrossEntropyLoss()
    
    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        self.log('train_loss', loss)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        acc = (logits.argmax(1) == y).float().mean()
        self.log('val_loss', loss)
        self.log('val_acc', acc)
    
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)

# DataModule for clean data management
class FlipperDataModule(pl.LightningDataModule):
    def __init__(self, data_dir, batch_size=32):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
    
    def setup(self, stage):
        self.train_dataset = SubGhzDataset(f"{self.data_dir}/train")
        self.val_dataset = SubGhzDataset(f"{self.data_dir}/val")
    
    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)
    
    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size)

# Training
model = SignalClassifier(input_dim=128, num_classes=10)
data = FlipperDataModule("data/signals")
trainer = pl.Trainer(
    max_epochs=100,
    callbacks=[
        pl.callbacks.ModelCheckpoint(monitor='val_loss', save_top_k=3),
        pl.callbacks.EarlyStopping(monitor='val_loss', patience=10)
    ],
    logger=pl.loggers.TensorBoardLogger("logs/")
)
trainer.fit(model, data)

# Export to ONNX
dummy_input = torch.randn(1, 128)
torch.onnx.export(model, dummy_input, "signal_classifier.onnx")
```

### End-to-end system architecture

```
┌─────────────────┐     Serial/WiFi      ┌────────────────┐
│  Flipper Zero   │ ◄──────────────────► │   Gateway      │
│   (Capture)     │   UART 2Mbps/        │  (RPi/ESP32)   │
│   CC1101 RF     │   SPI 10Mbps         │  Preprocessing │
│   ST25R3916 NFC │                      │  Buffering     │
└─────────────────┘                      └────────┬───────┘
                                                  │
                                                  │ HTTP/gRPC/WebSocket
                                                  ▼
                                         ┌────────────────┐
                                         │  Inference     │
                                         │  Server        │
                                         │  ONNX Runtime  │
                                         │  BitNet/RWKV   │
                                         └────────┬───────┘
                                                  │
                                                  ▼
                                         ┌────────────────┐
                                         │ Post-Process   │
                                         │ Classification │
                                         │ Logging/Action │
                                         └────────────────┘
```

**Latency budget breakdown**:
- Signal capture: 1-10ms (CC1101 hardware)
- Transfer to gateway: 1-5ms (serial/SPI)
- Preprocessing: 2-5ms (FFT, normalization)
- Inference: 10-30ms (BitNet model)
- Post-processing: 1-2ms
- **Total: 15-52ms** (suitable for real-time classification)

### Real-time streaming strategy

Buffering for throughput optimization:

```python
from collections import deque

buffer = deque(maxlen=1000)

def capture_stream():
    flipper = PyFlipper(com="/dev/ttyACM0")
    
    while True:
        signal = flipper.subghz.rx(timeout=0.1)
        if signal:
            buffer.append(signal)
        
        if len(buffer) >= 100:
            # Batch processing for efficiency
            batch = np.array(list(buffer))
            predictions = model.predict(batch)
            process_predictions(predictions)
            buffer.clear()
```

## Implementation recommendations and best practices

### Tiered deployment strategy by use case

**Configuration A: Ultra-lightweight (Flipper native)**
- **Task**: 8-class modulation classification
- **Model**: 25K params BitNet (40KB), 4 layers
- **Input**: 64 IQ samples
- **Performance**: 20ms latency, 85-88% accuracy @SNR>0dB, 40mW power
- **Use case**: Basic on-device classification without external hardware

**Configuration B: Standard (ESP32 co-processor)**
- **Task**: 24-class modulation + protocol ID
- **Model**: 150K params BitNet (240KB), 8 BitLinear + 2 FP16 layers
- **Input**: 128 IQ samples
- **Performance**: 15ms latency, 92-94% accuracy, 80mW power
- **Use case**: Real-time field analysis with portable co-processor

**Configuration C: Advanced (Raspberry Pi 4/5)**
- **Task**: Denoising + 24-class classification
- **Model**: 500K params BitNet autoencoder+classifier (800KB)
- **Input**: 256 IQ samples
- **Performance**: 25ms latency (10ms denoise + 15ms classify), 94-96% accuracy post-denoise, 10-15dB SNR improvement
- **Use case**: Laboratory analysis, permanent installations, multi-stream processing

**Configuration D: Hybrid RWKV (Smartphone/RPi)**
- **Task**: Adaptive protocol sequence modeling
- **Model**: RWKV 0.4B INT8 (500MB)
- **Input**: Variable-length sequences
- **Performance**: 50-200ms per packet, 20-30 tokens/s, 75%+ protocol recognition, 4-8hr battery
- **Use case**: Complex protocol analysis, unknown protocol discovery, streaming capture analysis

### Critical success factors

**Data quality** determines performance ceiling:
- Mix synthetic (70-80%) with real captures (20-30%)
- Validate synthetic distributions match real signals
- Include edge cases: low SNR (-10 to 0dB), multipath, frequency drift
- Test on holdout hardware (different Flipper units, antennas)

**Model optimization** enables deployment:
- Apply quantization-aware training (QAT) for BitNet—essential for accuracy
- Use pruning conservatively (20-30% connections) to maintain performance
- Benchmark on target hardware early and often
- Profile memory usage—PSRAM vs SRAM allocation critical on ESP32

**System integration** requires careful engineering:
- Implement proper error handling for serial communication dropouts
- Add watchdog timers for inference timeout recovery
- Version models with metadata (training date, dataset, hyperparameters)
- Log confidence scores for active learning loop

**Performance monitoring** in production:
- Track inference latency percentiles (p50, p95, p99)
- Monitor accuracy on known test signals periodically
- Detect model drift via confidence score distributions
- Implement A/B testing infrastructure for model updates

### Development workflow

**Phase 1: Data preparation (2-3 weeks)**
1. Clone RadioML datasets and Flipper community captures
2. Implement synthetic data generators for all protocol types
3. Generate 50K+ training samples with augmentation
4. Validate synthetic data quality against real captures
5. Split data: 70% train, 15% validation, 15% test

**Phase 2: Model development (3-4 weeks)**
1. Train baseline supervised models (CNN, ResNet) for comparison
2. Implement BitNet architecture with QAT
3. Train BitNet models with various sizes (25K, 150K, 500K params)
4. Optimize hyperparameters via grid/random search
5. Export best models to ONNX with validation

**Phase 3: Deployment and integration (2-3 weeks)**
1. Test ONNX models on target hardware (ESP32, RPi)
2. Optimize inference latency via operator fusion, INT8 quantization
3. Implement Flipper communication layer (flipper-rpc or PyFlipper)
4. Build inference server with FastAPI/WebSocket
5. Test end-to-end pipeline with real Flipper Zero

**Phase 4: Validation and refinement (1-2 weeks)**
1. Field testing with diverse RF environments
2. Collect failure cases for retraining
3. Implement active learning for continuous improvement
4. Document performance characteristics and limitations
5. Create deployment guides and user documentation

### Repository structure for Claude Code

Complete project template:

```
flipper-ml-pipeline/
├── data/
│   ├── raw/                    # Original .sub, .nfc, .ir files
│   │   ├── subghz/
│   │   ├── rfid/
│   │   ├── nfc/
│   │   └── infrared/
│   ├── synthetic/              # Generated training data
│   └── processed/              # Extracted features (HDF5, numpy)
├── generators/
│   ├── __init__.py
│   ├── subghz_generator.py     # Sub-GHz signal synthesis
│   ├── rfid_generator.py       # RFID protocol generation
│   ├── nfc_generator.py        # NFC signal creation
│   ├── infrared_generator.py   # IR protocol synthesis
│   ├── ibutton_generator.py    # 1-Wire generation
│   ├── noise.py                # AWGN, multipath, impairments
│   └── augmentation.py         # Time/freq domain augmentation
├── models/
│   ├── train.py                # PyTorch Lightning training
│   ├── bitnet.py               # BitNet architecture definition
│   ├── rwkv_finetune.py        # RWKV fine-tuning scripts
│   ├── export_onnx.py          # ONNX conversion
│   └── configs/                # Model hyperparameter configs
│       ├── bitnet_small.yaml
│       ├── bitnet_standard.yaml
│       └── rwkv_0.4b.yaml
├── inference/
│   ├── server.py               # FastAPI inference server
│   ├── client.py               # Client library for Flipper
│   ├── batch_processor.py      # Offline batch processing
│   └── esp32/                  # ESP32 TFLite Micro code
│       ├── flipper_ml.ino
│       └── model.h             # Embedded model weights
├── flipper/
│   ├── serial_comm.py          # PyFlipper wrapper
│   ├── parsers.py              # File format parsers (.sub, .nfc, etc)
│   ├── capture.py              # Signal capture utilities
│   └── file_formats.py         # Format specifications
├── tests/
│   ├── test_generators.py      # Validate signal generation
│   ├── test_models.py          # Model unit tests
│   ├── test_parsers.py         # File format parsing tests
│   └── test_integration.py     # End-to-end pipeline tests
├── docker/
│   ├── Dockerfile.train        # Training environment
│   ├── Dockerfile.serve        # Inference server
│   └── docker-compose.yml      # Multi-container orchestration
├── configs/
│   ├── dataset_config.yaml     # Dataset generation parameters
│   └── training_config.yaml    # Training hyperparameters
├── notebooks/
│   ├── data_exploration.ipynb  # Dataset analysis
│   ├── model_analysis.ipynb    # Performance visualization
│   └── protocol_analysis.ipynb # RF protocol deep-dives
├── docs/
│   ├── PROTOCOL_SPECS.md       # Detailed protocol specifications
│   ├── DEPLOYMENT.md           # Deployment guides per platform
│   └── API.md                  # API documentation
├── requirements.txt            # Python dependencies
├── setup.py                    # Package installation
└── README.md                   # Project overview and quickstart
```

### Quickstart commands for Claude Code

```bash
# Setup environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Generate synthetic dataset
python -m generators.generate_all --config configs/dataset_config.yaml \
    --output data/synthetic/ --protocols all --n-samples 50000

# Train BitNet model
python -m models.train --config models/configs/bitnet_standard.yaml \
    --data data/synthetic/ --epochs 100 --gpus 1

# Export to ONNX
python -m models.export_onnx --checkpoint logs/best.ckpt \
    --output models/bitnet_classifier.onnx

# Start inference server
uvicorn inference.server:app --host 0.0.0.0 --port 8000

# Test with Flipper Zero
python -m inference.client --flipper /dev/ttyACM0 \
    --server http://localhost:8000 --protocol subghz --frequency 433.92e6
```

### Essential Python packages

Core dependencies (requirements.txt):

```
numpy>=1.24.0
scipy>=1.10.0
matplotlib>=3.7.0
scikit-learn>=1.2.0

# Deep learning
torch>=2.0.0
pytorch-lightning>=2.0.0
onnx>=1.14.0
onnxruntime>=1.15.0

# Signal processing
gnuradio>=3.10.0
scikit-rf>=0.28.0
liquid-dsp>=1.4.0  # Via system package manager

# Flipper integration
pyflipper>=0.1.0
pyserial>=3.5

# Web frameworks
fastapi>=0.100.0
uvicorn>=0.23.0
websockets>=11.0

# Utilities
pyyaml>=6.0
h5py>=3.8.0
tqdm>=4.65.0
tensorboard>=2.13.0
```

## Key risks and mitigation strategies

**Technical risks**:
1. **BitNet accuracy degradation at small scale**: BitNet optimized for 3B+ params; signal models typically 50K-500K. *Mitigation*: Extensive hyperparameter tuning, ensemble methods, hybrid BitNet+FP16 architectures
2. **Limited hardware support for ternary operations**: ARM Cortex-M lacks native ternary multiply. *Mitigation*: Use BitNetMCU-style optimizations (integer addition), or convert to INT8 via TFLite with acceptable 2x memory increase
3. **RWKV training complexity**: Requires GPU resources, careful prompt engineering, domain adaptation from text. *Mitigation*: Start with pre-trained models, use LoRA for efficient fine-tuning (0.5% params), leverage RWKV-PEFT framework
4. **Real-time constraints**: 64 MHz Flipper MCU may not sustain 50ms inference target. *Mitigation*: Mandatory ESP32 co-processor for production deployment, optimize critical path

**Data risks**:
1. **Limited labeled Flipper-specific data**: Community datasets incomplete for all protocols. *Mitigation*: Heavy reliance on synthetic generation with validation against real captures, active learning loop for continuous improvement
2. **Synthetic-real distribution mismatch**: Generated signals may not capture all real-world variations. *Mitigation*: Mix 70-80% synthetic with 20-30% real, validate on holdout hardware, include extreme edge cases
3. **Protocol diversity explosion**: RF protocols number in thousands. *Mitigation*: Focus on common protocols initially (top 50-100), transfer learning for rare protocols, community contribution pipeline

**Operational risks**:
1. **Power consumption**: Continuous ML inference drains Flipper's 2000mAh battery rapidly. *Mitigation*: Implement sleep modes, on-demand inference triggers, batch processing, power profiling
2. **Latency variability**: Serial communication, network requests introduce jitter. *Mitigation*: Local buffering, async processing, fallback to degraded operation modes
3. **Model updates in field**: Over-the-air updates challenging for embedded systems. *Mitigation*: SD card model storage, versioning system, rollback capability

## Conclusion and strategic roadmap

Enhancing Flipper Zero with machine learning requires **hybrid tiered architectures** that balance capabilities across the capture-processing-deployment chain. Direct on-device ML is severely constrained by hardware (256KB RAM, 64MHz CPU), making external processing via ESP32 ($3-5), Raspberry Pi ($35-75), or smartphones essential for practical applications.

**BitNet 1.58b quantization** emerges as the optimal balance between efficiency and accuracy for embedded RF classification, delivering 3-10× memory reduction, 5-20× energy savings, and 2-7× speedup versus FP16 while maintaining 90-95% accuracy on modulation classification tasks. Models in the 150K-500K parameter sweet spot achieve real-time performance (10-30ms latency) on ESP32-class hardware.

**RWKV architecture** excels at protocol sequence modeling with linear complexity and constant memory, achieving 150× faster inference than Transformers on ARM processors. However, even smallest viable models (0.4B INT8, ~500MB) exceed embedded constraints, requiring smartphone or Raspberry Pi deployment. The streaming capability perfectly suits continuous RF monitoring without memory growth.

**Synthetic data generation** proves essential given limited labeled Flipper captures. The comprehensive framework provided enables generation of millions of training samples across Sub-GHz (OOK/FSK/ASK), RFID/NFC (125kHz EM4100, 13.56MHz ISO14443), Infrared (NEC/RC5/Samsung protocols), and iButton (1-Wire) with realistic channel impairments (AWGN, multipath, frequency offset) and extensive augmentation.

**Integration via flipper-rpc or PyFlipper** provides robust serial communication at 115200 baud with RPC protocol support, enabling seamless data flow between Flipper Zero capture and external ML inference servers. File format specifications for .sub/.nfc/.rfid/.ir enable offline batch processing and dataset creation.

**Recommended implementation path**: Begin with BitNet 150K-500K parameter models trained on RadioML + synthetic Flipper data, deploy on ESP32-S3 co-processor via UART/SPI, achieve 92-94% classification accuracy at 15ms latency for real-time field analysis. For advanced protocol sequence modeling, deploy RWKV 0.4B INT8 on companion smartphone achieving 20-30 tokens/s for streaming capture analysis. Use ONNX Runtime for maximum portability across platforms, PyTorch Lightning for clean training workflows, and FastAPI for production inference servers.

**Critical success metrics**: Protocol recognition accuracy >90%, inference latency <50ms, power consumption <100mW, battery life >4 hours continuous use, support for >100 protocol types, monthly model updates via community contribution.

The convergence of extreme quantization (BitNet), efficient sequence modeling (RWKV), comprehensive synthetic data generation, and mature deployment frameworks makes ML-enhanced RF analysis practical on portable, low-cost hardware. This guide provides Claude Code with complete specifications, code templates, and implementation strategies to generate production-ready training datasets and deployment pipelines for Flipper Zero signal intelligence applications.
