# Flipper Zero ML-Enhanced Signal Processing

Comprehensive synthetic data generation framework for training machine learning models to enhance Flipper Zero's RF signal analysis capabilities.

## Overview

This project provides production-ready signal generators for all Flipper Zero protocols:

- **Sub-GHz** (OOK, ASK, FSK, GFSK) - 315/433/868/915 MHz
- **RFID** (EM4100, HID Prox) - 125 kHz
- **NFC** (ISO14443A, Mifare) - 13.56 MHz
- **Infrared** (NEC, RC5, RC6, Samsung, SIRC) - 36-56 kHz carriers
- **iButton** (DS1990A 1-Wire) - Dallas Semiconductor protocol

Each generator produces both raw IQ/signal data for ML training and Flipper-compatible file formats (.sub, .rfid, .nfc, .ir, .ibtn).

## Features

✅ **Complete Protocol Coverage** - All major Flipper Zero signal types
✅ **Realistic Channel Impairments** - AWGN, multipath fading, frequency offset, phase noise
✅ **Comprehensive Augmentation** - Time/frequency domain transformations
✅ **Flipper Format Export** - Direct integration with Flipper Zero
✅ **Scalable Dataset Generation** - HDF5/NPZ output for large datasets
✅ **Configurable Pipeline** - YAML-based configuration

## Quick Start

### Installation

```bash
# Clone repository
git clone <repo-url>
cd flipper-octopussy

# Install dependencies
pip install -r requirements.txt
```

### Generate Test Signals

```bash
# Test all generators
python examples/test_generators.py

# Generate small dataset
python examples/generate_dataset.py \
    --config configs/dataset_config.yaml \
    --output data/synthetic/ \
    --protocols subghz rfid \
    --n-samples 1000
```

### Generate Full Training Dataset

```bash
python examples/generate_dataset.py \
    --config configs/dataset_config.yaml \
    --output data/synthetic/ \
    --protocols all
```

This will generate datasets according to `configs/dataset_config.yaml` (default: 50K Sub-GHz, 20K RFID, 15K NFC, 25K IR, 10K iButton).

## Project Structure

```
flipper-octopussy/
├── generators/
│   ├── __init__.py
│   ├── subghz_generator.py        # Sub-GHz (OOK/FSK/ASK/GFSK)
│   ├── rfid_generator.py          # RFID (EM4100, HID)
│   ├── nfc_generator.py           # NFC (ISO14443A)
│   ├── infrared_generator.py      # IR (NEC, RC5, Samsung, SIRC)
│   ├── ibutton_generator.py       # iButton (1-Wire)
│   ├── noise.py                   # Channel impairments
│   ├── augmentation.py            # Data augmentation
│   └── flipper_data_generator.py  # Unified framework
├── configs/
│   └── dataset_config.yaml        # Generation configuration
├── examples/
│   ├── test_generators.py         # Test individual generators
│   └── generate_dataset.py        # Full dataset generation
├── data/                          # Output directory
│   ├── raw/                       # Real Flipper captures
│   ├── synthetic/                 # Generated datasets
│   └── processed/                 # Processed features
├── requirements.txt
└── README.md
```

## Usage Examples

### Individual Protocol Generators

#### Sub-GHz (OOK)

```python
from generators import SubGhzGenerator, SubGhzConfig

config = SubGhzConfig(
    frequency=433.92e6,
    modulation='ook',
    bit_rate=2000
)

generator = SubGhzGenerator(config)
result = generator.generate_signal(bitstream_length=64, pattern='preamble')

# Access signal data
signal = result['signal']  # Complex IQ samples
bitstream = result['bitstream']  # Original bits

# Export to Flipper format
flipper_file = generator.to_flipper_sub_raw(result['bitstream'])
```

#### RFID (EM4100)

```python
from generators import RFIDGenerator, RFIDConfig

config = RFIDConfig(protocol='em4100')
generator = RFIDGenerator(config)

result = generator.generate_signal()  # Random card ID
# Or specify ID:
result = generator.generate_signal(card_id='DEADBEEF01')

# Export to Flipper format
flipper_file = generator.to_flipper_rfid(result['card_id'])
```

#### NFC (ISO14443A)

```python
from generators import NFCGenerator, NFCConfig

generator = NFCGenerator()
uid = generator.generate_uid(4)  # 4-byte UID

result = generator.generate_signal(uid=uid, command='anticoll')

# Export to Flipper format
flipper_file = generator.to_flipper_nfc(uid, "Mifare Classic")
```

#### Infrared (NEC)

```python
from generators import InfraredGenerator, IRConfig

config = IRConfig(protocol='nec', carrier_freq=38000)
generator = InfraredGenerator(config)

result = generator.generate_signal(address=0x40, command=0x1A)

# Export to Flipper format
flipper_file = generator.to_flipper_ir(0x40, 0x1A, name="TV_Power")
```

#### iButton (DS1990A)

```python
from generators import iButtonGenerator

generator = iButtonGenerator()
rom_code = generator.generate_rom_code(family_code=0x01)

result = generator.generate_signal(rom_code, command='read_rom')

# Export to Flipper format
flipper_file = generator.to_flipper_ibtn(rom_code, name="MyKey")
```

### Adding Channel Impairments

```python
from generators.noise import ChannelSimulator

# Initialize channel simulator
channel = ChannelSimulator(sample_rate=1e6, carrier_freq=433.92e6)

# Apply multiple impairments
impaired_signal = channel.apply(
    clean_signal,
    snr_db=10,  # 10 dB SNR
    multipath={'n_paths': 3, 'max_delay': 10, 'type': 'rayleigh'},
    freq_offset_ppm=15,
    phase_noise_deg=3.0,
    dc_offset=0.05
)
```

### Data Augmentation

```python
from generators.augmentation import AugmentationPipeline, time_shift, amplitude_scale

# Create pipeline
pipeline = AugmentationPipeline(sample_rate=1e6)
pipeline.add_transform(time_shift, probability=0.7, shift_samples=50)
pipeline.add_transform(amplitude_scale, probability=0.8, scale_db=3)

# Apply to signal
augmented = pipeline.apply(signal)
```

### Full Dataset Generation

```python
from generators import FlipperDataGenerator

config = {
    'subghz': {
        'enabled': True,
        'modulations': ['ook', 'fsk'],
        'frequencies': [433.92e6, 868e6],
    },
    'augmentation': {
        'probability': 0.8,
        'time_shift': [-50, 50],
        'amplitude_scale': [-6, 6],
    },
    'impairments': {
        'snr_range': [-10, 30],
        'multipath_prob': 0.3,
    }
}

generator = FlipperDataGenerator(config)

# Generate dataset
dataset = generator.generate_dataset(
    protocol_type='subghz',
    n_samples=10000,
    apply_augmentation=True,
    apply_impairments=True
)

# Save to disk
generator.save_dataset(dataset, 'output.h5', format='hdf5')
```

## Configuration

Edit `configs/dataset_config.yaml` to customize:

- **Protocols**: Enable/disable specific protocols
- **Parameters**: Frequencies, modulations, bit rates
- **Augmentation**: Types and ranges of augmentations
- **Impairments**: SNR ranges, multipath, frequency offsets
- **Output**: Format (HDF5/NPZ/NPY), directory

## Dataset Output Format

### HDF5 Structure

```
dataset.h5
├── signals/
│   ├── sample_0 (complex or real array)
│   ├── sample_1
│   └── ...
├── labels/
│   ├── sample_0 (string: "subghz_ook", "rfid_em4100", etc.)
│   └── ...
└── metadata/
    ├── sample_0/
    │   ├── duration (float)
    │   ├── frequency (float)
    │   ├── modulation (string)
    │   └── impairments/ (dict)
    └── ...
```

## Performance

**Generation Speed** (approximate):
- Sub-GHz: ~200 samples/second
- RFID: ~150 samples/second
- NFC: ~100 samples/second
- Infrared: ~180 samples/second
- iButton: ~120 samples/second

**Storage**:
- HDF5 with gzip compression: ~10-50 KB per sample (depends on signal length)
- 100K samples: ~1-5 GB

## Next Steps

This synthetic data generation framework serves as the foundation for:

1. **Model Training**: Train BitNet/RWKV models on generated datasets
2. **Deployment**: Export to ONNX for ESP32/Raspberry Pi inference
3. **Integration**: Real-time classification on Flipper Zero captures
4. **Validation**: Test on real-world Flipper captures

See `convo.md` for complete ML architecture details and deployment strategies.

## Contributing

Contributions welcome! Areas for improvement:

- Additional protocols (Bluetooth, WiFi, LoRa)
- More sophisticated channel models
- Protocol-specific augmentations
- Performance optimizations

## License

MIT License - see LICENSE file

## References

- [Flipper Zero Documentation](https://docs.flipper.net/)
- BitNet: Scaling 1-bit Transformers for Large Language Models
- RWKV: Reinventing RNNs for the Transformer Era
- RadioML 2016.10 / 2018.01A Datasets

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{flipper_octopussy_2025,
  title={Flipper Zero ML-Enhanced Signal Processing Framework},
  author={},
  year={2025},
  url={https://github.com/...}
}
```
