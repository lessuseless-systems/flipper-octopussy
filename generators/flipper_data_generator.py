"""
Unified Flipper Data Generator Framework

Orchestrates all signal generators with augmentation and impairments
for comprehensive ML training dataset creation.
"""

import numpy as np
import h5py
from typing import Dict, List, Optional, Any
from pathlib import Path
from tqdm import tqdm

from .subghz_generator import SubGhzGenerator, SubGhzConfig
from .rfid_generator import RFIDGenerator, RFIDConfig
from .nfc_generator import NFCGenerator, NFCConfig
from .infrared_generator import InfraredGenerator, IRConfig
from .ibutton_generator import iButtonGenerator, iButtonConfig
from .noise import ChannelSimulator
from .augmentation import AugmentationPipeline


class FlipperDataGenerator:
    """Unified framework for Flipper Zero training data generation"""

    def __init__(self, config: Dict[str, Any]):
        """Initialize generator with configuration

        Args:
            config: Configuration dictionary with protocol settings
        """
        self.config = config
        self.generators = {}
        self._init_generators()

    def _init_generators(self):
        """Initialize protocol generators based on config"""

        # Sub-GHz generator
        if self.config.get('subghz', {}).get('enabled', False):
            self.generators['subghz'] = SubGhzGenerator()

        # RFID generator
        if self.config.get('rfid', {}).get('enabled', False):
            self.generators['rfid'] = RFIDGenerator()

        # NFC generator
        if self.config.get('nfc', {}).get('enabled', False):
            self.generators['nfc'] = NFCGenerator()

        # Infrared generator
        if self.config.get('infrared', {}).get('enabled', False):
            self.generators['infrared'] = InfraredGenerator()

        # iButton generator
        if self.config.get('ibutton', {}).get('enabled', False):
            self.generators['ibutton'] = iButtonGenerator()

    def generate_dataset(self, protocol_type: str, n_samples: int,
                        apply_augmentation: bool = True,
                        apply_impairments: bool = True,
                        **protocol_kwargs) -> List[Dict]:
        """Generate dataset for specific protocol

        Args:
            protocol_type: Protocol type (subghz, rfid, nfc, infrared, ibutton)
            n_samples: Number of samples to generate
            apply_augmentation: Whether to apply data augmentation
            apply_impairments: Whether to apply channel impairments
            **protocol_kwargs: Protocol-specific parameters

        Returns:
            List of sample dictionaries
        """
        if protocol_type not in self.generators:
            raise ValueError(f"Unknown or disabled protocol: {protocol_type}")

        generator = self.generators[protocol_type]
        dataset = []

        print(f"Generating {n_samples} {protocol_type} samples...")

        for i in tqdm(range(n_samples)):
            # Generate clean signal
            signal_data = self._generate_single_signal(
                protocol_type,
                generator,
                **protocol_kwargs
            )

            # Apply augmentation
            if apply_augmentation:
                signal_data = self._apply_augmentation(
                    signal_data,
                    protocol_type
                )

            # Apply channel impairments
            if apply_impairments:
                signal_data = self._apply_impairments(
                    signal_data,
                    protocol_type
                )

            # Extract metadata
            sample = {
                'signal': signal_data['signal'],
                'protocol': protocol_type,
                'label': signal_data.get('label', protocol_type),
                'metadata': self._extract_metadata(signal_data),
                'sample_id': i
            }

            dataset.append(sample)

        return dataset

    def _generate_single_signal(self, protocol_type: str,
                               generator: Any, **kwargs) -> Dict:
        """Generate single signal from protocol generator

        Args:
            protocol_type: Protocol type
            generator: Protocol generator instance
            **kwargs: Protocol-specific parameters

        Returns:
            Signal data dictionary
        """
        if protocol_type == 'subghz':
            # Get modulation type
            modulations = self.config['subghz'].get('modulations', ['ook'])
            modulation = kwargs.get('modulation',
                                   np.random.choice(modulations))

            frequencies = self.config['subghz'].get('frequencies',
                                                   [433.92e6])
            frequency = kwargs.get('frequency',
                                  np.random.choice(frequencies))

            generator.config.modulation = modulation
            generator.config.frequency = frequency

            bitstream_length = kwargs.get('bitstream_length', 100)
            result = generator.generate_signal(bitstream_length)

            result['label'] = f"subghz_{modulation}"
            return result

        elif protocol_type == 'rfid':
            protocols = self.config['rfid'].get('protocols', ['em4100'])
            protocol = kwargs.get('protocol', np.random.choice(protocols))

            generator.config.protocol = protocol
            result = generator.generate_signal()

            result['label'] = f"rfid_{protocol}"
            return result

        elif protocol_type == 'nfc':
            commands = kwargs.get('commands', ['anticoll', 'select'])
            command = np.random.choice(commands)

            result = generator.generate_signal(command=command)
            result['label'] = f"nfc_{command}"
            return result

        elif protocol_type == 'infrared':
            protocols = self.config['infrared'].get('protocols',
                                                   ['nec', 'rc5', 'samsung'])
            protocol = kwargs.get('protocol', np.random.choice(protocols))

            generator.config.protocol = protocol
            result = generator.generate_signal()

            result['label'] = f"infrared_{protocol}"
            return result

        elif protocol_type == 'ibutton':
            result = generator.generate_signal(command='read_rom')
            result['label'] = 'ibutton_ds1990a'
            return result

        else:
            raise ValueError(f"Unknown protocol: {protocol_type}")

    def _apply_augmentation(self, signal_data: Dict,
                          protocol_type: str) -> Dict:
        """Apply data augmentation to signal

        Args:
            signal_data: Signal data dictionary
            protocol_type: Protocol type

        Returns:
            Augmented signal data
        """
        aug_config = self.config.get('augmentation', {})
        probability = aug_config.get('probability', 0.8)

        if np.random.rand() > probability:
            return signal_data  # Skip augmentation

        # Get sample rate from signal data
        sample_rate = signal_data.get('sample_rate', 1e6)

        # Create augmentation pipeline
        pipeline = AugmentationPipeline(sample_rate)

        # Time shift
        time_shift_range = aug_config.get('time_shift', [-50, 50])
        if time_shift_range:
            from .augmentation import time_shift
            shift = np.random.randint(time_shift_range[0],
                                     time_shift_range[1] + 1)
            pipeline.add_transform(time_shift, probability=0.7,
                                 shift_samples=shift)

        # Amplitude scaling
        amp_scale_range = aug_config.get('amplitude_scale', [-6, 6])
        if amp_scale_range:
            from .augmentation import amplitude_scale
            scale_db = np.random.uniform(amp_scale_range[0],
                                        amp_scale_range[1])
            pipeline.add_transform(amplitude_scale, probability=0.8,
                                 scale_db=scale_db)

        # Frequency warping
        freq_warp_range = aug_config.get('frequency_warp', [0.95, 1.05])
        if freq_warp_range:
            from .augmentation import frequency_warp
            warp_factor = np.random.uniform(freq_warp_range[0],
                                          freq_warp_range[1])
            pipeline.add_transform(frequency_warp, probability=0.5,
                                 warp_factor=warp_factor)

        # Apply pipeline
        signal_data['signal'] = pipeline.apply(signal_data['signal'])

        return signal_data

    def _apply_impairments(self, signal_data: Dict,
                          protocol_type: str) -> Dict:
        """Apply channel impairments to signal

        Args:
            signal_data: Signal data dictionary
            protocol_type: Protocol type

        Returns:
            Impaired signal data
        """
        imp_config = self.config.get('impairments', {})

        # Get sample rate and carrier frequency
        sample_rate = signal_data.get('sample_rate', 1e6)
        carrier_freq = signal_data.get('frequency',
                                      signal_data.get('carrier_freq', 433.92e6))

        # Create channel simulator
        channel = ChannelSimulator(sample_rate, carrier_freq)

        impairments = {}

        # SNR
        snr_range = imp_config.get('snr_range', [-10, 30])
        if snr_range:
            impairments['snr_db'] = np.random.uniform(snr_range[0],
                                                     snr_range[1])

        # Multipath fading
        multipath_prob = imp_config.get('multipath_prob', 0.3)
        if np.random.rand() < multipath_prob:
            impairments['multipath'] = {
                'n_paths': np.random.randint(2, 5),
                'max_delay': np.random.randint(5, 20),
                'type': 'rayleigh'
            }

        # Frequency offset
        freq_offset_range = imp_config.get('frequency_offset', [-10000, 10000])
        if freq_offset_range:
            impairments['freq_offset_hz'] = np.random.uniform(
                freq_offset_range[0],
                freq_offset_range[1]
            )

        # Phase noise
        phase_noise_std = imp_config.get('phase_noise_std', 5)
        if phase_noise_std:
            impairments['phase_noise_deg'] = np.random.uniform(
                0,
                phase_noise_std
            )

        # Apply impairments
        signal_data['signal'] = channel.apply(signal_data['signal'],
                                             **impairments)

        # Store impairment parameters
        signal_data['impairments'] = impairments

        return signal_data

    def _extract_metadata(self, signal_data: Dict) -> Dict:
        """Extract metadata from signal data

        Args:
            signal_data: Signal data dictionary

        Returns:
            Metadata dictionary
        """
        metadata = {
            'duration': len(signal_data['signal']) / signal_data.get('sample_rate', 1e6),
            'num_samples': len(signal_data['signal']),
            'sample_rate': signal_data.get('sample_rate', 1e6),
        }

        # Add protocol-specific metadata
        if 'frequency' in signal_data:
            metadata['frequency'] = signal_data['frequency']

        if 'carrier_freq' in signal_data:
            metadata['carrier_freq'] = signal_data['carrier_freq']

        if 'modulation' in signal_data:
            metadata['modulation'] = signal_data['modulation']

        if 'protocol' in signal_data:
            metadata['protocol_variant'] = signal_data['protocol']

        if 'impairments' in signal_data:
            metadata['impairments'] = signal_data['impairments']

        return metadata

    def save_dataset(self, dataset: List[Dict], output_path: str,
                    format: str = 'hdf5'):
        """Save dataset to disk

        Args:
            dataset: List of samples
            output_path: Output file path
            format: 'hdf5', 'npz', or 'npy'
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == 'hdf5':
            self._save_hdf5(dataset, output_path)
        elif format == 'npz':
            self._save_npz(dataset, output_path)
        elif format == 'npy':
            self._save_npy(dataset, output_path)
        else:
            raise ValueError(f"Unknown format: {format}")

        print(f"Dataset saved to {output_path}")

    def _save_hdf5(self, dataset: List[Dict], output_path: Path):
        """Save dataset in HDF5 format

        Args:
            dataset: List of samples
            output_path: Output file path
        """
        with h5py.File(output_path, 'w') as f:
            # Create groups
            signals_group = f.create_group('signals')
            labels_group = f.create_group('labels')
            metadata_group = f.create_group('metadata')

            for i, sample in enumerate(dataset):
                # Store signal
                signal = sample['signal']
                if np.iscomplexobj(signal):
                    # Store as (real, imag) pairs
                    signal_data = np.column_stack([np.real(signal),
                                                  np.imag(signal)])
                    signals_group.create_dataset(
                        f'sample_{i}',
                        data=signal_data,
                        compression='gzip'
                    )
                    signals_group[f'sample_{i}'].attrs['complex'] = True
                else:
                    signals_group.create_dataset(
                        f'sample_{i}',
                        data=signal,
                        compression='gzip'
                    )
                    signals_group[f'sample_{i}'].attrs['complex'] = False

                # Store label
                labels_group.create_dataset(f'sample_{i}',
                                          data=sample['label'])

                # Store metadata
                meta = metadata_group.create_group(f'sample_{i}')
                for key, value in sample['metadata'].items():
                    if isinstance(value, dict):
                        # Nested metadata
                        submeta = meta.create_group(key)
                        for subkey, subvalue in value.items():
                            submeta.attrs[subkey] = subvalue
                    else:
                        meta.attrs[key] = value

            # Store dataset-level metadata
            f.attrs['num_samples'] = len(dataset)
            f.attrs['protocols'] = list(set(s['protocol'] for s in dataset))

    def _save_npz(self, dataset: List[Dict], output_path: Path):
        """Save dataset in NumPy compressed format

        Args:
            dataset: List of samples
            output_path: Output file path
        """
        # Extract arrays
        signals = []
        labels = []

        for sample in dataset:
            signal = sample['signal']
            if np.iscomplexobj(signal):
                # Convert complex to real array
                signal = np.column_stack([np.real(signal), np.imag(signal)])
            signals.append(signal)
            labels.append(sample['label'])

        # Save
        np.savez_compressed(
            output_path,
            signals=np.array(signals, dtype=object),
            labels=np.array(labels),
            metadata=[s['metadata'] for s in dataset]
        )

    def _save_npy(self, dataset: List[Dict], output_path: Path):
        """Save dataset as NumPy array

        Args:
            dataset: List of samples
            output_path: Output file path
        """
        np.save(output_path, dataset, allow_pickle=True)


if __name__ == "__main__":
    # Example usage
    print("=== Flipper Data Generator Framework ===")

    # Configuration
    config = {
        'subghz': {
            'enabled': True,
            'modulations': ['ook', 'fsk', 'ask'],
            'frequencies': [315e6, 433.92e6, 868e6, 915e6],
        },
        'rfid': {
            'enabled': True,
            'protocols': ['em4100', 'hid'],
        },
        'nfc': {
            'enabled': True,
        },
        'infrared': {
            'enabled': True,
            'protocols': ['nec', 'rc5', 'samsung'],
        },
        'ibutton': {
            'enabled': True,
        },
        'augmentation': {
            'probability': 0.8,
            'time_shift': [-50, 50],
            'amplitude_scale': [-6, 6],
            'frequency_warp': [0.95, 1.05],
        },
        'impairments': {
            'snr_range': [-10, 30],
            'multipath_prob': 0.3,
            'frequency_offset': [-10000, 10000],
            'phase_noise_std': 5,
        }
    }

    # Initialize generator
    generator = FlipperDataGenerator(config)

    # Generate small test dataset for each protocol
    print("\nGenerating test datasets...")

    for protocol in ['subghz', 'rfid', 'nfc', 'infrared', 'ibutton']:
        if protocol in generator.generators:
            dataset = generator.generate_dataset(
                protocol_type=protocol,
                n_samples=10,
                apply_augmentation=True,
                apply_impairments=True
            )

            print(f"\n{protocol.upper()} dataset:")
            print(f"  Samples: {len(dataset)}")
            print(f"  First sample shape: {dataset[0]['signal'].shape}")
            print(f"  Label: {dataset[0]['label']}")
            print(f"  SNR applied: {dataset[0]['metadata'].get('impairments', {}).get('snr_db', 'N/A'):.2f} dB"
                  if 'impairments' in dataset[0]['metadata'] and 'snr_db' in dataset[0]['metadata']['impairments']
                  else "  No impairments applied")

    print("\n✓ All generators working successfully!")
