#!/usr/bin/env python3
"""
Example script for generating comprehensive Flipper Zero training datasets

Usage:
    python generate_dataset.py --config configs/dataset_config.yaml --output data/synthetic/
"""

import argparse
import yaml
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from generators import FlipperDataGenerator


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description='Generate Flipper Zero training datasets'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/dataset_config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='data/synthetic/',
        help='Output directory for datasets'
    )
    parser.add_argument(
        '--protocols',
        type=str,
        nargs='+',
        default=['all'],
        help='Protocols to generate (all, subghz, rfid, nfc, infrared, ibutton)'
    )
    parser.add_argument(
        '--n-samples',
        type=int,
        default=None,
        help='Override number of samples per protocol'
    )
    parser.add_argument(
        '--no-augmentation',
        action='store_true',
        help='Disable data augmentation'
    )
    parser.add_argument(
        '--no-impairments',
        action='store_true',
        help='Disable channel impairments'
    )

    args = parser.parse_args()

    # Load configuration
    print(f"Loading configuration from {args.config}")
    config = load_config(args.config)

    # Override output directory
    config['dataset']['output_dir'] = args.output

    # Initialize generator
    print("Initializing Flipper Data Generator...")
    generator = FlipperDataGenerator(config)

    # Determine which protocols to generate
    if 'all' in args.protocols:
        protocols = [p for p in ['subghz', 'rfid', 'nfc', 'infrared', 'ibutton']
                    if config.get(p, {}).get('enabled', False)]
    else:
        protocols = args.protocols

    print(f"\nGenerating datasets for protocols: {', '.join(protocols)}")
    print(f"Output directory: {args.output}")
    print(f"Augmentation: {'Disabled' if args.no_augmentation else 'Enabled'}")
    print(f"Impairments: {'Disabled' if args.no_impairments else 'Enabled'}")
    print()

    # Generate datasets for each protocol
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    for protocol in protocols:
        print(f"\n{'='*60}")
        print(f"Generating {protocol.upper()} dataset")
        print(f"{'='*60}")

        # Determine number of samples
        n_samples = args.n_samples or config[protocol].get('n_signals', 10000)

        # Generate dataset
        dataset = generator.generate_dataset(
            protocol_type=protocol,
            n_samples=n_samples,
            apply_augmentation=not args.no_augmentation,
            apply_impairments=not args.no_impairments
        )

        # Save dataset
        output_file = output_dir / f"{config['dataset']['name']}_{protocol}.h5"
        generator.save_dataset(
            dataset,
            str(output_file),
            format=config['dataset']['format']
        )

        # Print statistics
        print(f"\nDataset Statistics:")
        print(f"  Total samples: {len(dataset)}")
        print(f"  Protocol: {protocol}")
        print(f"  Output file: {output_file}")

        # Sample statistics
        sample_lengths = [len(s['signal']) for s in dataset]
        print(f"  Signal length range: {min(sample_lengths)} - {max(sample_lengths)} samples")

        if 'impairments' in dataset[0]['metadata']:
            snr_values = [s['metadata']['impairments'].get('snr_db', 0)
                         for s in dataset
                         if 'impairments' in s['metadata']]
            if snr_values:
                print(f"  SNR range: {min(snr_values):.1f} - {max(snr_values):.1f} dB")

    print(f"\n{'='*60}")
    print("✓ Dataset generation complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
