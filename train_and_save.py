#!/usr/bin/env python3
"""
Pre-train and save migraine prediction models.
Run this once to train and persist models for the application.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from migraine_models_enhanced import EnhancedMigrainePredictor


def main():
    print("=" * 70)
    print("Migraine Prediction Model Training")
    print("=" * 70)

    predictor = EnhancedMigrainePredictor()

    print("\n[1/3] Generating synthetic data...")
    synthetic_df = predictor.generate_synthetic_data(multiplier=0.5)
    print(f"✓ Generated {len(synthetic_df)} synthetic records")

    print("\n[2/3] Loading training data...")
    training_data = predictor.load_training_data(include_synthetic=True)
    print(f"✓ Loaded {len(training_data)} total training samples")

    print("\n[3/3] Training models (this may take 2-3 minutes)...")
    predictor.train_models(include_synthetic=True)
    print("✓ Models trained and saved")

    print("\n" + "=" * 70)
    print("✓ Training complete! Models are ready.")
    print("=" * 70)
    print("\nYou can now run the application without training delay:")
    print("  uvicorn app:app --reload --host 0.0.0.0 --port 8000")


if __name__ == "__main__":
    main()
