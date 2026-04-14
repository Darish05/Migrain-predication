from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from migraine_models_enhanced import EnhancedMigrainePredictor


def test_synthetic_data_generation(tmp_path: Path) -> None:
    predictor = EnhancedMigrainePredictor(
        model_dir=str(tmp_path / "models"),
        synthetic_path=str(tmp_path / "synthetic.csv"),
    )

    synthetic = predictor.generate_synthetic_data(multiplier=0.1)
    assert isinstance(synthetic, pd.DataFrame)
    assert not synthetic.empty
    assert Path(predictor.synthetic_path).exists()


def test_training_data_loads(tmp_path: Path) -> None:
    predictor = EnhancedMigrainePredictor(
        model_dir=str(tmp_path / "models"),
        synthetic_path=str(tmp_path / "synthetic.csv"),
    )

    predictor.generate_synthetic_data(multiplier=0.1)
    training_data = predictor.load_training_data(include_synthetic=True)
    assert isinstance(training_data, pd.DataFrame)
    assert not training_data.empty
    assert "migraine_occurrence" in training_data.columns
    assert "migraine_severity" in training_data.columns
