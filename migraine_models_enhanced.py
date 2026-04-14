from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier, XGBRegressor

    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor

    HAS_LGBM = True
except Exception:
    HAS_LGBM = False


FEATURE_COLUMNS = [
    "age",
    "gender",
    "sleep_hours",
    "sleep_quality",
    "stress_level",
    "hydration",
    "exercise",
    "screen_time",
    "caffeine_intake",
    "alcohol_intake",
    "weather_changes",
    "menstrual_cycle",
    "dehydration",
    "bright_light",
    "loud_noises",
    "strong_smells",
    "missed_meals",
    "specific_foods",
    "physical_activity",
    "neck_pain",
    "weather_pressure",
    "humidity",
    "temperature_change",
]

NUMERIC_FEATURES = [
    "age",
    "sleep_hours",
    "sleep_quality",
    "stress_level",
    "hydration",
    "exercise",
    "screen_time",
    "caffeine_intake",
    "alcohol_intake",
    "weather_pressure",
    "humidity",
    "temperature_change",
]

BINARY_FEATURES = [c for c in FEATURE_COLUMNS if c not in NUMERIC_FEATURES]


@dataclass
class SearchResult:
    name: str
    model: Any
    best_params: Dict[str, Any]
    score: float


class EnhancedMigrainePredictor:
    def __init__(
        self,
        model_dir: str = "models",
        dataset_path: str = "data/raw/migraine_dataset.csv",
        synthetic_path: str = "data/synthetic/migraine_synthetic.csv",
        random_state: int = 42,
    ):
        self.model_dir = Path(model_dir)
        self.dataset_path = Path(dataset_path)
        self.synthetic_path = Path(synthetic_path)
        self.random_state = random_state

        self.bundle_path = self.model_dir / "model_bundle.pkl"
        self.models_info_path = Path("models_info.json")

        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.synthetic_path.parent.mkdir(parents=True, exist_ok=True)

        self.bundle: Optional[Dict[str, Any]] = None

    def _clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.copy()

        for col in FEATURE_COLUMNS + ["migraine_occurrence", "migraine_severity"]:
            if col in cleaned.columns:
                cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

        if "migraine_occurrence" in cleaned.columns:
            cleaned["migraine_occurrence"] = cleaned["migraine_occurrence"].fillna(0).round().clip(0, 1).astype(int)

        if "migraine_severity" in cleaned.columns:
            cleaned["migraine_severity"] = cleaned["migraine_severity"].fillna(0).clip(0, 10)

        for col in BINARY_FEATURES:
            if col in cleaned.columns:
                cleaned[col] = cleaned[col].fillna(0).round().clip(0, 1)

        if "age" in cleaned.columns:
            cleaned["age"] = cleaned["age"].clip(10, 100)
        if "sleep_hours" in cleaned.columns:
            cleaned["sleep_hours"] = cleaned["sleep_hours"].clip(0, 24)
        if "sleep_quality" in cleaned.columns:
            cleaned["sleep_quality"] = cleaned["sleep_quality"].clip(1, 10)
        if "stress_level" in cleaned.columns:
            cleaned["stress_level"] = cleaned["stress_level"].clip(1, 10)
        if "hydration" in cleaned.columns:
            cleaned["hydration"] = cleaned["hydration"].clip(0, 10)
        if "exercise" in cleaned.columns:
            cleaned["exercise"] = cleaned["exercise"].clip(0, 7)
        if "screen_time" in cleaned.columns:
            cleaned["screen_time"] = cleaned["screen_time"].clip(0, 24)
        if "caffeine_intake" in cleaned.columns:
            cleaned["caffeine_intake"] = cleaned["caffeine_intake"].clip(0, 10)
        if "alcohol_intake" in cleaned.columns:
            cleaned["alcohol_intake"] = cleaned["alcohol_intake"].clip(0, 10)
        if "humidity" in cleaned.columns:
            cleaned["humidity"] = cleaned["humidity"].clip(0, 100)

        for col in FEATURE_COLUMNS:
            if col not in cleaned.columns:
                cleaned[col] = np.nan

        cleaned = cleaned.dropna(subset=["migraine_occurrence", "migraine_severity"], how="all")
        return cleaned

    def generate_synthetic_data(
        self,
        source_path: Optional[str] = None,
        output_path: Optional[str] = None,
        multiplier: float = 0.5,
    ) -> pd.DataFrame:
        source = Path(source_path) if source_path else self.dataset_path
        target = Path(output_path) if output_path else self.synthetic_path

        df = pd.read_csv(source)
        df = self._clean_dataframe(df)

        if len(df) < 100:
            raise ValueError("Source dataset too small to generate reliable synthetic records")

        rng = np.random.default_rng(self.random_state)
        n_syn = max(500, int(len(df) * multiplier))

        sampled = df.sample(n=n_syn, replace=True, random_state=self.random_state).reset_index(drop=True)

        for col in NUMERIC_FEATURES:
            std = max(0.05, float(df[col].std(ddof=0)))
            noise = rng.normal(0, 0.08 * std, size=n_syn)
            sampled[col] = sampled[col].astype(float) + noise

        for col in BINARY_FEATURES:
            flips = rng.random(n_syn) < 0.02
            sampled.loc[flips, col] = 1 - sampled.loc[flips, col]

        sampled = self._clean_dataframe(sampled)

        sampled.loc[sampled["migraine_occurrence"] == 0, "migraine_severity"] = 0
        sampled.loc[sampled["migraine_occurrence"] == 1, "migraine_severity"] = sampled.loc[
            sampled["migraine_occurrence"] == 1, "migraine_severity"
        ].clip(1, 10)

        target.parent.mkdir(parents=True, exist_ok=True)
        sampled.to_csv(target, index=False)
        return sampled

    def load_training_data(self, include_synthetic: bool = True) -> pd.DataFrame:
        real_df = pd.read_csv(self.dataset_path)
        real_df = self._clean_dataframe(real_df)

        frames = [real_df]
        if include_synthetic:
            if not self.synthetic_path.exists():
                self.generate_synthetic_data(multiplier=0.5)
            syn_df = pd.read_csv(self.synthetic_path)
            syn_df = self._clean_dataframe(syn_df)
            frames.append(syn_df)

        all_df = pd.concat(frames, ignore_index=True)
        return all_df.sample(frac=1.0, random_state=self.random_state).reset_index(drop=True)

    def _build_preprocessor(self) -> ColumnTransformer:
        numeric_pipeline = Pipeline(
            steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
        )
        binary_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="most_frequent"))])

        return ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, NUMERIC_FEATURES),
                ("bin", binary_pipeline, BINARY_FEATURES),
            ]
        )

    def _classification_search_space(self) -> Dict[str, Tuple[Any, Dict[str, List[Any]]]]:
        candidates: Dict[str, Tuple[Any, Dict[str, List[Any]]]] = {
            "ExtraTrees": (
                ExtraTreesClassifier(random_state=self.random_state, n_jobs=-1),
                {
                    "model__n_estimators": [300, 500, 700],
                    "model__max_depth": [None, 8, 12, 16],
                    "model__min_samples_leaf": [1, 2, 4],
                },
            ),
            "RandomForest": (
                RandomForestClassifier(random_state=self.random_state, n_jobs=-1),
                {
                    "model__n_estimators": [250, 400, 600],
                    "model__max_depth": [None, 8, 12, 16],
                    "model__min_samples_leaf": [1, 2, 4],
                },
            ),
            "LogisticRegression": (
                LogisticRegression(random_state=self.random_state, max_iter=2500),
                {
                    "model__C": [0.05, 0.1, 0.5, 1.0, 2.0],
                    "model__class_weight": [None, "balanced"],
                },
            ),
        }

        if False and HAS_XGB:
            candidates["XGBoost"] = (
                XGBClassifier(
                    random_state=self.random_state,
                    eval_metric="logloss",
                    n_estimators=300,
                    tree_method="hist",
                ),
                {
                    "model__max_depth": [3, 4, 6],
                    "model__learning_rate": [0.03, 0.06, 0.1],
                    "model__subsample": [0.8, 0.9, 1.0],
                    "model__colsample_bytree": [0.7, 0.85, 1.0],
                },
            )

        if False and HAS_LGBM:
            candidates["LightGBM"] = (
                LGBMClassifier(random_state=self.random_state, n_estimators=500, verbose=-1),
                {
                    "model__num_leaves": [31, 63, 127],
                    "model__learning_rate": [0.03, 0.06, 0.1],
                    "model__subsample": [0.8, 0.9, 1.0],
                },
            )

        return candidates

    def _regression_search_space(self) -> Dict[str, Tuple[Any, Dict[str, List[Any]]]]:
        candidates: Dict[str, Tuple[Any, Dict[str, List[Any]]]] = {
            "ExtraTreesRegressor": (
                ExtraTreesRegressor(random_state=self.random_state, n_jobs=-1),
                {
                    "model__n_estimators": [300, 500, 700],
                    "model__max_depth": [None, 8, 12, 16],
                    "model__min_samples_leaf": [1, 2, 4],
                },
            ),
            "RandomForestRegressor": (
                RandomForestRegressor(random_state=self.random_state, n_jobs=-1),
                {
                    "model__n_estimators": [250, 400, 600],
                    "model__max_depth": [None, 8, 12, 16],
                    "model__min_samples_leaf": [1, 2, 4],
                },
            ),
            "GradientBoostingRegressor": (
                GradientBoostingRegressor(random_state=self.random_state),
                {
                    "model__n_estimators": [200, 300, 450],
                    "model__learning_rate": [0.03, 0.06, 0.1],
                    "model__max_depth": [2, 3, 4],
                },
            ),
            "ElasticNet": (
                ElasticNet(random_state=self.random_state, max_iter=5000),
                {
                    "model__alpha": [0.001, 0.01, 0.1, 1.0],
                    "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
                },
            ),
        }

        if False and HAS_XGB:
            candidates["XGBRegressor"] = (
                XGBRegressor(random_state=self.random_state, n_estimators=400, tree_method="hist"),
                {
                    "model__max_depth": [3, 4, 6],
                    "model__learning_rate": [0.03, 0.06, 0.1],
                    "model__subsample": [0.8, 0.9, 1.0],
                },
            )

        if False and HAS_LGBM:
            candidates["LGBMRegressor"] = (
                LGBMRegressor(random_state=self.random_state, n_estimators=500, verbose=-1),
                {
                    "model__num_leaves": [31, 63, 127],
                    "model__learning_rate": [0.03, 0.06, 0.1],
                    "model__subsample": [0.8, 0.9, 1.0],
                },
            )

        return candidates

    def _search_best_classifier(self, X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[SearchResult, List[Dict[str, Any]]]:
        preprocessor = self._build_preprocessor()
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.random_state)

        best: Optional[SearchResult] = None
        leaderboard: List[Dict[str, Any]] = []

        for name, (base_model, params) in self._classification_search_space().items():
            pipeline = Pipeline(steps=[("pre", preprocessor), ("model", base_model)])

            search = RandomizedSearchCV(
                pipeline,
                param_distributions=params,
                n_iter=min(4, max(2, sum(len(v) for v in params.values()))),
                cv=cv,
                scoring="roc_auc",
                random_state=self.random_state,
                n_jobs=1,
                verbose=0,
            )
            search.fit(X_train, y_train)

            result = SearchResult(
                name=name,
                model=search.best_estimator_,
                best_params=search.best_params_,
                score=float(search.best_score_),
            )

            leaderboard.append(
                {
                    "name": name,
                    "cv_roc_auc": float(search.best_score_),
                    "params": search.best_params_,
                }
            )

            if best is None or result.score > best.score:
                best = result

        assert best is not None

        calibrated = CalibratedClassifierCV(estimator=best.model, method="sigmoid", cv=3)
        calibrated.fit(X_train, y_train)
        best.model = calibrated

        leaderboard.sort(key=lambda r: r["cv_roc_auc"], reverse=True)
        return best, leaderboard

    def _search_best_regressor(self, X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[SearchResult, List[Dict[str, Any]]]:
        preprocessor = self._build_preprocessor()

        best: Optional[SearchResult] = None
        leaderboard: List[Dict[str, Any]] = []

        for name, (base_model, params) in self._regression_search_space().items():
            pipeline = Pipeline(steps=[("pre", preprocessor), ("model", base_model)])
            search = RandomizedSearchCV(
                pipeline,
                param_distributions=params,
                n_iter=min(4, max(2, sum(len(v) for v in params.values()))),
                cv=3,
                scoring="neg_mean_absolute_error",
                random_state=self.random_state,
                n_jobs=1,
                verbose=0,
            )
            search.fit(X_train, y_train)

            mae = float(-search.best_score_)
            result = SearchResult(
                name=name,
                model=search.best_estimator_,
                best_params=search.best_params_,
                score=mae,
            )

            leaderboard.append({"name": name, "cv_mae": mae, "params": search.best_params_})

            if best is None or result.score < best.score:
                best = result

        assert best is not None
        leaderboard.sort(key=lambda r: r["cv_mae"])
        return best, leaderboard

    def _feature_importance(
        self,
        model: Any,
        X_eval: pd.DataFrame,
        y_eval: pd.Series,
        scoring: str,
    ) -> Dict[str, float]:
        try:
            result = permutation_importance(
                model,
                X_eval,
                y_eval,
                scoring=scoring,
                n_repeats=3,
                random_state=self.random_state,
                n_jobs=1,
            )
            values = np.maximum(result.importances_mean, 0)
            if values.sum() <= 1e-10:
                values = np.ones_like(values)
            normalized = values / values.sum()
            return {feature: float(val) for feature, val in zip(FEATURE_COLUMNS, normalized)}
        except Exception:
            uniform = 1.0 / len(FEATURE_COLUMNS)
            return {feature: uniform for feature in FEATURE_COLUMNS}

    def train_models(self, include_synthetic: bool = True) -> Dict[str, Any]:
        df = self.load_training_data(include_synthetic=include_synthetic)

        # Keep one-time training fast and stable on low-resource machines.
        if len(df) > 3000:
            df = df.sample(n=3000, random_state=self.random_state).reset_index(drop=True)

        X = df[FEATURE_COLUMNS]
        y_occ = df["migraine_occurrence"].astype(int)
        y_sev = df["migraine_severity"].astype(float)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_occ,
            test_size=0.2,
            random_state=self.random_state,
            stratify=y_occ,
        )

        best_clf, clf_leaderboard = self._search_best_classifier(X_train, y_train)
        clf_probs = best_clf.model.predict_proba(X_test)[:, 1]
        clf_preds = (clf_probs >= 0.5).astype(int)

        occ_metrics = {
            "roc_auc": float(roc_auc_score(y_test, clf_probs)),
            "accuracy": float(accuracy_score(y_test, clf_preds)),
            "f1": float(f1_score(y_test, clf_preds)),
        }

        positive_mask = y_occ == 1
        X_pos = X[positive_mask]
        y_pos = y_sev[positive_mask].clip(1, 10)

        Xr_train, Xr_test, yr_train, yr_test = train_test_split(
            X_pos,
            y_pos,
            test_size=0.2,
            random_state=self.random_state,
        )

        best_reg, reg_leaderboard = self._search_best_regressor(Xr_train, yr_train)
        reg_preds = np.clip(best_reg.model.predict(Xr_test), 1, 10)

        sev_metrics = {
            "mae": float(mean_absolute_error(yr_test, reg_preds)),
            "rmse": float(np.sqrt(mean_squared_error(yr_test, reg_preds))),
            "r2": float(r2_score(yr_test, reg_preds)),
        }

        occ_importance = self._feature_importance(best_clf.model, X_test, y_test, scoring="roc_auc")
        sev_importance = self._feature_importance(best_reg.model, Xr_test, yr_test, scoring="neg_mean_absolute_error")

        feature_median = X.median(numeric_only=False).to_dict()
        q25 = X.quantile(0.25, numeric_only=False).to_dict()
        q75 = X.quantile(0.75, numeric_only=False).to_dict()
        iqr = {
            c: float(max(1e-6, (q75.get(c, 0.0) or 0.0) - (q25.get(c, 0.0) or 0.0))) for c in FEATURE_COLUMNS
        }

        self.bundle = {
            "feature_names": FEATURE_COLUMNS,
            "classifier": best_clf.model,
            "regressor": best_reg.model,
            "best_models": {
                "classification": best_clf.name,
                "regression": best_reg.name,
            },
            "metrics": {
                "classification": occ_metrics,
                "regression": sev_metrics,
            },
            "leaderboards": {
                "classification": clf_leaderboard,
                "regression": reg_leaderboard,
            },
            "feature_importance": {
                "classification": occ_importance,
                "regression": sev_importance,
            },
            "reference": {
                "median": feature_median,
                "iqr": iqr,
            },
            "trained_at": datetime.utcnow().isoformat(),
            "data": {
                "rows_total": int(len(df)),
                "rows_real": int(pd.read_csv(self.dataset_path).shape[0]),
                "rows_synthetic": int(pd.read_csv(self.synthetic_path).shape[0]) if self.synthetic_path.exists() else 0,
                "class_balance": float(y_occ.mean()),
            },
        }

        self.save_models()
        return self.bundle

    def save_models(self) -> None:
        if self.bundle is None:
            raise ValueError("No trained bundle to save")

        self.model_dir.mkdir(parents=True, exist_ok=True)
        with open(self.bundle_path, "wb") as f:
            pickle.dump(self.bundle, f)

        models_info = {
            "best_models": self.bundle["best_models"],
            "metrics": self.bundle["metrics"],
            "feature_importance": self.bundle["feature_importance"],
            "data": self.bundle["data"],
            "trained_at": self.bundle["trained_at"],
        }

        with open(self.models_info_path, "w", encoding="utf-8") as f:
            json.dump(models_info, f, indent=2)

    def load_models(self) -> bool:
        try:
            with open(self.bundle_path, "rb") as f:
                self.bundle = pickle.load(f)
            return True
        except FileNotFoundError:
            legacy_clf = self.model_dir / "classification_model_top1.pkl"
            legacy_reg = self.model_dir / "regression_model_top1.pkl"
            legacy_features = self.model_dir / "feature_names.pkl"

            if not (legacy_clf.exists() and legacy_reg.exists() and legacy_features.exists()):
                return False

            with open(legacy_clf, "rb") as f:
                classifier = pickle.load(f)
            with open(legacy_reg, "rb") as f:
                regressor = pickle.load(f)
            with open(legacy_features, "rb") as f:
                feature_names = pickle.load(f)

            self.bundle = {
                "feature_names": feature_names,
                "classifier": classifier,
                "regressor": regressor,
                "best_models": {
                    "classification": "demo-classifier",
                    "regression": "demo-regressor",
                },
                "metrics": {
                    "classification": {},
                    "regression": {},
                },
                "leaderboards": {
                    "classification": [],
                    "regression": [],
                },
                "feature_importance": {
                    "classification": {feature: 1.0 / len(feature_names) for feature in feature_names},
                    "regression": {feature: 1.0 / len(feature_names) for feature in feature_names},
                },
                "reference": {
                    "median": {feature: 0.0 for feature in feature_names},
                    "iqr": {feature: 1.0 for feature in feature_names},
                },
                "trained_at": datetime.utcnow().isoformat(),
                "data": {
                    "rows_total": 0,
                    "rows_real": 0,
                    "rows_synthetic": 0,
                    "class_balance": 0.0,
                },
            }
            return True

    def _prepare_single_input(self, input_data: Dict[str, Any]) -> pd.DataFrame:
        row = {}
        for feature in FEATURE_COLUMNS:
            row[feature] = input_data.get(feature, np.nan)

        frame = pd.DataFrame([row])

        if self.bundle is not None:
            med = self.bundle["reference"]["median"]
            for col in FEATURE_COLUMNS:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
                frame[col] = frame[col].fillna(med.get(col, 0.0))

        return frame[FEATURE_COLUMNS]

    def _local_explanation(self, input_frame: pd.DataFrame, task: str) -> Dict[str, List[Dict[str, Any]]]:
        if self.bundle is None:
            return {"top_positive": [], "top_negative": []}

        med = self.bundle["reference"]["median"]
        iqr = self.bundle["reference"]["iqr"]
        importance = self.bundle["feature_importance"][task]

        entries: List[Dict[str, Any]] = []
        for feature in FEATURE_COLUMNS:
            value = float(input_frame.iloc[0][feature])
            baseline = float(med.get(feature, 0.0))
            spread = float(iqr.get(feature, 1.0))
            standardized_delta = (value - baseline) / max(spread, 1e-6)
            impact = float(standardized_delta * float(importance.get(feature, 0.0)))

            entries.append(
                {
                    "feature": feature,
                    "value": value,
                    "baseline": baseline,
                    "impact": impact,
                    "direction": "increase" if impact >= 0 else "decrease",
                }
            )

        sorted_entries = sorted(entries, key=lambda x: abs(x["impact"]), reverse=True)
        top = sorted_entries[:8]
        top_positive = [e for e in top if e["impact"] >= 0][:5]
        top_negative = [e for e in top if e["impact"] < 0][:5]

        return {"top_positive": top_positive, "top_negative": top_negative}

    def predict(self, input_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if self.bundle is None and not self.load_models():
            return None

        assert self.bundle is not None

        frame = self._prepare_single_input(input_data)
        clf = self.bundle["classifier"]
        reg = self.bundle["regressor"]

        probability = float(clf.predict_proba(frame)[0, 1])
        occurrence = int(probability >= 0.5)

        severity_if_migraine = float(np.clip(reg.predict(frame)[0], 1, 10))
        expected_severity = float(np.clip(severity_if_migraine * probability, 0, 10))

        if probability >= 0.7:
            risk_band = "high"
        elif probability >= 0.4:
            risk_band = "moderate"
        else:
            risk_band = "low"

        return {
            "risk": {
                "occurrence": occurrence,
                "probability": probability,
                "risk_band": risk_band,
            },
            "severity": {
                "if_migraine": round(severity_if_migraine, 2),
                "expected": round(expected_severity, 2),
            },
            "explanation": {
                "risk": self._local_explanation(frame, task="classification"),
                "severity": self._local_explanation(frame, task="regression"),
            },
            "model": {
                "classification": self.bundle["best_models"]["classification"],
                "regression": self.bundle["best_models"]["regression"],
                "trained_at": self.bundle["trained_at"],
            },
        }


if __name__ == "__main__":
    predictor = EnhancedMigrainePredictor()
    predictor.generate_synthetic_data(multiplier=0.5)
    info = predictor.train_models(include_synthetic=True)
    print(json.dumps({"best_models": info["best_models"], "metrics": info["metrics"]}, indent=2))

'''LEGACY_CODE_REMOVED
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor,
                              AdaBoostClassifier, AdaBoostRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, mean_squared_error, r2_score, mean_absolute_error
import mlflow
import mlflow.sklearn
import pickle
import json
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')

class EnhancedMigrainePredictor:
    def __init__(self, mlflow_tracking_uri="mlruns"):
        self.top_classification_models = []
        self.top_regression_models = []
        self.feature_names = None
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment("migraine_prediction")
        
    def load_and_prepare_data(self, file_path='data/raw/migraine_dataset.csv'):
        """Load and prepare the dataset"""
        df = pd.read_csv(file_path)
        
        feature_columns = [
            'age', 'gender', 'sleep_hours', 'sleep_quality', 'stress_level',
            'hydration', 'exercise', 'screen_time', 'caffeine_intake',
            'alcohol_intake', 'weather_changes', 'menstrual_cycle',
            'dehydration', 'bright_light', 'loud_noises', 'strong_smells',
            'missed_meals', 'specific_foods', 'physical_activity',
            'neck_pain', 'weather_pressure', 'humidity', 'temperature_change'
        ]
        
        X = df[feature_columns]
        y_class = df['migraine_occurrence']
        y_reg = df[df['migraine_occurrence'] == 1]['migraine_severity']
        X_reg = X[df['migraine_occurrence'] == 1]
        
        self.feature_names = feature_columns
        
        return X, y_class, X_reg, y_reg
    
    def get_classification_models(self):
        """Define 8 classification models with hyperparameters"""
        return {
            'RandomForest': {
                'model': RandomForestClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, 15],
                    'min_samples_split': [2, 5]
                }
            },
            'XGBoost': {
                'model': XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [3, 5, 7],
                    'learning_rate': [0.01, 0.1, 0.3]
                }
            },
            'LightGBM': {
                'model': LGBMClassifier(random_state=42, verbose=-1),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [3, 5, 7],
                    'learning_rate': [0.01, 0.1, 0.3]
                }
            },
            'GradientBoosting': {
                'model': GradientBoostingClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100],
                    'max_depth': [3, 5],
                    'learning_rate': [0.01, 0.1]
                }
            },
            'LogisticRegression': {
                'model': LogisticRegression(random_state=42, max_iter=1000),
                'params': {
                    'C': [0.1, 1, 10],
                    'penalty': ['l2']
                }
            },
            'SVM': {
                'model': SVC(random_state=42, probability=True),
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'linear']
                }
            },
            'KNeighbors': {
                'model': KNeighborsClassifier(),
                'params': {
                    'n_neighbors': [3, 5, 7, 9],
                    'weights': ['uniform', 'distance']
                }
            },
            'AdaBoost': {
                'model': AdaBoostClassifier(random_state=42),
                'params': {
                    'n_estimators': [50, 100],
                    'learning_rate': [0.1, 0.5, 1.0]
                }
            }
        }
    
    def get_regression_models(self):
        """Define 8 regression models with hyperparameters"""
        return {
            'RandomForest': {
                'model': RandomForestRegressor(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [5, 10, 15],
                    'min_samples_split': [2, 5]
                }
            },
            'XGBoost': {
                'model': XGBRegressor(random_state=42),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [3, 5, 7],
                    'learning_rate': [0.01, 0.1, 0.3]
                }
            },
            'LightGBM': {
                'model': LGBMRegressor(random_state=42, verbose=-1),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [3, 5, 7],
                    'learning_rate': [0.01, 0.1, 0.3]
                }
            },
            'GradientBoosting': {
                'model': GradientBoostingRegressor(random_state=42),
                'params': {
                    'n_estimators': [50, 100],
                    'max_depth': [3, 5],
                    'learning_rate': [0.01, 0.1]
                }
            },
            'Ridge': {
                'model': Ridge(random_state=42),
                'params': {
                    'alpha': [0.1, 1, 10, 100]
                }
            },
            'SVR': {
                'model': SVR(),
                'params': {
                    'C': [0.1, 1, 10],
                    'kernel': ['rbf', 'linear']
                }
            },
            'KNeighbors': {
                'model': KNeighborsRegressor(),
                'params': {
                    'n_neighbors': [3, 5, 7, 9],
                    'weights': ['uniform', 'distance']
                }
            },
            'AdaBoost': {
                'model': AdaBoostRegressor(random_state=42),
                'params': {
                    'n_estimators': [50, 100],
                    'learning_rate': [0.1, 0.5, 1.0]
                }
            }
        }
    
    def train_models(self):
        """Train all models with hyperparameter tuning and MLflow tracking"""
        print("🔄 Loading and preparing data...")
        X, y_class, X_reg, y_reg = self.load_and_prepare_data()
        
        # Split data
        X_train_class, X_test_class, y_train_class, y_test_class = train_test_split(
            X, y_class, test_size=0.2, random_state=42, stratify=y_class
        )
        
        X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
            X_reg, y_reg, test_size=0.2, random_state=42
        )
        
        # Train Classification Models
        print("\n" + "="*80)
        print("🔍 TRAINING CLASSIFICATION MODELS (8 ALGORITHMS)")
        print("="*80)
        
        classification_results = []
        classification_models = self.get_classification_models()
        
        for name, config in classification_models.items():
            with mlflow.start_run(run_name=f"Classification_{name}"):
                print(f"\n🤖 Training {name}...")
                
                # Hyperparameter tuning
                grid_search = GridSearchCV(
                    config['model'], 
                    config['params'], 
                    cv=3, 
                    scoring='accuracy',
                    n_jobs=-1
                )
                grid_search.fit(X_train_class, y_train_class)
                
                best_model = grid_search.best_estimator_
                y_pred = best_model.predict(X_test_class)
                
                # Calculate metrics
                accuracy = accuracy_score(y_test_class, y_pred)
                f1 = f1_score(y_test_class, y_pred, average='weighted')
                precision = precision_score(y_test_class, y_pred, average='weighted')
                recall = recall_score(y_test_class, y_pred, average='weighted')
                
                # Log to MLflow
                mlflow.log_params(grid_search.best_params_)
                mlflow.log_metric("accuracy", accuracy)
                mlflow.log_metric("f1_score", f1)
                mlflow.log_metric("precision", precision)
                mlflow.log_metric("recall", recall)
                mlflow.sklearn.log_model(best_model, f"model_{name}")
                
                classification_results.append({
                    'name': name,
                    'model': best_model,
                    'accuracy': accuracy,
                    'f1_score': f1,
                    'precision': precision,
                    'recall': recall,
                    'best_params': grid_search.best_params_
                })
                
                print(f"   ✅ Accuracy: {accuracy:.4f} | F1: {f1:.4f}")
        
        # Sort and get top 2
        classification_results.sort(key=lambda x: x['accuracy'], reverse=True)
        self.top_classification_models = classification_results[:2]
        
        print("\n" + "="*80)
        print("🏆 TOP 2 CLASSIFICATION MODELS:")
        print("="*80)
        for i, result in enumerate(self.top_classification_models, 1):
            print(f"{i}. {result['name']}: Accuracy={result['accuracy']:.4f}, F1={result['f1_score']:.4f}")
        
        # Train Regression Models
        print("\n" + "="*80)
        print("🔍 TRAINING REGRESSION MODELS (8 ALGORITHMS)")
        print("="*80)
        
        regression_results = []
        regression_models = self.get_regression_models()
        
        for name, config in regression_models.items():
            with mlflow.start_run(run_name=f"Regression_{name}"):
                print(f"\n🤖 Training {name}...")
                
                # Hyperparameter tuning
                grid_search = GridSearchCV(
                    config['model'], 
                    config['params'], 
                    cv=3, 
                    scoring='r2',
                    n_jobs=-1
                )
                grid_search.fit(X_train_reg, y_train_reg)
                
                best_model = grid_search.best_estimator_
                y_pred = best_model.predict(X_test_reg)
                
                # Calculate metrics
                r2 = r2_score(y_test_reg, y_pred)
                mse = mean_squared_error(y_test_reg, y_pred)
                mae = mean_absolute_error(y_test_reg, y_pred)
                rmse = np.sqrt(mse)
                
                # Log to MLflow
                mlflow.log_params(grid_search.best_params_)
                mlflow.log_metric("r2_score", r2)
                mlflow.log_metric("mse", mse)
                mlflow.log_metric("mae", mae)
                mlflow.log_metric("rmse", rmse)
                mlflow.sklearn.log_model(best_model, f"model_{name}")
                
                regression_results.append({
                    'name': name,
                    'model': best_model,
                    'r2_score': r2,
                    'mse': mse,
                    'mae': mae,
                    'rmse': rmse,
                    'best_params': grid_search.best_params_
                })
                
                print(f"   ✅ R²: {r2:.4f} | RMSE: {rmse:.4f}")
        
        # Sort and get top 2
        regression_results.sort(key=lambda x: x['r2_score'], reverse=True)
        self.top_regression_models = regression_results[:2]
        
        print("\n" + "="*80)
        print("🏆 TOP 2 REGRESSION MODELS:")
        print("="*80)
        for i, result in enumerate(self.top_regression_models, 1):
            print(f"{i}. {result['name']}: R²={result['r2_score']:.4f}, RMSE={result['rmse']:.4f}")
        
        # Save models
        self.save_models()
        
        return classification_results, regression_results
    
    def save_models(self):
        """Save top 2 models for each task"""
        models_info = {
            'classification': [
                {
                    'name': model['name'],
                    'metrics': {
                        'accuracy': model['accuracy'],
                        'f1_score': model['f1_score'],
                        'precision': model['precision'],
                        'recall': model['recall']
                    },
                    'params': model['best_params']
                }
                for model in self.top_classification_models
            ],
            'regression': [
                {
                    'name': model['name'],
                    'metrics': {
                        'r2_score': model['r2_score'],
                        'mse': model['mse'],
                        'mae': model['mae'],
                        'rmse': model['rmse']
                    },
                    'params': model['best_params']
                }
                for model in self.top_regression_models
            ],
            'timestamp': datetime.now().isoformat()
        }
        
        # Save models
        for i, model in enumerate(self.top_classification_models):
            with open(f'classification_model_top{i+1}.pkl', 'wb') as f:
                pickle.dump(model['model'], f)
        
        for i, model in enumerate(self.top_regression_models):
            with open(f'regression_model_top{i+1}.pkl', 'wb') as f:
                pickle.dump(model['model'], f)
        
        with open('feature_names.pkl', 'wb') as f:
            pickle.dump(self.feature_names, f)
        
        with open('models_info.json', 'w') as f:
            json.dump(models_info, f, indent=2)
        
        print("\n💾 All models saved successfully!")
    
    def load_models(self):
        """Load top 2 models"""
        try:
            self.top_classification_models = []
            self.top_regression_models = []
            
            with open('models_info.json', 'r') as f:
                models_info = json.load(f)
            
            for i in range(2):
                with open(f'models/classification_model_top{i+1}.pkl', 'rb') as f:
                    model = pickle.load(f)
                    self.top_classification_models.append({
                        'model': model,
                        'name': models_info['classification'][i]['name'],
                        **models_info['classification'][i]['metrics']
                    })
                
                with open(f'models/regression_model_top{i+1}.pkl', 'rb') as f:
                    model = pickle.load(f)
                    self.top_regression_models.append({
                        'model': model,
                        'name': models_info['regression'][i]['name'],
                        **models_info['regression'][i]['metrics']
                    })
            
            with open('models/feature_names.pkl', 'rb') as f:
                self.feature_names = pickle.load(f)
            
            print("✅ Top 2 models loaded successfully!")
            return True
        except FileNotFoundError:
            print("❌ Models not found. Please train models first.")
            return False
    
    def predict(self, input_data):
        """Make predictions using both top models"""
        if not self.top_classification_models:
            if not self.load_models():
                return None
        
        input_df = pd.DataFrame([input_data])
        
        for feature in self.feature_names:
            if feature not in input_df.columns:
                input_df[feature] = 0
        
        input_df = input_df[self.feature_names]
        
        predictions = {
            'model1': {},
            'model2': {}
        }
        
        # Model 1 predictions
        class_model1 = self.top_classification_models[0]['model']
        predictions['model1']['name'] = self.top_classification_models[0]['name']
        predictions['model1']['occurrence'] = int(class_model1.predict(input_df)[0])
        predictions['model1']['probability'] = float(class_model1.predict_proba(input_df)[0][1])
        
        if predictions['model1']['occurrence'] == 1:
            reg_model1 = self.top_regression_models[0]['model']
            severity = reg_model1.predict(input_df)[0]
            predictions['model1']['severity'] = float(max(1, min(10, round(severity, 1))))
        else:
            predictions['model1']['severity'] = 0
        
        # Model 2 predictions
        class_model2 = self.top_classification_models[1]['model']
        predictions['model2']['name'] = self.top_classification_models[1]['name']
        predictions['model2']['occurrence'] = int(class_model2.predict(input_df)[0])
        predictions['model2']['probability'] = float(class_model2.predict_proba(input_df)[0][1])
        
        if predictions['model2']['occurrence'] == 1:
            reg_model2 = self.top_regression_models[1]['model']
            severity = reg_model2.predict(input_df)[0]
            predictions['model2']['severity'] = float(max(1, min(10, round(severity, 1))))
        else:
            predictions['model2']['severity'] = 0
        
        return predictions

if __name__ == "__main__":
    predictor = EnhancedMigrainePredictor()
    predictor.train_models()
'''