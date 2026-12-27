import hashlib
from typing import Any

import numpy as np
import pandas as pd


class DriftDetection:
    PSI_THRESHOLD = 0.2
    CATEGORY_LIMIT = 50
    MISSING_CATEGORY = "__missing__"

    @classmethod
    def build_baseline(cls, frame: pd.DataFrame) -> dict[str, Any]:
        baseline: dict[str, Any] = {}
        for column in frame.columns:
            series = frame[column]
            if pd.api.types.is_numeric_dtype(series):
                values = pd.to_numeric(series, errors="coerce").to_numpy(
                    dtype=float
                )
                values = values[np.isfinite(values)]
                boundaries = np.unique(
                    np.quantile(values, np.linspace(0, 1, 11))[1:-1]
                ) if len(values) else np.asarray([], dtype=float)
                distribution = cls._histogram_distribution(
                    values,
                    boundaries,
                    total_count=len(series),
                )
                baseline[str(column)] = {
                    "type": "numeric",
                    "boundaries": boundaries.tolist(),
                    "distribution": distribution,
                }
            else:
                counts = cls._category_counts(series)
                ordered = sorted(
                    counts.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )[:cls.CATEGORY_LIMIT]
                total = max(len(series), 1)
                categories = {
                    category: count / total
                    for category, count in ordered
                }
                other = max(0.0, 1.0 - sum(categories.values()))
                baseline[str(column)] = {
                    "type": "categorical",
                    "categories": categories,
                    "other": other,
                }
        return baseline

    @classmethod
    def compare_batch(
        cls,
        frame: pd.DataFrame,
        baseline: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        feature_summary: dict[str, Any] = {"batch_size": len(frame), "features": {}}
        drift_summary: dict[str, Any] = {
            "status": "baseline_unavailable" if not baseline else "available",
            "drift_detected": False,
            "features": {},
        }

        for column in frame.columns:
            name = str(column)
            series = frame[column]
            baseline_feature = (baseline or {}).get(name)
            if baseline_feature and baseline_feature["type"] == "numeric":
                values = pd.to_numeric(series, errors="coerce").to_numpy(
                    dtype=float
                )
                values = values[np.isfinite(values)]
                if len(values):
                    feature_summary["features"][name] = {
                        "type": "numeric",
                        "count": int(len(values)),
                        "missing_count": int(len(series) - len(values)),
                        "mean": float(np.mean(values)),
                        "standard_deviation": float(np.std(values)),
                        "minimum": float(np.min(values)),
                        "maximum": float(np.max(values)),
                    }
                    current = cls._histogram_distribution(
                        values,
                        np.asarray(baseline_feature["boundaries"], dtype=float),
                        total_count=len(series),
                    )
                    cls._add_drift_metrics(
                        drift_summary,
                        name,
                        baseline_feature["distribution"],
                        current,
                    )
                else:
                    feature_summary["features"][name] = {
                        "type": "numeric",
                        "count": 0,
                        "missing_count": int(len(series)),
                    }
                    current = cls._histogram_distribution(
                        values,
                        np.asarray(baseline_feature["boundaries"], dtype=float),
                        total_count=len(series),
                    )
                    cls._add_drift_metrics(
                        drift_summary,
                        name,
                        baseline_feature["distribution"],
                        current,
                    )
            elif baseline_feature and baseline_feature["type"] == "categorical":
                categories = baseline_feature["categories"]
                hashes = cls._category_counts(series)
                total = max(len(series), 1)
                current = [
                    hashes.get(category, 0) / total
                    for category in categories
                ]
                current.append(
                    max(0.0, 1.0 - sum(current))
                )
                expected = list(categories.values()) + [
                    baseline_feature["other"]
                ]
                feature_summary["features"][name] = {
                    "type": "categorical",
                    "count": int(series.notna().sum()),
                    "missing_count": int(series.isna().sum()),
                    "distinct_count": int(series.nunique(dropna=True)),
                }
                cls._add_drift_metrics(
                    drift_summary,
                    name,
                    expected,
                    current,
                )
            else:
                feature_summary["features"][name] = {
                    "type": "unmonitored",
                    "count": int(series.notna().sum()),
                }

        drift_summary["drift_detected"] = any(
            item["drift_detected"]
            for item in drift_summary["features"].values()
        )
        drift_summary["interpretation"] = (
            "Feature drift signals distribution change; it does not by itself "
            "prove model performance degradation."
        )
        return feature_summary, drift_summary

    @staticmethod
    def _category_counts(series: pd.Series) -> dict[str, int]:
        counts: dict[str, int] = {
            DriftDetection.MISSING_CATEGORY: int(series.isna().sum())
        }
        for value in series.dropna():
            fingerprint = hashlib.sha256(
                str(value).encode("utf-8")
            ).hexdigest()
            counts[fingerprint] = counts.get(fingerprint, 0) + 1
        return counts

    @staticmethod
    def _histogram_distribution(
        values: np.ndarray,
        boundaries: np.ndarray,
        total_count: int,
    ) -> list[float]:
        bins = np.concatenate(([-np.inf], boundaries, [np.inf]))
        counts, _ = np.histogram(values, bins=bins)
        total = max(total_count, 1)
        missing = max(0, total_count - len(values))
        return [
            *(counts / total).tolist(),
            missing / total,
        ]

    @classmethod
    def _add_drift_metrics(
        cls,
        summary: dict[str, Any],
        feature: str,
        expected: list[float],
        actual: list[float],
    ) -> None:
        expected_values = np.asarray(expected, dtype=float)
        actual_values = np.asarray(actual, dtype=float)
        epsilon = 1e-6
        psi = float(
            np.sum(
                (actual_values - expected_values)
                * np.log(
                    (actual_values + epsilon)
                    / (expected_values + epsilon)
                )
            )
        )
        ks_approximation = float(
            np.max(
                np.abs(
                    np.cumsum(actual_values)
                    - np.cumsum(expected_values)
                )
            )
        )
        detected = psi >= cls.PSI_THRESHOLD
        summary["features"][feature] = {
            "psi": psi,
            "ks_statistic_binned_approximation": ks_approximation,
            "drift_detected": detected,
        }
        summary["drift_detected"] = (
            summary["drift_detected"] or detected
        )
