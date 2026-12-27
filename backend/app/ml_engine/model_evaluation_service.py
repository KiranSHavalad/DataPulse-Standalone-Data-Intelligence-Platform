from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    explained_variance_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    precision_score,
    r2_score,
        recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


class ModelEvaluationService:
    @staticmethod
    def classification_metrics(
        y_true: Sequence[Any],
        y_pred: Sequence[Any],
        class_labels: Sequence[Any],
        probabilities: np.ndarray | None = None,
        positive_class: Any | None = None,
    ) -> dict[str, Any]:
        labels = list(class_labels)
        if not labels:
            raise ValueError("Classification evaluation requires class labels")

        precision, recall, f1, support = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0,
        )
        per_class = {
            str(label): {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(labels)
        }

        result: dict[str, Any] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "precision_macro": float(
                precision_score(y_true, y_pred, average="macro", zero_division=0)
            ),
            "recall_macro": float(
                recall_score(y_true, y_pred, average="macro", zero_division=0)
            ),
            "f1_macro": float(
                f1_score(y_true, y_pred, average="macro", zero_division=0)
            ),
            "precision_weighted": float(
                precision_score(
                    y_true, y_pred, average="weighted", zero_division=0
                )
            ),
            "recall_weighted": float(
                recall_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            "f1_weighted": float(
                f1_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            "per_class": per_class,
            "confusion_matrix": confusion_matrix(
                y_true, y_pred, labels=labels
            ).tolist(),
            "classification_report": classification_report(
                y_true,
                y_pred,
                labels=labels,
                output_dict=True,
                zero_division=0,
            ),
            "class_labels": [str(label) for label in labels],
            "positive_class": (
                str(positive_class)
                if positive_class is not None and len(labels) == 2
                else None
            ),
            "roc_auc": None,
            "pr_auc": None,
            "log_loss": None,
            "probability_metrics_unavailable_reason": None,
        }

        if probabilities is None:
            result["probability_metrics_unavailable_reason"] = (
                "The estimator did not provide class probabilities."
            )
            return result

        probabilities = np.asarray(probabilities, dtype=float)
        if probabilities.ndim != 2 or probabilities.shape != (
            len(y_true),
            len(labels),
        ):
            result["probability_metrics_unavailable_reason"] = (
                "Probability output did not match the evaluated classes."
            )
            return result

        try:
            result["log_loss"] = float(
                log_loss(y_true, probabilities, labels=labels)
            )
            if set(np.asarray(y_true).tolist()) != set(labels):
                result["probability_metrics_unavailable_reason"] = (
                    "The evaluation split does not contain every class."
                )
                return result
            if len(labels) == 2:
                selected_positive_class = (
                    labels[-1] if positive_class is None else positive_class
                )
                positive_index = labels.index(selected_positive_class)
                binary_truth = np.asarray(y_true) == selected_positive_class
                positive_probabilities = probabilities[:, positive_index]
                result["positive_class"] = str(selected_positive_class)
                result["roc_auc"] = float(
                    roc_auc_score(binary_truth, positive_probabilities)
                )
                result["pr_auc"] = float(
                    average_precision_score(binary_truth, positive_probabilities)
                )
            else:
                encoded_truth = label_binarize(y_true, classes=labels)
                result["roc_auc"] = float(
                    roc_auc_score(
                        y_true,
                        probabilities,
                        labels=labels,
                        multi_class="ovr",
                        average="macro",
                    )
                )
                result["pr_auc"] = float(
                    average_precision_score(
                        encoded_truth,
                        probabilities,
                        average="macro",
                    )
                )
        except ValueError as exc:
            result["probability_metrics_unavailable_reason"] = str(exc)

        return result

    @staticmethod
    def regression_metrics(
        y_true: Sequence[float],
        y_pred: Sequence[float],
    ) -> dict[str, Any]:
        actual = np.asarray(y_true, dtype=float)
        predicted = np.asarray(y_pred, dtype=float)
        residuals = actual - predicted
        nonzero_targets = actual != 0

        mape = (
            float(
                np.mean(
                    np.abs(
                        residuals[nonzero_targets]
                        / actual[nonzero_targets]
                    )
                )
                * 100
            )
            if nonzero_targets.any()
            else None
        )

        return {
            "mae": float(mean_absolute_error(actual, predicted)),
            "mse": float(mean_squared_error(actual, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(actual, predicted)),
            "explained_variance": float(
                explained_variance_score(actual, predicted)
            ),
            "mape": mape,
            "mape_excluded_zero_targets": int((~nonzero_targets).sum()),
            "residual_statistics": {
                "mean": float(np.mean(residuals)),
                "standard_deviation": float(np.std(residuals)),
                "minimum": float(np.min(residuals)),
                "median": float(np.median(residuals)),
                "maximum": float(np.max(residuals)),
            },
        }
