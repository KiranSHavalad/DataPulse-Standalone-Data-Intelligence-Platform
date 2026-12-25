
import pandas as pd


class ExplainabilityService:

    @staticmethod
    def explain_predictions(
        features: pd.DataFrame,
        ml_result: dict,
        top_n: int = 3
    ) -> dict:

        if not ml_result or ml_result.get("status") == "skipped":
            return ml_result

        explained_result = {
            **ml_result,
            "predictions": []
        }

        # Calculate typical values and feature dispersion.
        medians = features.median()
        iqrs = features.quantile(0.75) - features.quantile(0.25)
        standard_deviations = features.std()

        for prediction in ml_result["predictions"]:
            updated_prediction = dict(prediction)
            explanations = []

            if prediction["prediction"] == "anomaly":
                row_index = prediction["row_index"]

                if row_index in features.index:
                    row = features.loc[row_index]

                    for column in features.columns:
                        value = row[column]
                        median = medians[column]
                        iqr = iqrs[column]

                        if pd.isna(value) or pd.isna(median):
                            continue

                        # Use IQR for robust deviation measurement.
                        scale = iqr / 1.349

                        if pd.isna(scale) or scale == 0:
                            scale = standard_deviations[column]

                        if pd.isna(scale) or scale == 0:
                            continue

                        deviation = abs(value - median) / scale

                        if deviation > 0:
                            explanations.append({
                                "feature": str(column),
                                "observed_value": float(value),
                                "typical_value": float(median),
                                "deviation_score": round(float(deviation), 3)
                            })

                explanations.sort(
                    key=lambda item: item["deviation_score"],
                    reverse=True
                )

                explanations = explanations[:top_n]

            updated_prediction["explanation"] = explanations
            explained_result["predictions"].append(updated_prediction)

        return explained_result
