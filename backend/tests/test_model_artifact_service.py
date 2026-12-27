
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml_engine.model_artifact_service import (
    ModelArtifactService,
)


def test_save_and_load_model(tmp_path, monkeypatch):

    monkeypatch.setattr(
        ModelArtifactService,
        "ARTIFACT_DIR",
        tmp_path
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression()),
    ])

    X = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45],
    })

    y = [0, 0, 0, 1, 1, 1]

    model.fit(X, y)

    original_predictions = model.predict(X)

    artifact_path = ModelArtifactService.save_model(model)

    assert artifact_path.endswith(".joblib")

    assert tmp_path.exists()

    loaded_model = ModelArtifactService.load_model(
        artifact_path
    )

    loaded_predictions = loaded_model.predict(X)

    assert list(original_predictions) == list(loaded_predictions)


def test_missing_artifact():

    with pytest.raises(FileNotFoundError):

        ModelArtifactService.load_model(
            "missing_model.joblib"
        )


def test_artifact_loader_rejects_paths_outside_artifact_root(tmp_path):
    outside_artifact = tmp_path / "outside.joblib"

    with pytest.raises(ValueError, match="approved directory"):
        ModelArtifactService.load_model(str(outside_artifact))
