
import uuid
from pathlib import Path

import joblib


class ModelArtifactService:

    ARTIFACT_DIR = (
        Path(__file__).resolve().parent
        / "artifacts"
        / "supervised_models"
    )

    @classmethod
    def save_model(cls, model, model_id: uuid.UUID | None = None) -> str:

        cls.ARTIFACT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        model_id = uuid.UUID(str(model_id)) if model_id else uuid.uuid4()

        filename = f"{model_id}.joblib"
        artifact_path = cls.ARTIFACT_DIR / filename

        temporary_path = artifact_path.with_suffix(".tmp")

        try:
            joblib.dump(model, temporary_path)
            temporary_path.replace(artifact_path)

        except Exception:
            if temporary_path.exists():
                temporary_path.unlink()
            raise

        return str(artifact_path)

    @classmethod
    def load_model(cls, artifact_path: str):
        requested_path = Path(artifact_path)
        if not requested_path.is_absolute():
            requested_path = cls.ARTIFACT_DIR / requested_path
        path = requested_path.resolve()
        artifact_root = cls.ARTIFACT_DIR.resolve()
        try:
            path.relative_to(artifact_root)
        except ValueError as exc:
            raise ValueError(
                "Model artifact is outside the approved directory"
            ) from exc

        if path.suffix.lower() != ".joblib":
            raise ValueError("Invalid model artifact format")

        if not path.is_file():
            raise FileNotFoundError("Model artifact not found")

        return joblib.load(path)
