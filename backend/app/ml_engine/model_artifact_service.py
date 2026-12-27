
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
    def save_model(cls, model, model_id=None) -> str:

        cls.ARTIFACT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        model_id = model_id or uuid.uuid4()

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

    @staticmethod
    def load_model(artifact_path: str):

        path = Path(artifact_path).resolve()

        if not path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found: {path}"
            )

        return joblib.load(path)
