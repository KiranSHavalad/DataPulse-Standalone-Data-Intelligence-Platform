
import uuid

from sqlalchemy.orm import Session

from app.models.trained_model import TrainedModel


class ModelQueryService:

    @staticmethod
    def list_models(
        db: Session,
        skip: int = 0,
        limit: int = 20,
    ) -> dict:

        query = db.query(TrainedModel)

        total = query.count()

        models = (
            query
            .order_by(TrainedModel.created_at.desc())
            .offset(skip)
            .limit(limit)
            .all()
        )

        return {
            "total": total,
            "items": models,
        }

    @staticmethod
    def get_model(
        db: Session,
        model_id: uuid.UUID,
    ) -> TrainedModel | None:

        return db.query(TrainedModel).filter(
            TrainedModel.id == model_id
        ).first()
