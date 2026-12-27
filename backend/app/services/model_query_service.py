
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

    @staticmethod
    def list_versions(
        db: Session,
        model: TrainedModel,
        skip: int = 0,
        limit: int = 20,
    ) -> tuple[int, list[TrainedModel]]:
        query = db.query(TrainedModel).filter(
            TrainedModel.dataset_id == model.dataset_id,
            TrainedModel.model_name == model.model_name,
        )
        total = query.count()
        items = (
            query.order_by(TrainedModel.created_at.desc())
            .offset(skip)
            .limit(limit)
            .all()
        )
        return total, items
