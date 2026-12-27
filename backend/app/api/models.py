
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.model_training import (
    ModelTrainingRequest,
    ModelTrainingResponse,
)
from app.services.model_registry_service import ModelRegistryService
from app.services.model_query_service import ModelQueryService
from app.schemas.model_registry import (
    ModelDeleteResponse,
    TrainedModelResponse,
    TrainedModelListResponse,
)
from app.schemas.model_prediction import (
    ModelFeedbackRequest,
    ModelPredictionHistoryItem,
    ModelPredictionHistoryResponse,
    ModelPredictionRequest,
    ModelPredictionResponse,
)
from app.services.model_prediction_service import ModelPredictionService
from app.services.model_monitoring_service import ModelMonitoringService


router = APIRouter(
    prefix="/datasets",
    tags=["Model Training"]
)

models_router = APIRouter(
    prefix="/models",
    tags=["Models"]
)


@router.post(
    "/{dataset_id}/train",
    response_model=ModelTrainingResponse,
    status_code=201
)
def train_dataset_model(
    dataset_id: uuid.UUID,
    request: ModelTrainingRequest,
    db: Session = Depends(get_db),
):
    try:
        result = ModelRegistryService.train_and_register(
            db=db,
            dataset_id=dataset_id,
            target_column=request.target_column,
            problem_type=request.problem_type,
            selection_metric=request.selection_metric,
            tune_threshold=request.tune_threshold,
            positive_class=request.positive_class,
        )

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc)
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Model training failed"
        ) from exc
        
        
@models_router.get(
    "",
    response_model=TrainedModelListResponse
)
def list_trained_models(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    result = ModelQueryService.list_models(
        db=db,
        skip=skip,
        limit=limit,
    )

    return result


@models_router.get(
    "/{model_id}/versions",
    response_model=TrainedModelListResponse,
)
def list_model_versions(
    model_id: uuid.UUID,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    model = ModelQueryService.get_model(db, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Trained model not found")
    total, items = ModelQueryService.list_versions(
        db,
        model,
        skip=skip,
        limit=limit,
    )
    return {"total": total, "items": items}


@models_router.get(
    "/{model_id}",
    response_model=TrainedModelResponse
)
def get_trained_model(
    model_id: uuid.UUID,
    db: Session = Depends(get_db),
):
    trained_model = ModelQueryService.get_model(
        db=db,
        model_id=model_id,
    )

    if not trained_model:
        raise HTTPException(
            status_code=404,
            detail="Trained model not found"
        )

    return trained_model


@router.post(
    "/{model_id}/predict",
    response_model=ModelPredictionResponse,
    deprecated=True,
)
@models_router.post(
    "/{model_id}/predict",
    response_model=ModelPredictionResponse
)
def predict_with_model(
    model_id: uuid.UUID,
    request: ModelPredictionRequest,
    db: Session = Depends(get_db),
):
    try:
        result = ModelPredictionService.predict(
            db=db,
            model_id=model_id,
            records=request.records,
            decision_threshold=request.decision_threshold,
        )

        return result

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Model artifact not found"
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        ) from exc


@models_router.post(
    "/{model_id}/activate",
    response_model=TrainedModelResponse,
)
def activate_model(
    model_id: uuid.UUID,
    db: Session = Depends(get_db),
):
    try:
        model = ModelRegistryService.set_active(db, model_id, active=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if model is None:
        raise HTTPException(status_code=404, detail="Trained model not found")
    return model


@models_router.post(
    "/{model_id}/deactivate",
    response_model=TrainedModelResponse,
)
def deactivate_model(
    model_id: uuid.UUID,
    db: Session = Depends(get_db),
):
    try:
        model = ModelRegistryService.set_active(db, model_id, active=False)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if model is None:
        raise HTTPException(status_code=404, detail="Trained model not found")
    return model


@models_router.delete(
    "/{model_id}",
    response_model=ModelDeleteResponse,
)
def delete_model(
    model_id: uuid.UUID,
    db: Session = Depends(get_db),
):
    try:
        deleted = ModelRegistryService.delete_model(db, model_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Trained model not found")
    return {"message": "Model deleted successfully", "model_id": model_id}


@models_router.get(
    "/{model_id}/monitoring/history",
    response_model=ModelPredictionHistoryResponse,
)
def list_model_monitoring_history(
    model_id: uuid.UUID,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    if ModelQueryService.get_model(db, model_id) is None:
        raise HTTPException(status_code=404, detail="Trained model not found")
    total, items = ModelMonitoringService.list_history(
        db,
        model_id=model_id,
        skip=skip,
        limit=limit,
    )
    return {"total": total, "items": items}


@models_router.post(
    "/{model_id}/monitoring/history/{event_id}/feedback",
    response_model=ModelPredictionHistoryItem,
)
def submit_model_feedback(
    model_id: uuid.UUID,
    event_id: uuid.UUID,
    request: ModelFeedbackRequest,
    db: Session = Depends(get_db),
):
    model = ModelQueryService.get_model(db, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Trained model not found")
    try:
        event = ModelMonitoringService.add_actual_values(
            db,
            model,
            event_id,
            request.actual_values,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if event is None:
        raise HTTPException(
            status_code=404,
            detail="Prediction history entry not found",
        )
    return event


