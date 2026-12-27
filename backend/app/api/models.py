
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.model_training import (
    ModelTrainingRequest,
    ModelTrainingResponse,
)
from app.services.model_registry_service import ModelRegistryService
from app.services.model_query_service import ModelQueryService
from app.schemas.model_registry import (
    TrainedModelResponse,
    TrainedModelListResponse,
)
from app.schemas.model_prediction import (
    ModelPredictionRequest,
    ModelPredictionResponse,
)
from app.services.model_prediction_service import ModelPredictionService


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
    skip: int = 0,
    limit: int = 20,
    db: Session = Depends(get_db),
):
    if skip < 0 or limit < 1 or limit > 100:
        raise HTTPException(
            status_code=400,
            detail="Invalid pagination parameters"
        )

    result = ModelQueryService.list_models(
        db=db,
        skip=skip,
        limit=limit,
    )

    return result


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

    return {
        "id": str(trained_model.id),
        "dataset_id": str(trained_model.dataset_id),
        "model_name": trained_model.model_name,
        "model_version": trained_model.model_version,
        "problem_type": trained_model.problem_type,
        "target_column": trained_model.target_column,
        "feature_columns": trained_model.feature_columns,
        "metrics": trained_model.metrics,
        "training_rows": trained_model.training_rows,
        "status": trained_model.status,
        "error_message": trained_model.error_message,
        "created_at": trained_model.created_at,
        "trained_at": trained_model.trained_at,
    }
    

@router.post(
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


