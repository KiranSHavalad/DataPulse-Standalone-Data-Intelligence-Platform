
import uuid

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    UploadFile
)

from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.dataset import (
    DatasetResponse,
    DatasetListResponse,
    DatasetDeleteResponse
)

from app.services.dataset_service import (
    save_dataset,
    get_datasets,
    get_dataset_by_id,
    delete_dataset
)


router = APIRouter(
    prefix="/datasets",
    tags=["Datasets"]
)


@router.post(
    "/upload",
    response_model=DatasetResponse,
    status_code=201
)
def upload_dataset(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    dataset = save_dataset(db, file)
    return dataset


@router.get(
    "",
    response_model=DatasetListResponse
)
def list_datasets(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db)
):
    total, items = get_datasets(
        db=db,
        skip=skip,
        limit=limit
    )

    return {
        "total": total,
        "items": items
    }


@router.get(
    "/{dataset_id}",
    response_model=DatasetResponse
)
def get_dataset(
    dataset_id: uuid.UUID,
    db: Session = Depends(get_db)
):
    dataset = get_dataset_by_id(
        db=db,
        dataset_id=dataset_id
    )

    if not dataset:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found"
        )

    return dataset


@router.delete(
    "/{dataset_id}",
    response_model=DatasetDeleteResponse
)
def remove_dataset(
    dataset_id: uuid.UUID,
    db: Session = Depends(get_db)
):
    dataset = get_dataset_by_id(
        db=db,
        dataset_id=dataset_id
    )

    if not dataset:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found"
        )

    delete_dataset(db, dataset)

    return {
        "message": "Dataset deleted successfully",
        "dataset_id": dataset_id
    }
