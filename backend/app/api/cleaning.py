
from pathlib import Path
from uuid import UUID, uuid4

# import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from app.models.cleaning_job import CleaningJob
from app.database.session import get_db
from app.models.dataset import Dataset
from app.schemas.cleaning import (
    CleaningPreviewRequest,
    CleaningPreviewResponse,
)
from app.services.profiling_service import ProfilingService
from app.services.cleaning_service import CleaningService
from app.core.config import settings
from math import ceil

from app.schemas.cleaning_history import (
    # CleaningJobHistoryItem,
    CleaningJobHistoryResponse,
)
from app.services.cleaning_validation_service import (
    CleaningValidationService
)


router = APIRouter(
    prefix="/datasets",
    tags=["Dataset Cleaning"]
)


def get_dataset_or_404(dataset_id: str, db: Session):
    try:
        parsed_id = UUID(dataset_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid dataset ID."
        )

    dataset = db.query(Dataset).filter(
        Dataset.id == parsed_id
    ).first()

    if not dataset:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found."
        )

    if not Path(dataset.storage_path).is_file():
        raise HTTPException(
            status_code=404,
            detail="Original dataset file not found."
        )

    return dataset


def run_cleaning(dataset: Dataset, operations: list):
    df = ProfilingService.load_dataset(dataset.storage_path)

    # Preserve original dataset for quality comparison
    original_df = df.copy(deep=True)

    operation_data = [
        operation.model_dump()
        for operation in operations
    ]

    result = CleaningService.preview_cleaning(
        df,
        operation_data
    )

    # Compare original and cleaned datasets
    validation = CleaningValidationService.validate_cleaning(
        original_df,
        result["cleaned_dataframe"]
    )

    result["validation"] = validation

    return result


@router.post(
    "/{dataset_id}/clean/preview",
    response_model=CleaningPreviewResponse
)
def preview_cleaning(
    dataset_id: str,
    request: CleaningPreviewRequest,
    db: Session = Depends(get_db)
):
    dataset = get_dataset_or_404(dataset_id, db)
    print("RECEIVED OPERATIONS:")
    print(request.operations)

    print("OPERATIONS COUNT:")
    print(len(request.operations))

    try:
        result = run_cleaning(
            dataset,
            request.operations
        )

        return {
            "original_rows": result["original_rows"],
            "cleaned_rows": result["cleaned_rows"],
            "rows_removed": result["rows_removed"],
            "original_columns": result["original_columns"],
            "cleaned_columns": result["cleaned_columns"],
            "changes": result["changes"],
            "preview": result["preview"],
            "validation": result["validation"]
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )


@router.post("/{dataset_id}/clean/export")
def export_cleaned_dataset(
    dataset_id: str,
    request: CleaningPreviewRequest,
    db: Session = Depends(get_db)
):
    dataset = get_dataset_or_404(dataset_id, db)

    export_path = None

    try:
        result = run_cleaning(
            dataset,
            request.operations
        )

        cleaned_df = result["cleaned_dataframe"]

        export_dir = Path(settings.UPLOAD_DIR).parent / "cleaned"
        export_dir.mkdir(parents=True, exist_ok=True)

        export_path = export_dir / f"{uuid4().hex}.csv"

        cleaned_df.to_csv(
            export_path,
            index=False
        )

        operation_data = [
            operation.model_dump()
            for operation in request.operations
        ]

        cleaning_job = CleaningJob(
            dataset_id=dataset.id,
            operations=operation_data,
            original_rows=result["original_rows"],
            cleaned_rows=result["cleaned_rows"],
            rows_removed=result["rows_removed"],
            original_columns=result["original_columns"],
            cleaned_columns=result["cleaned_columns"],
            output_file_path=str(export_path),
            status="completed"
        )

        db.add(cleaning_job)
        db.commit()
        db.refresh(cleaning_job)

        return FileResponse(
            path=export_path,
            media_type="text/csv",
            filename=f"datapulse_cleaned_{dataset.id}.csv"
        )

    except ValueError as exc:
        if export_path and export_path.exists():
            export_path.unlink()

        db.rollback()

        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except Exception:
        if export_path and export_path.exists():
            export_path.unlink()

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail="Failed to export cleaned dataset."
        )
        
        
@router.get(
    "/{dataset_id}/cleaning-jobs",
    response_model=CleaningJobHistoryResponse
)
def get_cleaning_history(
    dataset_id: str,
    page: int = 1,
    page_size: int = 10,
    db: Session = Depends(get_db)
):
    try:
        parsed_id = UUID(dataset_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid dataset ID."
        )

    dataset = db.query(Dataset).filter(
        Dataset.id == parsed_id
    ).first()

    if not dataset:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found."
        )

    if page < 1:
        raise HTTPException(
            status_code=400,
            detail="Page must be greater than or equal to 1."
        )

    if page_size < 1 or page_size > 100:
        raise HTTPException(
            status_code=400,
            detail="Page size must be between 1 and 100."
        )

    query = db.query(CleaningJob).filter(
        CleaningJob.dataset_id == parsed_id
    )

    total = query.count()

    jobs = (
        query
        .order_by(CleaningJob.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    items = [
        {
            "id": job.id,
            "dataset_id": job.dataset_id,
            "operations": job.operations,
            "original_rows": job.original_rows,
            "cleaned_rows": job.cleaned_rows,
            "rows_removed": job.rows_removed,
            "original_columns": job.original_columns,
            "cleaned_columns": job.cleaned_columns,
            "output_filename": Path(job.output_file_path).name,
            "status": job.status,
            "created_at": job.created_at,
        }
        for job in jobs
    ]

    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": ceil(total / page_size) if total else 0,
        "items": items,
    }


@router.get("/cleaning-jobs/{job_id}")
def get_cleaning_job_details(
    job_id: str,
    db: Session = Depends(get_db)
):
    try:
        parsed_id = UUID(job_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid cleaning job ID."
        )

    job = db.query(CleaningJob).filter(
        CleaningJob.id == parsed_id
    ).first()

    if not job:
        raise HTTPException(
            status_code=404,
            detail="Cleaning job not found."
        )

    return {
        "id": job.id,
        "dataset_id": job.dataset_id,
        "operations": job.operations,
        "original_rows": job.original_rows,
        "cleaned_rows": job.cleaned_rows,
        "rows_removed": job.rows_removed,
        "original_columns": job.original_columns,
        "cleaned_columns": job.cleaned_columns,
        "output_filename": Path(job.output_file_path).name,
        "status": job.status,
        "created_at": job.created_at,
    }
    
    
@router.get("/cleaning-jobs/{job_id}/download")
def download_cleaned_dataset(
    job_id: str,
    db: Session = Depends(get_db)
):
    try:
        parsed_id = UUID(job_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid cleaning job ID."
        )

    job = db.query(CleaningJob).filter(
        CleaningJob.id == parsed_id
    ).first()

    if not job:
        raise HTTPException(
            status_code=404,
            detail="Cleaning job not found."
        )

    file_path = Path(job.output_file_path)

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Cleaned dataset file no longer exists."
        )

    return FileResponse(
        path=file_path,
        media_type="text/csv",
        filename=f"datapulse_cleaned_{job.dataset_id}.csv"
    )
 
    
@router.delete("/cleaning-jobs/{job_id}")
def delete_cleaning_job(
    job_id: str,
    db: Session = Depends(get_db)
):
    try:
        parsed_id = UUID(job_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid cleaning job ID."
        )

    job = db.query(CleaningJob).filter(
        CleaningJob.id == parsed_id
    ).first()

    if not job:
        raise HTTPException(
            status_code=404,
            detail="Cleaning job not found."
        )

    file_path = Path(job.output_file_path)

    try:
        # Delete the database record first.
        db.delete(job)
        db.commit()

        # Delete the exported CSV after successful commit.
        if file_path.exists():
            file_path.unlink()

        return {
            "message": "Cleaning job deleted successfully.",
            "job_id": str(parsed_id),
            "file_deleted": not file_path.exists()
        }

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to delete cleaning job."
        )