
import hashlib
import uuid

from pathlib import Path
from sqlalchemy.orm import Session

from fastapi import HTTPException, UploadFile

from app.core.config import settings
from app.models.dataset import Dataset


ALLOWED_EXTENSIONS = {".csv", ".xlsx"}
CHUNK_SIZE = 1024 * 1024


def get_upload_directory() -> Path:
    backend_directory = Path(__file__).resolve().parents[2]

    upload_directory = (
        backend_directory / settings.UPLOAD_DIR
    )

    upload_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    return upload_directory


def validate_extension(filename: str) -> str:
    extension = Path(
        filename.replace("\\", "/")
    ).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only CSV and XLSX files are supported"
        )

    return extension


def save_dataset(
    db: Session,
    file: UploadFile
) -> Dataset:

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required"
        )

    original_filename = Path(
        file.filename.replace("\\", "/")
    ).name

    extension = validate_extension(original_filename)

    dataset_id = uuid.uuid4()

    stored_filename = f"{dataset_id}{extension}"

    upload_directory = get_upload_directory()

    final_path = upload_directory / stored_filename

    temporary_path = upload_directory / f"{stored_filename}.part"

    max_size = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    file_size = 0
    checksum = hashlib.sha256()

    try:
        with temporary_path.open("wb") as destination:

            while True:
                chunk = file.file.read(CHUNK_SIZE)

                if not chunk:
                    break

                file_size += len(chunk)

                if file_size > max_size:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"File exceeds the maximum "
                            f"size of {settings.MAX_UPLOAD_SIZE_MB} MB"
                        )
                    )

                checksum.update(chunk)
                destination.write(chunk)

        if file_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty"
            )

        # Atomically move the completed file into its final name.
        temporary_path.replace(final_path)

        dataset = Dataset(
            id=dataset_id,
            user_id=None,
            filename=original_filename,
            storage_path=str(
                Path(settings.UPLOAD_DIR) / stored_filename
            ),
            file_format=extension.lstrip("."),
            file_size_bytes=file_size,
            checksum_sha256=checksum.hexdigest(),
            status="uploaded"
        )

        db.add(dataset)
        db.commit()
        db.refresh(dataset)

        return dataset

    except Exception:
        db.rollback()

        if temporary_path.exists():
            temporary_path.unlink()

        if final_path.exists():
            final_path.unlink()

        raise


def get_datasets(
    db: Session,
    skip: int = 0,
    limit: int = 20
):
    query = db.query(Dataset)

    total = query.count()

    items = (
        query
        .order_by(Dataset.created_at.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )

    return total, items


def get_dataset_by_id(
    db: Session,
    dataset_id: uuid.UUID
) -> Dataset | None:

    return (
        db.query(Dataset)
        .filter(Dataset.id == dataset_id)
        .first()
    )


def delete_dataset(
    db: Session,
    dataset: Dataset
):
    upload_directory = get_upload_directory().resolve()
    file_path = (
        Path(__file__).resolve().parents[2] / dataset.storage_path
    ).resolve()
    try:
        file_path.relative_to(upload_directory)
    except ValueError as exc:
        raise ValueError(
            "Dataset file is outside the approved upload directory"
        ) from exc

    quarantined_path = None
    if file_path.exists():
        quarantined_path = file_path.with_name(
            f".{file_path.name}.{uuid.uuid4().hex}.deleting"
        )
        file_path.replace(quarantined_path)

    try:
        db.delete(dataset)
        db.commit()
    except Exception:
        db.rollback()
        if quarantined_path and quarantined_path.exists():
            quarantined_path.replace(file_path)
        raise

    if quarantined_path and quarantined_path.exists():
        quarantined_path.unlink()
