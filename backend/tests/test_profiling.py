from pathlib import Path

from app.services.profiling_service import ProfilingService


def test_dataset_profiling(tmp_path: Path):
    dataset_path = tmp_path / "datapulse_test_customers.csv"
    dataset_path.write_text(
        "customer_id,age,city\n1,34,London\n2,29,Paris\n",
        encoding="utf-8",
    )

    df = ProfilingService.load_dataset(str(dataset_path))

    result = ProfilingService.profile_dataset(df)

    assert result["dataset_summary"]["total_rows"] == 2
    assert result["dataset_summary"]["total_columns"] == 3
    assert result["column_profiles"][1]["column_name"] == "age"
    assert result["column_profiles"][1]["mean"] == 31.5