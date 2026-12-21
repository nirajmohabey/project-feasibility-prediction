from pathlib import Path
import pytest

from pipeline.external import LIMITS, read_projects
from run import load_or_generate_data


def dataset(path: Path, rows=60):
    path.write_text(",".join(LIMITS) + "\n" + "".join(
        f"120,250,5,3,0.75,2,{i % 3}\n" for i in range(rows)), encoding="utf8")
    return path


def test_pipeline_reads_valid_csv(tmp_path):
    p = dataset(tmp_path / "projects.csv")
    frame = load_or_generate_data({"data": {"external_csv": str(p)}}, 42)
    assert frame.shape == (60, 7)


@pytest.mark.parametrize("before,after", [
    ("outcome", "extra,outcome"), ("120,", "nan,"), ("250,", "inf,"),
    ("0.75", "1.1"), (",5,3,", ",5.5,3,"), (",2,1", ",2,3"),
    (",2,1", ",2,1.5"), ("120,", "1"*65 + ","), ("120,", "1"*1025 + ",")
])
def test_invalid_record(tmp_path, before, after):
    path = dataset(tmp_path / "data.csv")
    path.write_text(path.read_text().replace(before, after, 1))
    with pytest.raises(ValueError):
        read_projects(path)


@pytest.mark.parametrize("rows", [0, 59, 40001])
def test_class_or_row_budget(tmp_path, rows):
    with pytest.raises(ValueError):
        read_projects(dataset(tmp_path / "data.csv", rows))
