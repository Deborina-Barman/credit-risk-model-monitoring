import pytest
from src.data.data_loader import load_raw_data, save_processed, sha256_file


def _csv(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text(",X1,Y\nID,LIMIT_BAL,target\n1,100,0\n2,200,1\n")
    return p


def test_load_uses_header_row(tmp_path):
    df = load_raw_data(_csv(tmp_path), header_row=1)
    assert list(df.columns) == ["ID", "LIMIT_BAL", "target"] and len(df) == 2


def test_missing_file_and_checksum(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw_data(tmp_path / "nope.csv")
    with pytest.raises(ValueError):
        load_raw_data(_csv(tmp_path), expected_sha256="0" * 64)
    p = _csv(tmp_path)
    assert load_raw_data(p, expected_sha256=sha256_file(p)).shape == (2, 3)


def test_refuses_to_write_into_raw(tmp_path):
    df = load_raw_data(_csv(tmp_path))
    with pytest.raises(ValueError):
        save_processed(df, tmp_path / "raw" / "out.csv")
    save_processed(df, tmp_path / "processed" / "out.csv")


def test_real_raw_file_checksum(cfg):
    from src.config import resolve_path
    p = resolve_path(cfg, cfg["paths"]["raw_file"])
    if not p.exists():
        pytest.skip("raw file not present")
    assert sha256_file(p) == cfg["paths"]["raw_sha256"]
