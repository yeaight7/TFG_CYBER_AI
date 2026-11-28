import sys

import pytest

from scripts import verify_fixed_test_split


def test_rejects_historical_reference_output_before_loading(monkeypatch, capsys):
    historical_reference = verify_fixed_test_split.HISTORICAL_REFERENCE
    monkeypatch.chdir(historical_reference.parent)
    monkeypatch.setattr(
        sys,
        "argv",
        ["verify_fixed_test_split.py", "--write-reference", historical_reference.name],
    )

    def unexpected_dataset_access():
        pytest.fail("The command accessed the dataset before checking the output path")

    monkeypatch.setattr(verify_fixed_test_split, "list_cicids2017_csv_files", unexpected_dataset_access)

    with pytest.raises(SystemExit) as exc_info:
        verify_fixed_test_split.main()

    assert exc_info.value.code == 1
    assert "historical seed-42 reference is immutable" in capsys.readouterr().out
