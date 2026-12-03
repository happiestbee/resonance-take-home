"""Tiny hand-built fixtures. Tests never read the real data/ directory."""
from pathlib import Path

import pandas as pd
import pytest

CLAIM_COLS = ("claim_id,agency_id,payer,patient_id,service_code,date_of_service,submitted_date,units,"
              "auth_id,modifier,frequency_code,original_claim_id,billed_amount")
HISTORY_COLS = CLAIM_COLS + ",status,paid_amount,denial_code,remark"


def write_csv(path: Path, header: str, rows: list[str]) -> Path:
    path.write_text(header + "\n" + "\n".join(rows) + "\n")
    return path


@pytest.fixture
def csv_writer(tmp_path):
    def _write(name: str, header: str, rows: list[str]) -> Path:
        return write_csv(tmp_path / name, header, rows)
    return _write


@pytest.fixture
def history_frame():
    """A small normalized history with outcomes, for split tests (60 PY01 paid, 10 PY01 D03, 1 PY02 D04)."""
    rows = []
    for i in range(60):
        rows.append((f"P{i:03d}", "PY01", "PAID"))
    for i in range(10):
        rows.append((f"L{i:03d}", "PY01", "D03"))
    rows.append(("H000", "PY02", "D04"))
    return pd.DataFrame(rows, columns=["claim_id", "payer_id", "outcome"])
