"""Load and normalize the synthetic data pack.

`data/` is strictly read-only: nothing in this module writes to it.
Every anomaly the inspection found (payer aliases, stray whitespace, mixed date
formats, duplicate export rows) is fixed here, so `rules.py` only ever sees clean frames.
Unknown payers or unparseable dates raise instead of being silently coerced.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

PAYER_ALIASES = {
    "PY01": "PY01", "Northwind Health Plan": "PY01", "NORTHWIND HP": "PY01",
    "PY02": "PY02", "Harbor Medicaid Plan": "PY02", "Harbor Medicaid": "PY02",
    "PY03": "PY03", "Summit Care Partners": "PY03", "SUMMIT CARE": "PY03",
}
_ALIASES_CF = {k.casefold(): v for k, v in PAYER_ALIASES.items()}

_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_US = re.compile(r"^\d{2}/\d{2}/\d{4}$")  # the data is always MM/DD/YYYY (first part never > 12)


def read_csv(path: Path) -> pd.DataFrame:
    """Read every column as a string and keep blanks as '' (never NaN)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _strip_all(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        out[col] = out[col].str.strip()
    return out


def parse_dates(series: pd.Series, name: str) -> pd.Series:
    """Parse a column that mixes YYYY-MM-DD and MM/DD/YYYY. Anything else raises."""
    s = series.str.strip()
    iso, us = s.str.match(_ISO), s.str.match(_US)
    bad = s[~(iso | us)]
    if len(bad):
        raise ValueError(f"{name}: {len(bad)} unparseable date(s), e.g. {bad.unique()[:3].tolist()}")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[iso] = pd.to_datetime(s[iso], format="%Y-%m-%d")
    out[us] = pd.to_datetime(s[us], format="%m/%d/%Y")  # raises on impossible dates such as 13/45/2026
    return out


def normalize_claims(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize payer, service code, modifier, dates and numerics for either claims file."""
    df = _strip_all(raw)
    payer_id = df["payer"].str.casefold().map(_ALIASES_CF)
    if payer_id.isna().any():
        raise ValueError(f"unmapped payer value(s): {df.loc[payer_id.isna(), 'payer'].unique().tolist()}")
    df["payer_raw"] = df["payer"]
    df["payer_id"] = payer_id
    df = df.drop(columns="payer")
    df["modifier"] = df["modifier"].str.upper()
    df["date_of_service"] = parse_dates(df["date_of_service"], "date_of_service")
    df["submitted_date"] = parse_dates(df["submitted_date"], "submitted_date")
    df["units"] = df["units"].astype(int)
    df["billed_amount"] = df["billed_amount"].astype(float)
    return df


def load_history(path: Path) -> tuple[pd.DataFrame, int]:
    """Normalized history with exact duplicate export rows removed. Returns (frame, rows_removed)."""
    df = normalize_claims(read_csv(path))
    df["paid_amount"] = df["paid_amount"].astype(float)
    deduped = df.drop_duplicates()
    if deduped["claim_id"].duplicated().any():
        raise ValueError("claim_id appears twice with different content; refusing to guess which row is right")
    paid, denied = deduped["status"] == "paid", deduped["status"] == "denied"
    if not (paid | denied).all():
        raise ValueError("status must be 'paid' or 'denied'")
    if (paid & (deduped["denial_code"] != "")).any() or (denied & (deduped["denial_code"] == "")).any():
        raise ValueError("status and denial_code disagree")
    deduped = deduped.assign(outcome=deduped["denial_code"].where(denied, "PAID")).reset_index(drop=True)
    return deduped, len(df) - len(deduped)


def load_to_check(path: Path) -> pd.DataFrame:
    df = normalize_claims(read_csv(path))
    if df["claim_id"].duplicated().any():
        raise ValueError("claims_to_check has duplicate claim_id values")
    return df.reset_index(drop=True)


def load_evv(path: Path) -> pd.DataFrame:
    """One row per visit. A visit belongs to the date the caregiver clocked in, even past midnight."""
    df = _strip_all(read_csv(path))
    df["clock_in"] = pd.to_datetime(df["clock_in"], format="%Y-%m-%d %H:%M")
    df["clock_out"] = pd.to_datetime(df["clock_out"], format="%Y-%m-%d %H:%M")
    df["minutes"] = ((df["clock_out"] - df["clock_in"]).dt.total_seconds() / 60).round().astype(int)
    if (df["minutes"] <= 0).any():
        raise ValueError("EVV visit with clock_out <= clock_in")
    df["dos"] = df["clock_in"].dt.normalize()
    df["verified"] = df["verification_status"] == "verified"
    return df


def aggregate_evv(visits: pd.DataFrame) -> pd.DataFrame:
    """One row per (patient, service, clock-in date). Same-day visits are added together;
    only verified time counts as evidence (rejected and manual_edit_pending do not)."""
    v = visits.assign(verified_minutes=visits["minutes"].where(visits["verified"], 0))
    out = v.groupby(["patient_id", "service_code", "dos"], as_index=False).agg(
        n_visits=("visit_id", "size"),
        minutes_all=("minutes", "sum"),
        verified_minutes=("verified_minutes", "sum"),
        any_verified=("verified", "any"),
        statuses=("verification_status", lambda s: ",".join(sorted(set(s)))),
    )
    return out


def load_auths(path: Path) -> pd.DataFrame:
    df = _strip_all(read_csv(path))
    if not df["payer_id"].isin(["PY01", "PY02", "PY03"]).all():
        raise ValueError("authorizations contain an unknown payer_id")
    df["start_date"] = parse_dates(df["start_date"], "start_date")
    df["end_date"] = parse_dates(df["end_date"], "end_date")
    df["units_authorized"] = df["units_authorized"].astype(int)
    if df["auth_id"].duplicated().any():
        raise ValueError("duplicate auth_id in authorizations")
    return df


# --- payer manuals and bulletins, split into citable sections -----------------------------

@dataclass
class Section:
    source_id: str      # what the LLM must cite, e.g. "PY01 manual §4.3" or "PY02 bulletin 2026-08"
    payer_id: str
    doc_type: str       # "manual" | "bulletin"
    title: str
    text: str


@dataclass
class PolicyDoc:
    payer_id: str
    doc_type: str
    name: str           # file name
    text: str           # full markdown, used verbatim in prompts
    sections: list[Section] = field(default_factory=list)


_HEADING = re.compile(r"^##\s+(.*\S)\s*$")
_NUMBERED = re.compile(r"^(?:Section\s+)?(\d+(?:\.\d+)*)[:\s]\s*(.*)$")
_PARAGRAPH = re.compile(r"^(\d+\.\d+)\s+(.*)$")


def parse_policy_doc(text: str, payer_id: str, doc_type: str, name: str) -> PolicyDoc:
    doc = PolicyDoc(payer_id=payer_id, doc_type=doc_type, name=name, text=text)
    if doc_type == "bulletin":
        issue = re.search(r"(\d{4}-\d{2})", name)
        title = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), name)
        doc.sections.append(Section(f"{payer_id} bulletin {issue.group(1) if issue else name}",
                                    payer_id, doc_type, title, text.strip()))
        return doc

    current: tuple[str, list[str]] | None = None
    blocks: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            current = (m.group(1), [])
            blocks.append(current)
        elif current is not None:
            current[1].append(line)

    for heading, body in blocks:
        body_text = "\n".join(body).strip()
        num = _NUMBERED.match(heading)
        if num:
            sid, title = f"{payer_id} manual §{num.group(1)}", num.group(2) or heading
        else:
            sid, title = f"{payer_id} manual: {heading}", heading
        doc.sections.append(Section(sid, payer_id, doc_type, title, body_text))
        for line in body:  # numbered paragraphs (Summit 9.1 ... 9.5) are individually citable
            p = _PARAGRAPH.match(line.strip())
            if p:
                doc.sections.append(Section(f"{payer_id} manual §{p.group(1)}", payer_id, doc_type,
                                            title, line.strip()))
    return doc


def load_policy_docs(payers_dir: Path) -> list[PolicyDoc]:
    docs = []
    for path in sorted(payers_dir.glob("PY0*.md")):
        payer_id = path.name[:4]
        doc_type = "bulletin" if "bulletin" in path.name else "manual"
        docs.append(parse_policy_doc(path.read_text(), payer_id, doc_type, path.name))
    return docs


def all_sections(docs: list[PolicyDoc]) -> list[Section]:
    return [s for d in docs for s in d.sections]


def load_reference(data_dir: Path = DATA_DIR) -> dict[str, str]:
    """The two help articles that go into the LLM prompt verbatim."""
    return {"billing_basics": (data_dir / "billing_basics.md").read_text().strip(),
            "denial_codes": (data_dir / "denial_codes.md").read_text().strip()}


# --- everything together -------------------------------------------------------------------

@dataclass
class DataPack:
    history: pd.DataFrame
    to_check: pd.DataFrame
    evv_visits: pd.DataFrame
    evv_days: pd.DataFrame
    auths: pd.DataFrame
    docs: list[PolicyDoc]
    history_rows_raw: int
    history_dups_removed: int
    reference: dict[str, str] = field(default_factory=dict)


def load_all(data_dir: Path = DATA_DIR) -> DataPack:
    history, removed = load_history(data_dir / "claims_history.csv")
    visits = load_evv(data_dir / "evv_visits.csv")
    return DataPack(
        history=history,
        to_check=load_to_check(data_dir / "claims_to_check.csv"),
        evv_visits=visits,
        evv_days=aggregate_evv(visits),
        auths=load_auths(data_dir / "authorizations.csv"),
        docs=load_policy_docs(data_dir / "payers"),
        history_rows_raw=len(history) + removed,
        history_dups_removed=removed,
        reference=load_reference(data_dir),
    )
