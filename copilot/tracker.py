"""Your application tracker (Excel .xlsx or .csv): read for de-duplication, appended only
after you confirm you have applied.

Appending to Excel keeps every existing row, sheet, table and cell style: the new row copies
the formatting of the row above it, a table covering the data is extended by one row, a
backup is saved to ~/.application-copilot/backups first, and the saved file is re-opened
and compared with the original before it replaces your tracker.
"""

import copy
import csv
import datetime as dt
import io
import shutil

from .config import TRACKER_COLUMNS
from .sources import dedupe_keys


class TrackerError(Exception):
    pass


def _norm(value):
    return " ".join(str(value or "").lower().split())


def _find_header(ws, max_scan=20):
    """(header row number, {column name: column index}) for the first row containing our columns."""
    wanted = {_norm(c): c for c in TRACKER_COLUMNS}
    for row in ws.iter_rows(min_row=1, max_row=min(ws.max_row, max_scan)):
        found = {}
        for cell in row:
            name = wanted.get(_norm(cell.value))
            if name and name not in found:
                found[name] = cell.column
        if {"Company", "Role"} <= set(found):
            return row[0].row, found
    return None, {}


def _find_sheet(wb):
    for ws in wb.worksheets:
        header, columns = _find_header(ws)
        if header:
            return ws, header, columns
    raise TrackerError("Could not find a sheet with 'Company' and 'Role' column headers in the tracker.")


def read_rows(path, policy):
    """Tracker rows as dicts keyed by our column names. A missing tracker has no rows."""
    real = policy.check_read(path)
    if not real.exists():
        return []
    if real.suffix.lower() == ".csv":
        text = real.read_text(encoding="utf-8-sig")
        return [{k: (v or "") for k, v in row.items() if k} for row in csv.DictReader(io.StringIO(text))]
    from openpyxl import load_workbook
    wb = load_workbook(io.BytesIO(real.read_bytes()), read_only=False, data_only=True)
    ws, header, columns = _find_sheet(wb)
    rows = []
    for r in range(header + 1, ws.max_row + 1):
        values = {name: ws.cell(r, col).value for name, col in columns.items()}
        if any(v not in (None, "") for v in values.values()):
            rows.append({k: ("" if v is None else v) for k, v in values.items()})
    return rows


def row_keys(row):
    return dedupe_keys({"company": str(row.get("Company", "")), "role": str(row.get("Role", "")),
                        "job_id": str(row.get("Job ID", "") or "")})


def known_keys(rows):
    keys = set()
    for row in rows:
        keys |= row_keys(row)
    return keys


def make_row(job, date=None):
    return {
        "Date Applied": date or dt.date.today(),
        "Company": job.get("company", ""),
        "Role": job.get("role", ""),
        "Job ID": str(job.get("job_id") or ""),
        "Location": job.get("location", ""),
        "Salary Range": job.get("salary", ""),
    }


def _snapshot(wb):
    return {ws.title: [list(r) for r in ws.iter_rows(values_only=True)] for ws in wb.worksheets}


def append_row(path, row, policy, *, now=None):
    """Append one row. Returns {"path", "row_number", "backup"}. Refuses duplicates."""
    real = policy.check_read(path)
    policy.check_tracker_write(path)
    if real.exists() and known_keys(read_rows(path, policy)) & row_keys(row):
        raise TrackerError(f"{row['Company']} - {row['Role']} is already in your tracker.")
    backup = None
    if real.exists():
        stamp = (now or dt.datetime.now()).strftime("%Y%m%d-%H%M%S")
        backup = policy.state_path("backups", f"{real.stem}.{stamp}{real.suffix}")
        shutil.copy2(real, backup)
    if real.suffix.lower() == ".csv":
        return {"path": str(real), "row_number": _append_csv(real, row), "backup": str(backup) if backup else None}
    return {"path": str(real), "row_number": _append_xlsx(real, row), "backup": str(backup) if backup else None}


def _append_csv(real, row):
    values = dict(row, **{"Date Applied": str(row["Date Applied"])})
    if not real.exists() or real.stat().st_size == 0:
        with open(real, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=TRACKER_COLUMNS)
            writer.writeheader()
            writer.writerow(values)
        return 2
    text = real.read_text(encoding="utf-8-sig")
    header = next(csv.reader(io.StringIO(text)))
    with open(real, "a", newline="", encoding="utf-8") as handle:
        if not text.endswith("\n"):
            handle.write("\n")
        csv.writer(handle).writerow([values.get(h.strip(), "") for h in header])
    return len(text.splitlines()) + 1


def _append_xlsx(real, row):
    from openpyxl import Workbook, load_workbook
    from openpyxl.utils import get_column_letter, range_boundaries

    if not real.exists():
        wb = Workbook()
        wb.active.title = "Applications"
        wb.active.append(TRACKER_COLUMNS)
        original = {}
    else:
        original_bytes = real.read_bytes()
        wb = load_workbook(io.BytesIO(original_bytes))
        original = _snapshot(wb)
    ws, header, columns = _find_sheet(wb)
    last = header
    for r in range(ws.max_row, header, -1):
        if any(ws.cell(r, c).value not in (None, "") for c in columns.values()):
            last = r
            break
    new = last + 1
    max_col = max(columns.values())
    for col in range(1, max_col + 1):
        cell = ws.cell(new, col)
        if last > header:
            source = ws.cell(last, col)
            if source.has_style:
                cell._style = copy.copy(source._style)
    for name, col in columns.items():
        value = row.get(name, "")
        if name == "Date Applied" and last > header:
            previous = ws.cell(last, col).value
            if isinstance(value, dt.date) and not isinstance(previous, (dt.date, dt.datetime)):
                value = value.isoformat() if not isinstance(previous, str) else _like(previous, value)
            elif isinstance(value, dt.date) and isinstance(previous, dt.datetime) and not isinstance(value, dt.datetime):
                value = dt.datetime(value.year, value.month, value.day)
        ws.cell(new, col).value = value
    if last > header and ws.row_dimensions[last].height:
        ws.row_dimensions[new].height = ws.row_dimensions[last].height
    for table in ws.tables.values():
        min_c, min_r, max_c, max_r = range_boundaries(table.ref)
        if min_r == header and max_r == last:
            table.ref = f"{get_column_letter(min_c)}{min_r}:{get_column_letter(max_c)}{new}"
            if table.autoFilter is not None:
                table.autoFilter.ref = table.ref
    buffer = io.BytesIO()
    wb.save(buffer)
    data = buffer.getvalue()
    check = _snapshot(load_workbook(io.BytesIO(data)))
    for title, rows in original.items():
        after = check.get(title, [])
        if title != ws.title and after != rows:
            raise TrackerError(f"Safety check failed: sheet {title!r} would change. Tracker not modified.")
        if title == ws.title:
            if after[:last] != rows[:last]:
                raise TrackerError("Safety check failed: existing rows would change. Tracker not modified.")
            if any(any(v not in (None, "") for v in r) for r in rows[new:]) and after[new:] != rows[new:]:
                raise TrackerError("Safety check failed: rows below the table would change. Tracker not modified.")
    with open(real, "wb") as handle:
        handle.write(data)
    return new


def _like(previous, value):
    """Format a date like an existing text date in the tracker (e.g. 12/31/2026 or 2026-12-31)."""
    if "/" in previous:
        return f"{value.month}/{value.day}/{value.year}"
    return value.isoformat()
