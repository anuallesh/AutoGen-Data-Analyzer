"""Read the tables inside a PDF file into a pandas DataFrame."""
import re

import pandas as pd
import pdfplumber

NUMBER = re.compile(r"^[-+]?[$₹]?\s?\d[\d,]*(\.\d+)?%?$")


def _rows(table):
    """Tidy the cells and drop empty rows."""
    rows = [[" ".join(str(cell or "").split()) for cell in row] for row in table]
    return [row for row in rows if any(row)]


def _unique(names):
    """Make sure every column has a different, non-empty name."""
    result = []
    for position, name in enumerate(names, start=1):
        name = name or f"Column {position}"
        candidate, copy = name, 2
        while candidate in result:
            candidate = f"{name} {copy}"
            copy += 1
        result.append(candidate)
    return result


def load_pdf(file):
    """Return the largest table in the PDF. Tables split over pages are joined."""
    tables = []  # each item is [header, data_rows]

    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables():
                rows = _rows(table)
                if not rows or len(rows[0]) < 2:
                    continue

                last = tables[-1] if tables else None
                if last and len(rows[0]) == len(last[0]):
                    if rows[0] == last[0]:  # header repeated on the next page
                        last[1].extend(rows[1:])
                        continue
                    if any(NUMBER.match(cell) for cell in rows[0]):  # no header
                        last[1].extend(rows)
                        continue

                tables.append([rows[0], rows[1:]])

    tables = [table for table in tables if table[1]]
    if not tables:
        raise ValueError(
            "No table was found in this PDF. Only PDFs that contain tables with "
            "borders are supported. Scanned pages and plain text are not supported."
        )

    header, data = max(tables, key=lambda table: len(table[1]) * len(table[0]))
    frame = pd.DataFrame(data, columns=_unique(header))
    return frame.replace("", pd.NA)