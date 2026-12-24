"""Per-slide reporting in the checkpoint's output order."""
from pathlib import Path

LABELS = ("viable", "fibrosis", "necrosis", "hem", "dying")


def summarize(stem, counts):
    total = sum(counts.values())
    row = {"item": stem + ".png", "total_patches": total,
           "status": "ok" if total else "no_valid_patches"}
    for i, label in enumerate(LABELS):
        row[label + "_count"] = counts[i]
        row[label + "_pct"] = counts[i] / total if total else 0.0
    return row


def write_report(rows, path: Path):
    """Save numeric fractions with an Excel percentage display format."""
    from openpyxl import Workbook

    book = Workbook()
    sheet = book.active
    sheet.title = "Slide composition"
    header = list(summarize("", dict.fromkeys(range(5), 0)))
    sheet.append(header)
    sheet.freeze_panes = "B2"
    for row in rows:
        sheet.append([row[key] for key in header])
        sheet.cell(sheet.max_row, 1).data_type = "s"
        for i, key in enumerate(header, 1):
            if key.endswith("_pct"):
                sheet.cell(sheet.max_row, i).number_format = "0.00%"
    for column in sheet.columns:
        sheet.column_dimensions[column[0].column_letter].width = 32 if column[0].column == 1 else 20
    sheet.auto_filter.ref = sheet.dimensions
    temporary = path.with_suffix(".tmp.xlsx")
    book.save(temporary)
    temporary.replace(path)
