from io import BytesIO
import zipfile

import pandas as pd
import pytest
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import data_preparation
from data_preparation import (
    inspect_document_archive,
    inspect_image_archive,
    prepare_table,
    read_uploaded_raw,
    suggest_column_names,
    validate_column_names,
)


def make_zip_archive(entries):
    archive_buffer = BytesIO()
    with zipfile.ZipFile(archive_buffer, "w") as archive:
        for name, content in entries:
            archive.writestr(name, content)
    return archive_buffer.getvalue()


def png_bytes(color="red"):
    image_buffer = BytesIO()
    Image.new("RGB", (8, 6), color=color).save(image_buffer, format="PNG")
    return image_buffer.getvalue()


def blank_pdf_bytes(page_count=1):
    pdf_buffer = BytesIO()
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=300, height=400)
    writer.write(pdf_buffer)
    return pdf_buffer.getvalue()


def text_pdf_bytes(text):
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=400)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
    })
    content = DecodedStreamObject()
    content.set_data(
        b"BT /F1 12 Tf 72 720 Td (" + text.encode("ascii") + b") Tj ET"
    )
    page[NameObject("/Contents")] = content
    pdf_buffer = BytesIO()
    writer.write(pdf_buffer)
    return pdf_buffer.getvalue()


def test_suggest_column_names_makes_blank_and_duplicate_headings_usable():
    assert suggest_column_names([" Region ", "region", "", None]) == [
        "Region",
        "region_2",
        "column_3",
        "column_4",
    ]


def test_validate_column_names_rejects_empty_and_case_insensitive_duplicates():
    assert validate_column_names(["name", ""]) == "Every output column needs a name."
    assert "unique" in validate_column_names(["Region", "region"])
    assert validate_column_names(["region", "amount"]) is None


def test_prepare_table_removes_only_selected_empty_or_duplicate_rows_and_columns():
    frame = pd.DataFrame({
        "name": ["A", "A", None, "B"],
        "unused": [None, None, None, None],
        "amount": [1, 1, None, 2],
    })

    prepared, removed = prepare_table(
        frame,
        ["Name", "Unused", "Amount"],
        remove_empty_rows=True,
        remove_empty_columns=True,
        remove_duplicate_rows=True,
    )

    assert prepared.to_dict("records") == [
        {"Name": "A", "Amount": 1},
        {"Name": "B", "Amount": 2},
    ]
    assert removed == {
        "empty_rows": 1,
        "empty_columns": 1,
        "duplicate_rows": 1,
    }


def test_prepare_table_rejects_duplicate_output_headers():
    with pytest.raises(ValueError, match="unique"):
        prepare_table(
            pd.DataFrame({"a": [1], "b": [2]}),
            ["Value", "value"],
            remove_empty_rows=False,
            remove_empty_columns=False,
            remove_duplicate_rows=False,
        )


def test_read_uploaded_raw_uses_selected_delimiter_and_csv_encoding():
    frame, encoding = read_uploaded_raw(
        b"name;amount\nA;1\n",
        "records.csv",
        delimiter=";",
        encoding="utf-8-sig",
    )

    assert frame.iloc[0].tolist() == ["name", "amount"]
    assert frame.iloc[1].tolist() == ["A", "1"]
    assert encoding == "utf-8-sig"


def test_read_uploaded_raw_reads_selected_excel_sheet():
    workbook = BytesIO()
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        pd.DataFrame([["Title"], ["name", "amount"], ["A", 3]]).to_excel(
            writer,
            sheet_name="Records",
            header=False,
            index=False,
        )
        pd.DataFrame([["other"]]).to_excel(
            writer,
            sheet_name="Notes",
            header=False,
            index=False,
        )

    frame, description = read_uploaded_raw(
        workbook.getvalue(),
        "records.xlsx",
        sheet_name="Records",
    )

    assert frame.iloc[0, 0] == "Title"
    assert frame.iloc[1].tolist() == ["name", "amount"]
    assert description == "Excel workbook"


def test_inspect_image_archive_reports_dimensions_labels_and_exact_duplicates():
    image = png_bytes()
    archive = make_zip_archive([
        ("dataset/cats/one.png", image),
        ("dataset/dogs/two.png", png_bytes("blue")),
        ("dataset/cats/copy.png", image),
        ("notes.txt", b"not an image"),
    ])

    manifest = inspect_image_archive(archive, infer_parent_labels=True)

    assert len(manifest) == 3
    assert manifest["image_status"].tolist() == ["Ready", "Ready", "Ready"]
    assert manifest["inferred_label"].tolist() == ["cats", "dogs", "cats"]
    assert manifest["label"].tolist() == ["cats", "dogs", "cats"]
    assert manifest["width"].tolist() == [8, 8, 8]
    assert manifest["height"].tolist() == [6, 6, 6]
    assert manifest["is_duplicate"].tolist() == [True, False, True]


def test_inspect_image_archive_marks_corrupt_image_and_leaves_unlabeled_when_requested():
    archive = make_zip_archive([
        ("class_a/corrupt.png", b"not really an image"),
        ("class_b/good.png", png_bytes()),
    ])

    manifest = inspect_image_archive(archive, infer_parent_labels=False)

    assert manifest["label"].tolist() == ["", ""]
    assert manifest["image_status"].tolist() == ["Unreadable image", "Ready"]
    assert bool(manifest.iloc[0]["image_note"])


@pytest.mark.parametrize(
    "unsafe_path",
    ["../outside.png", "/absolute.png"],
)
def test_inspect_image_archive_rejects_unsafe_zip_paths(unsafe_path):
    archive = make_zip_archive([(unsafe_path, png_bytes())])

    with pytest.raises(ValueError, match="unsafe file path"):
        inspect_image_archive(archive)


def test_inspect_image_archive_marks_files_over_size_limit_without_reading_them(
    monkeypatch,
):
    monkeypatch.setattr(data_preparation, "MAX_IMAGE_BYTES", 4)
    archive = make_zip_archive([("large.png", png_bytes())])

    manifest = inspect_image_archive(archive)

    assert manifest.iloc[0]["image_status"] == "Too large to inspect"
    assert "inspection limit" in manifest.iloc[0]["image_note"]


def test_inspect_image_archive_rejects_non_zip_or_archive_without_images():
    with pytest.raises(ValueError, match="valid ZIP"):
        inspect_image_archive(b"not a zip")
    with pytest.raises(ValueError, match="No supported image"):
        inspect_image_archive(make_zip_archive([("readme.txt", b"notes")]))


def test_inspect_document_archive_extracts_text_and_marks_exact_duplicates():
    archive = make_zip_archive([
        ("reviews/positive/one.txt", b"Great service."),
        ("reviews/negative/two.md", b"Needs improvement."),
        ("reviews/positive/copy.txt", b"Great service."),
        ("ignored.csv", b"not a document"),
    ])

    manifest = inspect_document_archive(archive, infer_parent_labels=True)

    assert manifest["status"].tolist() == ["Ready", "Ready", "Ready"]
    assert manifest["label"].tolist() == ["positive", "negative", "positive"]
    assert manifest["extracted_text"].tolist() == [
        "Great service.",
        "Needs improvement.",
        "Great service.",
    ]
    assert manifest["is_duplicate"].tolist() == [True, False, True]
    assert manifest["file_type"].tolist() == ["txt", "md", "txt"]


def test_inspect_document_archive_recognizes_pdf_without_selectable_text():
    archive = make_zip_archive([
        ("scanned/report.pdf", blank_pdf_bytes(page_count=2)),
    ])

    manifest = inspect_document_archive(archive)

    assert manifest.iloc[0]["page_count"] == 2
    assert manifest.iloc[0]["status"] == "No selectable text"
    assert "scanned" in manifest.iloc[0]["note"]


def test_inspect_document_archive_extracts_selectable_pdf_text():
    archive = make_zip_archive([
        ("reports/summary.pdf", text_pdf_bytes("Quarterly results")),
    ])

    manifest = inspect_document_archive(archive)

    assert manifest.iloc[0]["status"] == "Ready"
    assert manifest.iloc[0]["page_count"] == 1
    assert "Quarterly results" in manifest.iloc[0]["extracted_text"]


def test_inspect_document_archive_reports_malformed_pdf_without_aborting():
    archive = make_zip_archive([
        ("broken.pdf", b"not a valid PDF"),
        ("readable.txt", b"Still readable."),
    ])

    manifest = inspect_document_archive(archive)

    assert manifest["status"].tolist() == [
        "Unreadable document",
        "Ready",
    ]
    assert manifest.iloc[0]["note"]


def test_inspect_document_archive_caps_total_extracted_text(monkeypatch):
    monkeypatch.setattr(
        data_preparation,
        "MAX_ARCHIVE_EXTRACTED_CHARACTERS",
        4,
    )
    archive = make_zip_archive([
        ("one.txt", b"first"),
        ("two.txt", b"second"),
    ])

    manifest = inspect_document_archive(archive)

    assert manifest.iloc[0]["extracted_text"] == "firs"
    assert "shortened" in manifest.iloc[0]["note"]
    assert manifest.iloc[1]["status"] == "Extraction limit reached"
    assert manifest.iloc[1]["extracted_text"] == ""


@pytest.mark.parametrize(
    "unsafe_path",
    ["../outside.txt", "/absolute.pdf"],
)
def test_inspect_document_archive_rejects_unsafe_paths(unsafe_path):
    archive = make_zip_archive([(unsafe_path, b"text")])

    with pytest.raises(ValueError, match="unsafe file path"):
        inspect_document_archive(archive)


def test_inspect_document_archive_rejects_missing_supported_files():
    with pytest.raises(ValueError, match="valid ZIP"):
        inspect_document_archive(b"not a zip")
    with pytest.raises(ValueError, match="No supported text or PDF"):
        inspect_document_archive(make_zip_archive([("image.png", png_bytes())]))
