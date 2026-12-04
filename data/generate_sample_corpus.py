"""Generate a reproducible 120-page PDF plus CSV and Markdown documents."""

import argparse
import csv
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def generate_corpus(output_dir: Path, pdf_pages: int = 120) -> list[Path]:
    if pdf_pages < 1:
        raise ValueError("pdf_pages must be positive")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / "field_operations.pdf"
    pdf = canvas.Canvas(str(pdf_path), pagesize=letter, invariant=1, pageCompression=0)
    for page in range(1, pdf_pages + 1):
        pdf.setFont("Helvetica-Bold", 14)
        pdf.drawString(72, 740, f"Field operations handbook - page {page}")
        pdf.setFont("Helvetica", 10)
        for line in range(55):
            pdf.drawString(
                72, 710 - line * 11,
                f"Procedure {page:03d}.{line + 1}: Verify customer record, inventory, and ticket status.",
            )
        pdf.showPage()
    pdf.save()
    csv_path = output_dir / "inventory.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sku", "item", "warehouse", "stock"])
        for i in range(1, 25):
            writer.writerow([f"SKU-{i:03d}", f"Field kit {i}", "East" if i % 2 else "West", i * 7])
    md_path = output_dir / "client_playbook.md"
    md_path.write_text(
        "# Client playbook\nVerify identity before accessing a customer record.\n\n"
        "## Escalation\nEscalate priority one tickets to the on-call field lead.\n\n"
        "## Inventory\nCheck warehouse stock before promising delivery.\n",
        encoding="utf-8",
    )
    return [pdf_path, csv_path, md_path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/sample_corpus"))
    parser.add_argument("--pdf-pages", type=int, default=120)
    args = parser.parse_args()
    for path in generate_corpus(args.output, args.pdf_pages):
        print(path)


if __name__ == "__main__":
    main()
