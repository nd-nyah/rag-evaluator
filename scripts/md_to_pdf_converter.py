from pathlib import Path
import markdown
from weasyprint import HTML


def convert_md_to_pdf(md_path: Path):
    if not md_path.exists():
        raise FileNotFoundError(f"{md_path} not found")

    # Read markdown
    md_text = md_path.read_text(encoding="utf-8")

    # Convert markdown -> HTML
    html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])

    # Wrap in HTML template
    html = f"""
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 40px;
                line-height: 1.5;
            }}
            h1, h2, h3 {{
                color: #222;
            }}
            code {{
                background: #f4f4f4;
                padding: 2px 4px;
            }}
            pre {{
                background: #f4f4f4;
                padding: 10px;
                overflow-x: auto;
            }}
        </style>
    </head>
    <body>
        {html_body}
    </body>
    </html>
    """

    pdf_path = md_path.with_suffix(".pdf")

    # Render PDF
    HTML(string=html, base_url=str(md_path.parent)).write_pdf(pdf_path)

    print(f"Saved PDF to: {pdf_path}")


if __name__ == "__main__":
    files = [
        Path("datasets/faq/faq.md"),
        Path("datasets/policies/policies.md"),
        Path("datasets/regulations/regulations.md"),
    ]

    for md_file in files:
        try:
            convert_md_to_pdf(md_file)
        except FileNotFoundError as e:
            print(e)