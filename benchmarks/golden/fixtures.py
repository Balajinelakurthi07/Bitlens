"""Only synthetic financial data. Page order is significant."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parent
CASES = json.loads((ROOT / "cases.json").read_text())


def pages():
    result = []
    for number, row in enumerate(CASES, 1):
        page = Image.new("RGB", (700, 420), "white")
        draw = ImageDraw.Draw(page)
        def label(x, y, text, size):
            draw.text((x, y), text, font=ImageFont.load_default(size=size), fill="#14283c")
        label(34, 28, "NORTH QUAY  /  FINANCIAL REVIEW  /  FY 2025", 20)
        label(34, 92, row["topic"], 36)
        draw.rectangle((30, 178, 670, 263), fill="#e1edf6")
        label(44, 205, row["metric"], 24)
        label(395, 205, row["value"] + " " + row["unit"], 23)
        label(34, 360, f"Illustrative figures      |      Page {number}", 18)
        result.append(page)
    return result
