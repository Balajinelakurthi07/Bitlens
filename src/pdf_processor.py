import io
import uuid
from pathlib import Path
from typing import List, Dict, Any, Union, Optional
from PIL import Image
import pypdfium2 as pdfium
from src.config import settings


class PDFProcessor:
    """Rasterizes PDF pages using pypdfium2 into optimized JPEG images for visual indexing."""

    def __init__(
        self,
        scale: float = settings.IMAGE_SCALE,
        max_edge: int = settings.MAX_IMAGE_EDGE,
        jpeg_quality: int = settings.JPEG_QUALITY,
    ):
        self.scale = scale
        self.max_edge = max_edge
        self.jpeg_quality = jpeg_quality

    def rasterize_pdf(
        self,
        pdf_source: Union[str, Path, bytes],
        doc_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Renders each PDF page at scale, resizes proportionally if longest edge > max_edge,
        and generates optimized JPEG bytes.

        Returns:
            List of dicts:
                [
                    {
                        "doc_id": str,
                        "page_num": int,  # 1-indexed (1, 2, ...)
                        "total_pages": int,
                        "image": PIL.Image.Image,
                        "bytes": bytes,  # JPEG compressed bytes
                        "width": int,
                        "height": int,
                    },
                    ...
                ]
        """
        if doc_id is None:
            doc_id = str(uuid.uuid4())

        if isinstance(pdf_source, bytes):
            pdf = pdfium.PdfDocument(pdf_source)
        else:
            pdf = pdfium.PdfDocument(str(pdf_source))

        total_pages = len(pdf)
        pages_data: List[Dict[str, Any]] = []

        try:
            if total_pages > 250:
                raise ValueError("Split PDFs over 250 pages before indexing.")
            for page_idx in range(total_pages):
                page_num = page_idx + 1
                page = pdf[page_idx]

                # Render page to bitmap at designated scale (~150 DPI at scale=2.0)
                scale = min(self.scale, self.max_edge * 2 / max(page.get_size()))
                bitmap = page.render(scale=scale)
                pil_img = bitmap.to_pil().convert("RGB")

                # Scale down if longest edge exceeds max_edge (preserves aspect ratio)
                w, h = pil_img.size
                if max(w, h) > self.max_edge:
                    if w >= h:
                        new_w = self.max_edge
                        new_h = int(h * (self.max_edge / w))
                    else:
                        new_h = self.max_edge
                        new_w = int(w * (self.max_edge / h))
                    pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

                # Compress to JPEG
                buf = io.BytesIO()
                pil_img.save(buf, format="JPEG", quality=self.jpeg_quality, optimize=True)
                jpeg_bytes = buf.getvalue()

                pages_data.append(
                    {
                        "doc_id": doc_id,
                        "page_num": page_num,
                        "total_pages": total_pages,
                        "image": pil_img,
                        "bytes": jpeg_bytes,
                        "width": pil_img.width,
                        "height": pil_img.height,
                    }
                )
        finally:
            pdf.close()

        return pages_data


pdf_processor = PDFProcessor()
