from dataclasses import dataclass
from pathlib import Path
import fitz
from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PDFReader

from src.config import EXTRACTED_DIR


@dataclass
class ExtractedChunk:
    content: str
    chunk_type: str  # "text" | "table"
    source: str
    page: int


@dataclass
class ExtractedImage:
    image_path: str
    source: str
    page: int
    context_text: str


def extract_pdf_content(
    pdf_path: Path,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> tuple[list[ExtractedChunk], list[ExtractedImage]]:
    """Extract text chunks (via LlamaIndex), tables, and images (via PyMuPDF)."""
    pdf_path = Path(pdf_path)
    source_name = pdf_path.name

    # 1. Text extraction & chunking with LlamaIndex
    reader = PDFReader()
    documents = reader.load_data(file=pdf_path)
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    nodes = splitter.get_nodes_from_documents(documents)

    chunks: list[ExtractedChunk] = []
    for node in nodes:
        text = node.get_content().strip()
        if not text:
            continue
        page_label = node.metadata.get("page_label", "1")
        try:
            page_num = int(page_label)
        except ValueError:
            page_num = 1
        chunks.append(
            ExtractedChunk(
                content=text,
                chunk_type="text",
                source=source_name,
                page=page_num,
            )
        )

    # 2. Tables and images extraction with PyMuPDF
    out_img_dir = EXTRACTED_DIR / pdf_path.stem
    out_img_dir.mkdir(parents=True, exist_ok=True)
    images: list[ExtractedImage] = []
    seen_xrefs: set[int] = set()

    with fitz.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc, start=1):
            page_text = (page.get_text("text") or "").strip()

            # Extract tables if supported
            if hasattr(page, "find_tables"):
                for t_idx, table in enumerate(page.find_tables().tables, start=1):
                    rows = table.extract()
                    if not rows:
                        continue
                    lines = [" | ".join(str(cell or "").replace("\n", " ").strip() for cell in row) for row in rows]
                    table_text = f"[Tableau page {page_idx}, #{t_idx}]\n" + "\n".join(lines)
                    chunks.append(
                        ExtractedChunk(
                            content=table_text,
                            chunk_type="table",
                            source=source_name,
                            page=page_idx,
                        )
                    )

            # Extract images
            for img_idx, img_info in enumerate(page.get_images(full=True), start=1):
                xref = img_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                base_img = doc.extract_image(xref)
                width = base_img.get("width", 0)
                height = base_img.get("height", 0)
                if width < 60 or height < 60:
                    continue
                ext = base_img.get("ext", "png")
                img_file = out_img_dir / f"page_{page_idx}_img_{img_idx}.{ext}"
                img_file.write_bytes(base_img["image"])
                snippet = " ".join(page_text.split()[:60])
                images.append(
                    ExtractedImage(
                        image_path=str(img_file),
                        source=source_name,
                        page=page_idx,
                        context_text=f"Figure extraite de {source_name} (page {page_idx}). Contexte : {snippet}",
                    )
                )

    return chunks, images
