from src.config import PDF_DIR
from src.ingestion.pdf_parser import extract_pdf_content
from src.ingestion.vector_store import MultimodalStore


def test_extract_and_index_attention_pdf():
    pdf_path = PDF_DIR / "attention_is_all_you_need.pdf"
    assert pdf_path.exists()

    chunks, images = extract_pdf_content(pdf_path)
    assert len(chunks) > 10
    assert len(images) >= 1

    store = MultimodalStore()
    stats = store.index_document(chunks, images)
    assert stats["text_chunks"] >= len(chunks)
    assert stats["images"] == len(images)

    text_hits = store.search_text("Scaled Dot-Product Attention", k=3)
    assert len(text_hits) == 3
    assert any("attention" in h["content"].lower() for h in text_hits)

    img_hits = store.search_images("Transformer model architecture diagram", k=2)
    assert len(img_hits) >= 1
