from pathlib import Path
import streamlit as st

from src.agent.rag_agent import ask_structured, create_maintidoc_agent
from src.config import EXTRACTED_DIR, PDF_DIR
from src.ingestion.pdf_parser import extract_pdf_content

st.set_page_config(page_title="MaintiDoc — RAG Multimodal Agentique", page_icon="🛠️", layout="wide")
st.title("🛠️ MaintiDoc — Assistant Documentaire Multimodal (Étapes 1 & 2)")

if "agent_bundle" not in st.session_state:
    st.session_state.agent_bundle = create_maintidoc_agent()
if "messages" not in st.session_state:
    st.session_state.messages = []

agent, store, llm_label = st.session_state.agent_bundle

with st.sidebar:
    st.header("Configuration & Indexation")
    st.caption(f"LLM actif : **{llm_label}**")
    st.caption(f"Stockage vectoriel : **{store.backend}**")

    uploaded = st.file_uploader("Charger un PDF technique", type=["pdf"])
    if uploaded is not None:
        target = PDF_DIR / uploaded.name
        target.write_bytes(uploaded.read())
        st.success(f"PDF enregistré : {uploaded.name}")

    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    selected_pdf = st.selectbox("PDF disponible", pdfs, format_func=lambda p: p.name if p else "")

    if st.button("Indexer le PDF", type="primary") and selected_pdf is not None:
        with st.spinner("Extraction LlamaIndex/PyMuPDF + CLIP + Indexation..."):
            chunks, images = extract_pdf_content(selected_pdf)
            stats = store.index_document(chunks, images)
        st.success(
            f"Indexé ({stats['backend']}) : {stats['text_chunks']} chunks, {stats['images']} images."
        )

    st.divider()
    uploaded_photo = st.file_uploader("Joindre une photo d'équipement (optionnel)", type=["png", "jpg", "jpeg", "webp"])
    photo_path = None
    if uploaded_photo is not None:
        photo_dir = EXTRACTED_DIR / "uploads"
        photo_dir.mkdir(parents=True, exist_ok=True)
        photo_file = photo_dir / uploaded_photo.name
        photo_file.write_bytes(uploaded_photo.read())
        photo_path = str(photo_file)
        st.image(photo_path, caption=f"Photo jointe : {uploaded_photo.name}", width=220)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            src_txt = ", ".join(f"`{s['document']}` (p. {s['page']})" for s in msg["sources"])
            st.caption(f"Sources : {src_txt} | Incertitude : **{msg.get('incertitude', 'moyenne')}**")
        if msg.get("clarification"):
            st.info(msg["clarification"])
        for img_path in msg.get("images", []):
            if Path(img_path).exists():
                st.image(img_path, width=360)

if prompt := st.chat_input("Posez une question sur le document (ex: Scaled Dot-Product Attention)..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Recherche hybride (BM25 + Vecteurs + Reranker + CLIP)..."):
            structured = ask_structured(agent, prompt, image_path=photo_path)
            st.markdown(structured.reponse)
            if structured.sources:
                src_txt = ", ".join(f"`{s.document}` (p. {s.page})" for s in structured.sources)
                st.caption(f"Sources : {src_txt} | Incertitude : **{structured.incertitude}**")
            if structured.clarification_requise:
                st.info(structured.clarification_requise)
            for img_path in structured.images_associees:
                if Path(img_path).exists():
                    st.image(img_path, width=360)

    st.session_state.messages.append({
        "role": "assistant",
        "content": structured.reponse,
        "sources": [s.model_dump() for s in structured.sources],
        "incertitude": structured.incertitude,
        "clarification": structured.clarification_requise,
        "images": structured.images_associees,
    })
