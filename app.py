import re
from pathlib import Path
import streamlit as st

from src.agent.rag_agent import create_maintidoc_agent
from src.config import PDF_DIR
from src.ingestion.pdf_parser import extract_pdf_content

st.set_page_config(page_title="MaintiDoc — RAG Multimodal Agentique", page_icon="🛠️", layout="wide")
st.title("🛠️ MaintiDoc — Assistant Documentaire Multimodal (Étape 1)")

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
            f"Indexé ({stats['backend']}) : {stats['text_chunks']} chunks texte/tableaux, {stats['images']} images."
        )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for img_path in msg.get("images", []):
            if Path(img_path).exists():
                st.image(img_path, width=360)

if prompt := st.chat_input("Posez une question sur le document (ex: Scaled Dot-Product Attention)..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Recherche multimodale en cours..."):
            result = agent.invoke(
                {"messages": [("user", prompt)]},
                config={"configurable": {"thread_id": "maintidoc-ui-1"}},
            )
            answer = result["messages"][-1].content
            # Récupérer les chemins d'images éventuellement retournés par l'outil CLIP
            found_imgs = []
            for m in result["messages"]:
                if getattr(m, "type", "") == "tool" and "IMAGE:" in str(m.content):
                    found_imgs.extend(re.findall(r"\[IMAGE:\s*([^\s|]+)", str(m.content)))
            found_imgs = list(dict.fromkeys(found_imgs))

            st.markdown(answer)
            for img_path in found_imgs:
                if Path(img_path).exists():
                    st.image(img_path, width=360)

    st.session_state.messages.append({"role": "assistant", "content": answer, "images": found_imgs})
