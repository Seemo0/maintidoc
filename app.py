from pathlib import Path
import streamlit as st
from langgraph.types import Command

from src.agent.orchestrator import build_maintidoc_orchestrator
from src.api.auth import ACCOUNTS, check_equipment_access
from src.config import EXTRACTED_DIR, PDF_DIR
from src.ingestion.pdf_parser import extract_pdf_content

st.set_page_config(page_title="MaintiDoc — Assistant Multimodal & Agentique", page_icon="🛠️", layout="wide")
st.title("🛠️ MaintiDoc — Assistant Documentaire & Maintenance (Étapes 1 → 4)")

if "orch_bundle" not in st.session_state:
    st.session_state.orch_bundle = build_maintidoc_orchestrator()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None

orchestrator, store, db, llm_label = st.session_state.orch_bundle
THREAD_CFG = {"configurable": {"thread_id": "maintidoc-orch-1"}}

with st.sidebar:
    st.header("1. Compte & Sécurité (Étape 4)")
    selected_key = st.selectbox(
        "Profil utilisateur",
        list(ACCOUNTS.keys()),
        format_func=lambda k: f"{ACCOUNTS[k].user_id} ({ACCOUNTS[k].role} | sites: {', '.join(ACCOUNTS[k].sites)})",
    )
    current_user = ACCOUNTS[selected_key]

    st.divider()
    st.header("2. Ingestion PDF (Étape 1)")
    st.caption(f"LLM : **{llm_label}** | Stockage : **{store.backend}**")

    uploaded = st.file_uploader("Charger un PDF technique", type=["pdf"])
    if uploaded is not None:
        if current_user.role not in {"chef_equipe", "admin"}:
            st.error("Import réservé aux chefs d'équipe et administrateurs.")
        else:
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
    st.header("3. Photo & Maintenance (Étapes 2–3)")
    uploaded_photo = st.file_uploader("Joindre une photo d'équipement", type=["png", "jpg", "jpeg", "webp"])
    photo_path = None
    if uploaded_photo is not None:
        photo_dir = EXTRACTED_DIR / "uploads"
        photo_dir.mkdir(parents=True, exist_ok=True)
        photo_file = photo_dir / uploaded_photo.name
        photo_file.write_bytes(uploaded_photo.read())
        photo_path = str(photo_file)
        st.image(photo_path, caption=f"Photo jointe : {uploaded_photo.name}", width=220)

    eq_lookup = st.selectbox("Consulter un équipement", ["IMP-CASA-01", "PX-200", "COMP-RABAT-02"])
    if st.button("Voir historique & tickets"):
        try:
            check_equipment_access(current_user, eq_lookup)
            st.write("**Historique :**", db.get_history(eq_lookup))
            st.write("**Tickets ouverts :**", db.get_open_tickets(eq_lookup))
        except Exception as exc:
            st.error(getattr(exc, "detail", str(exc)))

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            src_txt = ", ".join(f"`{s['document']}` (p. {s['page']})" for s in msg["sources"])
            st.caption(f"Sources : {src_txt}")
        for img_path in msg.get("images", []):
            if Path(img_path).exists():
                st.image(img_path, width=360)

if st.session_state.pending_interrupt is not None:
    intr = st.session_state.pending_interrupt
    with st.warning("⚠️ Approbation humaine requise pour créer le ticket :"):
        st.json(intr.get("brouillon", {}))
        col1, col2 = st.columns(2)
        if col1.button("✅ Approuver le ticket", type="primary"):
            res = orchestrator.invoke(Command(resume={"approved": True}), config=THREAD_CFG)
            st.session_state.pending_interrupt = None
            st.session_state.messages.append({"role": "assistant", "content": res["reponse_finale"]})
            st.rerun()
        if col2.button("❌ Annuler"):
            res = orchestrator.invoke(Command(resume={"approved": False}), config=THREAD_CFG)
            st.session_state.pending_interrupt = None
            st.session_state.messages.append({"role": "assistant", "content": res["reponse_finale"]})
            st.rerun()

if prompt := st.chat_input("Posez une question (doc ou maintenance, ex: Préparer un ticket pour IMP-CASA-01)..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Orchestration LangGraph en cours..."):
            res = orchestrator.invoke(
                {
                    "demande": prompt,
                    "image_path": photo_path,
                    "user_id": current_user.user_id,
                    "equipment_id": "",
                    "categorie": "",
                    "historique": "",
                    "tickets_ouverts": "",
                    "brouillon_ticket": None,
                    "approuve": None,
                    "reponse_finale": "",
                    "sources": [],
                    "images_associees": [],
                },
                config=THREAD_CFG,
            )
            if "__interrupt__" in res:
                st.session_state.pending_interrupt = res["__interrupt__"][0].value
                st.rerun()
            else:
                answer = res["reponse_finale"]
                st.markdown(answer)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": res.get("sources", []),
                    "images": res.get("images_associees", []),
                })
