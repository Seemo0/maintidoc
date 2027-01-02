from pathlib import Path
import streamlit as st
from langgraph.types import Command

from src.agent.orchestrator import build_maintidoc_orchestrator
from src.api.auth import ACCOUNTS, EQUIPMENT_SITE, check_equipment_access
from src.config import EXTRACTED_DIR, PDF_DIR
from src.ingestion.pdf_parser import extract_pdf_content

st.set_page_config(
    page_title="MaintiDoc",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 3.2rem;
        padding-bottom: 2rem;
        max-width: 1120px;
    }
    h1, h2, h3 {
        letter-spacing: -0.02em;
        color: #0f172a;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid #e2e8f0;
    }
    .meta-row {
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        padding: 0.3rem 0;
        border-bottom: 1px solid #e2e8f0;
        color: #334155;
    }
    .meta-label { color: #64748b; }
    .meta-value { font-weight: 600; color: #0f172a; }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.75rem 1rem;
    }
    .empty-state {
        border: 1px dashed #cbd5e1;
        border-radius: 10px;
        padding: 2.2rem 1.5rem;
        text-align: center;
        color: #475569;
        margin: 1rem 0 1.2rem 0;
        background: #f8fafc;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "orch_bundle" not in st.session_state:
    st.session_state.orch_bundle = build_maintidoc_orchestrator()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_interrupt" not in st.session_state:
    st.session_state.pending_interrupt = None

orchestrator, store, db, llm_label = st.session_state.orch_bundle
THREAD_CFG = {"configurable": {"thread_id": "maintidoc-orch-1"}}

# --- Sidebar ---
with st.sidebar:
    st.markdown("## MaintiDoc")
    st.caption("Maintenance documentation & ticket assistant")
    st.divider()

    selected_key = st.selectbox(
        "Active account",
        list(ACCOUNTS.keys()),
        format_func=lambda k: f"{ACCOUNTS[k].user_id} ({ACCOUNTS[k].role})",
    )
    current_user = ACCOUNTS[selected_key]

    st.markdown(
        f"""
        <div class="meta-row"><span class="meta-label">Role</span><span class="meta-value">{current_user.role}</span></div>
        <div class="meta-row"><span class="meta-label">Sites</span><span class="meta-value">{', '.join(current_user.sites)}</span></div>
        <div class="meta-row"><span class="meta-label">LLM</span><span class="meta-value">{llm_label}</span></div>
        <div class="meta-row"><span class="meta-label">Vector store</span><span class="meta-value">{store.backend}</span></div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    with st.expander("Attach equipment photo"):
        uploaded_photo = st.file_uploader(
            "Image (PNG, JPG, WEBP)",
            type=["png", "jpg", "jpeg", "webp"],
            label_visibility="collapsed",
        )
        photo_path = None
        if uploaded_photo is not None:
            photo_dir = EXTRACTED_DIR / "uploads"
            photo_dir.mkdir(parents=True, exist_ok=True)
            photo_file = photo_dir / uploaded_photo.name
            photo_file.write_bytes(uploaded_photo.read())
            photo_path = str(photo_file)
            st.image(photo_path, caption=uploaded_photo.name, use_container_width=True)

    st.write("")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.pending_interrupt = None
        st.rerun()

# --- Header ---
st.markdown("## MaintiDoc")
st.caption("Query technical manuals, inspect equipment history, and draft maintenance tickets with human approval.")

tab_chat, tab_maint, tab_docs = st.tabs(
    ["Assistant", "Equipment & Tickets", "Documents"]
)

# =========================================================
# TAB 1 : ASSISTANT
# =========================================================
with tab_chat:
    quick_prompt = None
    if not st.session_state.messages and st.session_state.pending_interrupt is None:
        st.markdown(
            """
            <div class="empty-state">
                <strong style="color:#0f172a;font-size:1.02rem;">Ask a question or start a maintenance workflow</strong><br/>
                <span style="font-size:0.9rem;">Search indexed PDF manuals, check intervention history, or draft a ticket for approval.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        if c1.button("Scaled Dot-Product Attention", use_container_width=True):
            quick_prompt = "Explique Scaled Dot-Product Attention en citant la page."
        if c2.button("History: IMP-CASA-01", use_container_width=True):
            quick_prompt = "Quel est l'historique d'interventions de IMP-CASA-01 ?"
        if c3.button("Draft ticket: IMP-CASA-01", use_container_width=True):
            quick_prompt = "IMP-CASA-01 fait un bruit anormal, préparer un ticket."

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"Sources ({len(msg['sources'])})"):
                    for s in msg["sources"]:
                        st.markdown(f"- `{s['document']}` — page {s['page']}")
            if msg.get("images"):
                img_cols = st.columns(min(len(msg["images"]), 3))
                for idx, img_path in enumerate(msg["images"]):
                    if Path(img_path).exists():
                        img_cols[idx % 3].image(img_path, caption=Path(img_path).name, use_container_width=True)

    # Human-in-the-Loop approval panel
    if st.session_state.pending_interrupt is not None:
        intr = st.session_state.pending_interrupt
        brouillon = intr.get("brouillon", {})
        with st.container(border=True):
            st.markdown("**Approval required before creating ticket**")
            c_info, c_act = st.columns([3, 1])
            with c_info:
                st.markdown(f"Equipment: `{brouillon.get('equipment_id', '-')}`")
                st.markdown(f"Title: {brouillon.get('title', '-')}")
                st.markdown(f"Description: {brouillon.get('description', '-')}")
            with c_act:
                if st.button("Approve", type="primary", use_container_width=True):
                    res = orchestrator.invoke(Command(resume={"approved": True}), config=THREAD_CFG)
                    st.session_state.pending_interrupt = None
                    st.session_state.messages.append({"role": "assistant", "content": res["reponse_finale"]})
                    st.rerun()
                if st.button("Cancel", use_container_width=True):
                    res = orchestrator.invoke(Command(resume={"approved": False}), config=THREAD_CFG)
                    st.session_state.pending_interrupt = None
                    st.session_state.messages.append({"role": "assistant", "content": res["reponse_finale"]})
                    st.rerun()

    user_input = st.chat_input("Ask about a manual or request maintenance...")
    prompt = quick_prompt or user_input

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Processing..."):
                try:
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
                        st.rerun()
                except Exception as exc:
                    st.error(f"Request failed ({llm_label}): {exc}")

# =========================================================
# TAB 2 : EQUIPMENT & TICKETS
# =========================================================
with tab_maint:
    eq_list = list(EQUIPMENT_SITE.keys())
    eq_selected = st.selectbox(
        "Equipment",
        eq_list,
        format_func=lambda eq: f"{eq} ({EQUIPMENT_SITE[eq]})",
    )

    try:
        check_equipment_access(current_user, eq_selected)
        history = db.get_history(eq_selected)
        tickets = db.get_open_tickets(eq_selected)

        m1, m2, m3 = st.columns(3)
        m1.metric("Site", EQUIPMENT_SITE[eq_selected].upper())
        m2.metric("Interventions", len(history))
        m3.metric("Open tickets", len(tickets))

        st.write("")
        c_hist, c_tkt = st.columns(2)
        with c_hist:
            st.markdown("#### Intervention history")
            if history:
                st.dataframe(history, use_container_width=True, hide_index=True)
            else:
                st.caption("No recorded interventions.")
        with c_tkt:
            st.markdown("#### Open tickets")
            if tickets:
                st.dataframe(tickets, use_container_width=True, hide_index=True)
            else:
                st.caption("No open tickets.")
    except Exception as exc:
        st.error(getattr(exc, "detail", str(exc)))

# =========================================================
# TAB 3 : DOCUMENTS
# =========================================================
with tab_docs:
    c_up, c_idx = st.columns(2)

    with c_up:
        st.markdown("#### Upload PDF")
        uploaded_pdf = st.file_uploader("Upload a technical manual", type=["pdf"])
        last_uploaded_name = None
        if uploaded_pdf is not None:
            if current_user.role not in {"chef_equipe", "admin"}:
                st.error(f"Upload requires chef_equipe or admin role (current: {current_user.role}).")
            else:
                target = PDF_DIR / uploaded_pdf.name
                target.write_bytes(uploaded_pdf.read())
                last_uploaded_name = uploaded_pdf.name
                st.success(f"Saved: {uploaded_pdf.name}")

    with c_idx:
        st.markdown("#### Index PDF")
        pdfs = sorted(PDF_DIR.glob("*.pdf"))
        default_idx = 0
        if last_uploaded_name:
            for i, p in enumerate(pdfs):
                if p.name == last_uploaded_name:
                    default_idx = i
                    break
        selected_pdf = st.selectbox(
            "Available files in data/pdfs/",
            pdfs,
            index=default_idx,
            format_func=lambda p: p.name if p else "",
        )
        if st.button("Index selected PDF", type="primary", use_container_width=True) and selected_pdf is not None:
            with st.spinner("Extracting text, tables, and images..."):
                chunks, images = extract_pdf_content(selected_pdf)
                stats = store.index_document(chunks, images)
            st.success(f"Indexed ({stats['backend']}): {stats['text_chunks']} chunks, {stats['images']} images.")

    st.divider()
    indexed_chunks = store._all_text_chunks()
    selected_name = selected_pdf.name if selected_pdf is not None else ""
    filtered_chunks = [ch for ch in indexed_chunks if ch["source"] == selected_name] if selected_name else indexed_chunks
    st.markdown(f"#### Index preview — `{selected_name}` ({len(filtered_chunks)} of {len(indexed_chunks)} total chunks)")
    if filtered_chunks:
        with st.expander(f"View sample chunks ({len(filtered_chunks)})"):
            for i, ch in enumerate(filtered_chunks[:15], 1):
                st.markdown(f"**{i}. `{ch['source']}` — page {ch['page']} ({ch['chunk_type']})**")
                st.text(ch["content"][:300] + ("..." if len(ch["content"]) > 300 else ""))
    else:
        st.caption("No chunks indexed yet for this PDF. Click **Index selected PDF** above.")

    img_dir = EXTRACTED_DIR / selected_pdf.stem if selected_pdf is not None else EXTRACTED_DIR
    extracted_imgs = (
        sorted(
            p for p in img_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} and "uploads" not in p.parts
        )
        if img_dir.exists()
        else []
    )
    if extracted_imgs:
        with st.expander(f"View extracted images ({len(extracted_imgs)} for this PDF)"):
            cols = st.columns(4)
            for idx, img_p in enumerate(extracted_imgs[:8]):
                cols[idx % 4].image(str(img_p), caption=img_p.name, use_container_width=True)
