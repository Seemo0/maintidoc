# MaintiDoc — Assistant documentaire multimodal et agentique

Assistant documentaire local pour la maintenance : ingestion de manuels PDF (texte, tableaux et figures), recherche vectorielle multimodale, réponses sourcées avec références aux pages via un agent LangChain et interface Web Streamlit.

---

## Fonctionnalités actuelles (Étape 1)

- Importer ou sélectionner un manuel PDF technique (ex. `attention_is_all_you_need.pdf`).
- Extraire le texte avec **LlamaIndex** (`PDFReader`, `SentenceSplitter`) ainsi que les tableaux et figures avec **PyMuPDF**.
- Indexer les passages et légendes avec **FastEmbed** (`BAAI/bge-small-en-v1.5`, 384 dim.) et les figures avec **CLIP** (`ViT-B-32`, 512 dim.).
- Stocker les vecteurs et métadonnées dans **PostgreSQL + PGVector** (avec repli local automatique si Docker n'est pas démarré).
- Interroger la base via un agent **LangChain** (`create_agent`) disposant de deux outils (`rechercher_texte_et_tableaux` et `rechercher_images`) et d'une mémoire de session (`InMemorySaver`).
- Afficher les réponses sourcées (document, page) et les figures retrouvées dans une interface **Streamlit**.

---

## Architecture actuelle et cible

```mermaid
flowchart LR
    U[Utilisateur / Technicien] --> UI[Streamlit app.py]
    PDF[PDF Technique] --> ING[LlamaIndex + PyMuPDF]
    ING --> TXT[FastEmbed 384d]
    ING --> IMG[CLIP ViT-B-32 512d]
    TXT --> DB[(PGVector / Repli local)]
    IMG --> DB
    UI --> AG[Agent LangChain]
    AG --> T1[rechercher_texte_et_tableaux]
    AG --> T2[rechercher_images]
    T1 --> DB
    T2 --> DB
    AG --> LLM[Ollama / Groq]
    LLM --> UI
```

---

## État d'avancement (Feuille de route)

| Étape                                  | Réalisé dans ce dépôt                                                                                                                      | Restant à intégrer                                                                                                               |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| **1 — RAG multimodal agentique**       | Extraction texte/tableaux/figures (LlamaIndex + PyMuPDF), FastEmbed + CLIP, PGVector (+ repli local), agent LangChain, UI Streamlit, tests | Corpus complet de 30 à 50 manuels, OCR pour PDF scannés, API FastAPI                                                             |
| **2 — Multimodalité & fine-tuning**    | Recherche texte → image via CLIP et légendes contextuelles                                                                                 | Reranker multilingue fine-tuné (800–1 500 exemples), métriques `nDCG@5` / `MRR@10`, MLflow                                       |
| **3 — Orchestration & MCP**            | — _(prototypé dans l'activité pratique 5)_                                                                                                 | Superviseur LangGraph, serveur MCP maintenance (`get_equipment_history`, `get_open_tickets`, `create_ticket`), Human-in-the-Loop |
| **4 — Client, sécurité & déploiement** | Docker Compose pour PGVector, tests automatisés                                                                                            | Bot Telegram/Discord, authentification/permissions, Docker Compose complet                                                       |

---

## Organisation du code

| Fichier / Dossier                  | Responsabilité                                                         |
| ---------------------------------- | ---------------------------------------------------------------------- |
| `src/config.py`                    | Paramètres `.env`, chemins locaux, modèles et dimensions               |
| `src/ingestion/pdf_parser.py`      | Extraction texte (LlamaIndex), tableaux et images (PyMuPDF)            |
| `src/ingestion/image_processor.py` | Embeddings FastEmbed (384d) et CLIP `ViT-B-32` (512d)                  |
| `src/ingestion/vector_store.py`    | Stockage et recherche cosinus sur PGVector (ou repli NumPy local)      |
| `src/agent/tools.py`               | Outils LangChain (`rechercher_texte_et_tableaux`, `rechercher_images`) |
| `src/agent/rag_agent.py`           | Agent LangChain avec sélection auto Ollama / Groq et `InMemorySaver`   |
| `app.py`                           | Interface Web Streamlit (upload, indexation et chat multimodal)        |
| `docker-compose.yml`               | Service PostgreSQL + `pgvector` (`pgvector/pgvector:pg16`)             |
| `docs/note_technique_etape1.md`    | Note technique de l'Étape 1                                            |
| `tests/`                           | Tests d'ingestion, recherche multimodale et agent (`pytest`)           |

---

## Installation et exécution

Prérequis : Python 3.11+, [uv](https://docs.astral.sh/uv/), Docker (optionnel pour PGVector), Ollama ou clé `GROQ_API_KEY`.

```bash
cd projet_integrateur/maintidoc
uv sync
cp .env.example .env
```

### 1. Démarrer PGVector (optionnel)

```bash
docker compose up -d
```

_(Si Docker n'est pas lancé, l'application bascule automatiquement sur le stockage local `data/fallback_store/`.)_

### 2. Lancer l'interface Streamlit

```bash
.venv/bin/streamlit run app.py
```

Dans la barre latérale : choisir ou importer un PDF, cliquer sur **Indexer le PDF**, puis poser une question (ex. _« Explique Scaled Dot-Product Attention en citant la page. »_).

### 3. Lancer les tests

```bash
.venv/bin/pytest -v
```

---

## Limites actuelles

- L'OCR des PDF scannés et le fine-tuning d'un reranker ne sont pas encore intégrés.
- Les outils MCP de tickets et la validation humaine (Étape 3) restent à raccorder depuis l'activité pratique 5.
- `.env`, les caches de modèles et les fichiers extraits/indexés restent exclus de Git.
