# MaintiDoc — Projet Intégrateur IA Générative Multimodale et Agentique (Étape 1)

**Mohamed Ouallal**  
**IADATA — Groupe 4**  
Professeur : Mohamed YOUSSFI

## Architecture (Étape 1)

1. **Extraction PDF (`src/ingestion/pdf_parser.py`)** : Extraction et découpage du texte avec **LlamaIndex** (`PDFReader`, `SentenceSplitter`) + extraction des tableaux et figures avec **PyMuPDF**.
2. **Embeddings Multimodaux (`src/ingestion/image_processor.py`)** :
   - Texte & tableaux : **FastEmbed** (`BAAI/bge-small-en-v1.5`, 384 dims)
   - Images & figures : **CLIP** (`open_clip` `ViT-B-32`, 512 dims) + légendes contextuelles indexées.
3. **Stockage Vectoriel (`src/ingestion/vector_store.py`)** : **PGVector (PostgreSQL)** via `docker-compose.yml` (avec repli local automatique si PostgreSQL n'est pas démarré).
4. **Agent LangChain (`src/agent/rag_agent.py` & `tools.py`)** : Agent avec `rechercher_texte_et_tableaux` et `rechercher_images` (Ollama local ou Groq).
5. **Interface Streamlit (`app.py`)** : Chargement du PDF, indexation et chat multimodal sourcé.

## Installation & Exécution

```bash
cd projet_integrateur/maintidoc
uv sync
```

*(Optionnel — PostgreSQL + PGVector via Docker)* :
```bash
docker compose up -d
```

Lancer l'interface Streamlit :
```bash
.venv/bin/streamlit run app.py
```

Lancer les tests :
```bash
.venv/bin/pytest -v
```
