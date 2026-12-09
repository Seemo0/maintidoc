# Note Technique — MaintiDoc (Étape 1 : RAG Multimodal Agentique)

## 1. Objectif
Mettre en place un assistant documentaire capable d'analyser un document PDF technique contenant du texte, des tableaux et des figures (`attention_is_all_you_need.pdf` ou un manuel de maintenance), de les indexer dans PGVector et de répondre aux questions via un agent LangChain dans Streamlit.

## 2. Choix Technologiques
- **Extraction & Chunking** : `llama-index` (`PDFReader`, `SentenceSplitter`) pour le texte, `PyMuPDF` pour les tableaux et images intégrées.
- **Embeddings** : `BAAI/bge-small-en-v1.5` (FastEmbed, 384 dimensions) pour le texte/tableaux et `open_clip` `ViT-B-32` (512 dimensions) pour les images.
- **Base Vectorielle** : **PostgreSQL + PGVector** (`pgvector/pgvector:pg16`) avec repli local NumPy si le conteneur Docker n'est pas actif.
- **LLM & Orchestration** : LangChain (`create_agent`) avec outils `rechercher_texte_et_tableaux` et `rechercher_images`, connecté à **Ollama** (`qwen3-vl:4b-instruct`) en local ou **Groq** (`openai/gpt-oss-20b`).
- **Interface** : Streamlit (`app.py`).

## 3. Limites Actuelles & Perspectives
- Les descriptions d'images reposent sur le contexte textuel de la page en l'absence de VLM local actif lors de l'indexation.
- **Étapes suivantes** : ajout du fine-tuning/reranker (Étape 2), serveur MCP pour l'historique et la création de tickets avec Human-in-the-Loop sous LangGraph (Étape 3), puis bot Telegram/Discord et déploiement complet (Étape 4).
