# MaintiDoc — Assistant documentaire multimodal et agentique

**Mohamed Ouallal** — IADATA, Groupe 4  
Professeur : Mohamed YOUSSFI

Assistant documentaire local pour les techniciens de maintenance : ingestion de manuels PDF (texte, tableaux et figures), recherche hybride multimodale (BM25 + FastEmbed + CLIP + reranker), orchestration **LangGraph** avec serveur **MCP** de maintenance, approbation humaine (**HITL**), API **FastAPI** sécurisée, interface **Streamlit** et bot **Telegram**.

---

## Architecture (Étapes 1 → 4)

```mermaid
flowchart LR
    U[Technicien] --> UI[Streamlit app.py]
    U --> TG[Bot Telegram]
    UI --> API[FastAPI + Auth / RBAC]
    TG --> API
    API --> ORCH[Orchestrateur LangGraph]
    ORCH -->|documentation| DOC[Agent Documentaire]
    ORCH -->|maintenance| MCP[Serveur MCP Maintenance]
    ORCH -->|HITL| HITL[Approbation Humaine + HMAC]
    DOC --> DB[(PGVector / Repli local)]
    MCP --> SQL[(SQLite Maintenance)]
```

---

## État d'avancement (Feuille de route)

| Étape | Implémenté dans ce dépôt |
|---|---|
| **1 — RAG documentaire** | Extraction LlamaIndex + PyMuPDF, FastEmbed + PGVector (repli local), FastAPI, Streamlit, tests |
| **2 — Multimodalité & Fine-Tuning** | CLIP (`ViT-B-32`) + analyse photo (`describe_image`), recherche hybride BM25 + RRF + reranker (`nDCG@5` / `MRR@10`), sorties Pydantic (`MaintiDocResponse`) |
| **3 — Orchestration & MCP** | Graphe LangGraph (`orchestrateur`), serveur MCP (`get_equipment_history`, `get_open_tickets`, `create_ticket`), HITL (`interrupt` + jeton HMAC + idempotence) |
| **4 — Client, Sécurité & Déploiement** | API FastAPI avec contrôle d'accès par rôle/site, protection anti-injection de prompt, Bot Telegram, Docker Compose, tests & évaluation automatisée |

---

## Installation et exécution

```bash
cd projet_integrateur/maintidoc
uv sync
cp .env.example .env
```

### 1. Lancer les services (terminaux distincts)
- **Serveur MCP Maintenance** (`http://127.0.0.1:24002/mcp`) :
  ```bash
  .venv/bin/python -m src.mcp.maintenance_server
  ```
- **API FastAPI** (`http://127.0.0.1:8010/docs`) :
  ```bash
  .venv/bin/python -m src.api.server
  ```
- **Interface Streamlit** :
  ```bash
  .venv/bin/streamlit run app.py
  ```
- **Bot Telegram** *(optionnel — nécessite `TELEGRAM_BOT_TOKEN` dans `.env`)* :
  ```bash
  .venv/bin/python -m src.bot.telegram_bot
  ```

### 2. Tests et évaluation
```bash
.venv/bin/pytest -v
.venv/bin/python -m scripts.eval_reranker
.venv/bin/python -m scripts.eval_scenarios
```
