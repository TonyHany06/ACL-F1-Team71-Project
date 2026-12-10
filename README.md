# Gridlytics: F1 data engineering, machine learning and Graph-RAG

GUC · CSEN 903 Advanced Computer Lab (ACL), Winter 2026 · Team 71

Team: Tony Hany Shehata, Omar Medhat, Mina Magdy, Maged Emil.

Data: Formula 1 World Championship (1950–2024), Kaggle / Ergast. The raw dataset is in [`Dataset/F1 Dataset.zip`](Dataset/).

## The three milestones

| Milestone | Folder | What it is | How to run |
|---|---|---|---|
| 1 | [`MS1/`](MS1/) | Podium prediction: data cleaning, leakage-safe features, models, XAI (notebook + report) | Unzip `Dataset/F1 Dataset.zip` into `MS1/data/`, then `pip install -r MS1/requirements.txt` and run all cells of `MS1/F1_Podium_Prediction_MS1.ipynb` |
| 2 | [`MS2/`](MS2/) | Neo4j knowledge graph built from 9 CSVs + 5 Cypher queries | Copy `MS2/config.example.txt` to `MS2/config.txt` and fill in your Neo4j credentials, then `pip install neo4j`, `python MS2/Create_kg.py`; queries are in `MS2/queries.txt`, checks in `MS2/verify.py` |
| 3 | [`MS3/`](MS3/) (branch **`Milestone3`**) | Graph-RAG F1 assistant with podium prediction and explanations | See the quick start below and [`MS3/README.md`](MS3/README.md) |

**Milestone 1, podium prediction.** The raw relational F1 tables are audited and cleaned into a leakage-safe table (one row per driver per race, using only information available after qualifying and before the race), then models are trained and explained. The final model is a shallow neural network (test PR-AUC 0.708) with a decision threshold of 0.2602 chosen on validation. See [`MS1/`](MS1/), [`MS1/README.md`](MS1/README.md) and the [report](MS1/report/F1_Podium_Prediction_Report.pdf).

**Milestone 2, knowledge graph.** The nine CSVs become a Neo4j graph of 51,113 nodes and 163,510 relationships, built by [`MS2/Create_kg.py`](MS2/Create_kg.py), with five Cypher queries in [`MS2/queries.txt`](MS2/queries.txt).

**Milestone 3, Graph-RAG assistant.** A Streamlit chat that answers Formula 1 questions from the graph: 11 intents, 27 parameterised Cypher templates (the language model never writes Cypher), four Groq models compared side by side, and podium prediction with SHAP and LIME explanations. See [`MS3/`](MS3/), [`MS3/README.md`](MS3/README.md) and the [report (PDF)](MS3/docs/report.pdf).

## Milestone 3 quick start

1. **Software.** Python 3.12 and Neo4j Desktop with a local instance (tested on Neo4j 2026.10.2; no plugins needed). Start the instance.
2. **Get the code:** `git clone <repository-url>`, then `git checkout Milestone3`.
3. **Install:** `pip install -r MS3/requirements.txt` (it covers Milestone 2's `neo4j` too; scikit-learn is pinned to 1.9.1 because the saved model was pickled with it). The first start downloads a small embedding model, so you need internet once.
4. **Build the graph** (Milestone 2, run from the repository root): copy `MS2/config.example.txt` to `MS2/config.txt`, fill in your Neo4j password, then `python MS2/Create_kg.py`. The script reads `config.txt` and the nine CSVs from the `MS2/` folder, which already holds them (no unzip needed; `Dataset/F1 Dataset.zip` is only for Milestone 1). The expected graph has 51,113 nodes and 163,510 relationships.
5. **Connection and key:** copy `MS3/config.example.txt` to `MS3/config.txt` (your Neo4j URI, username and password) and `MS3/.env.example` to `MS3/.env` (your own Groq API key). The app still works without a key: it then shows the retrieved rows read out directly.
6. **Start the app:** `cd MS3`, then `streamlit run app.py`.
7. **Startup checks.** The app checks that Neo4j is reachable, that the saved model loads (check value 0.708) and that the key is present, and shows a message instead of crashing. Full details, the question types and how to rerun the evaluation: [`MS3/README.md`](MS3/README.md).

The report is [`MS3/docs/report.pdf`](MS3/docs/report.pdf). The tag `ms3-working` marks the code that produced the official evaluation (run2): `git checkout ms3-working` reproduces it. For identical language-model numbers, also restore the evaluation cache as described under "Identical language-model numbers" in [`MS3/README.md`](MS3/README.md) (copy `MS3/eval/cache/llm_cache_eval.json` to `MS3/logs/llm_cache.json`).

Secrets (`config.txt`, `.env`) are never committed; each milestone ships a `*.example` file to copy.
