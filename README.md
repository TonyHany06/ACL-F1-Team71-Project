# ACL Formula 1 Project — Team 71

Team: Tony Hany Shehata, Omar Medhat, Mina Magdy, Maged Emil.

Data: Formula 1 World Championship (1950–2024), Kaggle / Ergast. The raw dataset is in [`Dataset/F1 Dataset.zip`](Dataset/).

| Milestone | Folder | What it is | How to run |
|---|---|---|---|
| 1 | [`MS1/`](MS1/) | Podium prediction: data cleaning, leakage-safe features, models, XAI (notebook + report) | Unzip `Dataset/F1 Dataset.zip` into `MS1/data/`, then `pip install -r MS1/requirements.txt` and run all cells of `MS1/F1_Podium_Prediction_MS1.ipynb` |
| 2 | [`MS2/`](MS2/) | Neo4j knowledge graph built from 9 CSVs + 5 Cypher queries | Copy `MS2/config.example.txt` to `MS2/config.txt` and fill in your Neo4j credentials, then `pip install neo4j`, `python MS2/Create_kg.py`; queries are in `MS2/queries.txt`, checks in `MS2/verify.py` |
| 3 | `MS3/` (branch **`Milestone3`**) | Graph-RAG F1 assistant with podium prediction and explanations | See `MS3/README.md` on branch `Milestone3` |

Secrets (`config.txt`, `.env`) are never committed; each milestone ships a `*.example` file to copy.
