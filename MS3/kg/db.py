"""Neo4j connection. Reads the same config.txt format as Milestone 2 (URI, USERNAME, PASSWORD, optional DATABASE)."""
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_config(path=None):
    path = path or os.environ.get("F1_KG_CONFIG") or os.path.join(ROOT, "config.txt")
    cfg = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    cfg[k.strip().upper()] = v.strip()
    for k in ("URI", "USERNAME", "PASSWORD", "DATABASE"):        # environment variables override the file
        if os.environ.get(f"NEO4J_{k}"):
            cfg[k] = os.environ[f"NEO4J_{k}"]
    return cfg


class Graph:
    def __init__(self, cfg=None):
        from neo4j import GraphDatabase
        cfg = cfg or read_config()
        if "URI" not in cfg:
            raise RuntimeError("Neo4j settings missing: copy config.example.txt to config.txt and fill it in.")
        self.driver = GraphDatabase.driver(cfg["URI"], auth=(cfg.get("USERNAME", "neo4j"), cfg.get("PASSWORD", "")))
        self.database = cfg.get("DATABASE") or None

    def run(self, cypher, params):
        """Run a read query; returns (records, milliseconds)."""
        t0 = time.time()
        with self.driver.session(database=self.database) as s:
            records = list(s.run(cypher, params))
        return records, (time.time() - t0) * 1000

    def ping(self):
        self.run("RETURN 1 AS ok", {})
        return True

    def close(self):
        self.driver.close()
