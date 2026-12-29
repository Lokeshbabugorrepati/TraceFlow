"""All Cypher in one place. Values are always bound as parameters. The only interpolated values are
integer hop bounds (Cypher cannot parameterise variable-length ranges) and they are validated first."""
SCHEMA = [
    "CREATE CONSTRAINT account_id_unique IF NOT EXISTS FOR (a:Account) REQUIRE a.account_id IS UNIQUE",
    "CREATE INDEX transfer_ts IF NOT EXISTS FOR ()-[t:TRANSFER]-() ON (t.ts)",
    "CREATE INDEX account_community IF NOT EXISTS FOR (a:Account) ON (a.community)",
]
INGEST_NODES = "UNWIND $rows AS row MERGE (a:Account {account_id: row.account_id}) SET a += row.props"
INGEST_EDGES = (
    "UNWIND $rows AS row "
    "MATCH (s:Account {account_id: row.src}) MATCH (d:Account {account_id: row.dst}) "
    "MERGE (s)-[t:TRANSFER {txn_id: row.txn_id}]->(d) SET t += row.props")
SET_SCORES = "UNWIND $rows AS row MATCH (a:Account {account_id: row.account_id}) SET a.risk_score = row.score, a.community = row.community"
COUNT_NODES = "MATCH (a:Account) RETURN count(a) AS n"
COUNT_EDGES = "MATCH ()-[t:TRANSFER]->() RETURN count(t) AS n"
CLEAR = "MATCH (n) DETACH DELETE n"
NODE_BY_IDS = "MATCH (a:Account) WHERE a.account_id IN $ids RETURN a.account_id AS id, properties(a) AS props"
EDGES_AMONG = (
    "MATCH (s:Account)-[t:TRANSFER]->(d:Account) WHERE s.account_id IN $ids AND d.account_id IN $ids "
    "RETURN s.account_id AS src, d.account_id AS dst, count(t) AS n_txn, sum(t.amount) AS amount")


NEIGHBOURS = ("MATCH (x:Account)-[:TRANSFER]-(n:Account) WHERE x.account_id IN $ids "
              "RETURN DISTINCT n.account_id AS id")     # one BFS layer; DISTINCT collapses parallel transfers


def transactions(direction: str) -> str:
    pat = {"in": "(o:Account)-[t:TRANSFER]->(a)", "out": "(a)-[t:TRANSFER]->(o:Account)",
           "both": "(a)-[t:TRANSFER]-(o:Account)"}[direction]
    return (f"MATCH (a:Account {{account_id: $id}}), p={pat} "
            "RETURN t.txn_id AS txn_id, startNode(t).account_id AS src, endNode(t).account_id AS dst, "
            "t.ts AS ts, t.amount AS amount, t.channel AS channel, t.txn_type AS txn_type "
            "ORDER BY t.ts DESC LIMIT $limit")


def shortest_paths(max_hops: int) -> str:
    return (f"MATCH (s:Account {{account_id: $src}}), (d:Account {{account_id: $dst}}), "
            f"p=allShortestPaths((s)-[:TRANSFER*..{int(max_hops)}]->(d)) "
            "RETURN DISTINCT [n IN nodes(p) | n.account_id] AS path LIMIT $limit")
