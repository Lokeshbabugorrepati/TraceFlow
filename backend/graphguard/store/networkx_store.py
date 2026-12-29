from __future__ import annotations
import networkx as nx
import pandas as pd
from .base import GraphStore, StoreStatus, check_hops, check_direction
from ..graph.multigraph import build_multigraph, collapse

NODE_PROPS = ["kind", "bank", "created_ts", "synthetic", "is_mule_gt", "ring_id_gt"]


class NetworkXStore(GraphStore):
    backend = "networkx"

    def __init__(self, dataset, status: StoreStatus | None = None, communities: dict | None = None):
        self.ds = dataset
        self.M = build_multigraph(dataset.accounts, dataset.txns)    # every transaction is its own edge
        self.G = collapse(self.M)                                    # derived aggregated view for traversal
        a = dataset.accounts.set_index("account_id")
        for n in self.G.nodes:
            self.G.nodes[n].update({p: (a.at[n, p].item() if hasattr(a.at[n, p], "item") else a.at[n, p]) for p in NODE_PROPS if p in a})
            if communities and n in communities:
                self.G.nodes[n]["community"] = int(communities[n])
        self.tx = dataset.txns
        self.status = status or StoreStatus("networkx", "networkx", False)

    def stats(self):
        return {"backend": "networkx", "n_nodes": self.G.number_of_nodes(), "n_edges": self.M.number_of_edges()}

    def _node(self, n):
        return {"id": n, **{k: v for k, v in self.G.nodes[n].items()}}

    def neighbourhood(self, account_id, hops=1, limit=200):
        hops = check_hops(hops)
        if account_id not in self.G:
            raise KeyError(account_id)
        U = self.G.to_undirected(as_view=True)
        dist = nx.single_source_shortest_path_length(U, account_id, cutoff=hops)
        ids = sorted(dist, key=lambda n: (dist[n], n))[:limit]      # same ordering as Neo4jStore: (distance, id)
        idset = set(ids)
        sub = self.tx[self.tx.src.isin(idset) & self.tx.dst.isin(idset)]
        e = sub.groupby(["src", "dst"]).agg(n_txn=("amount", "size"), amount=("amount", "sum"), txn_ids=("txn_id", list)).reset_index()
        return {"nodes": [self._node(n) for n in ids], "edges": e.to_dict("records")}

    def transactions(self, account_id, direction="both", limit=100):
        check_direction(direction)
        m = {"in": self.tx.dst == account_id, "out": self.tx.src == account_id,
             "both": (self.tx.dst == account_id) | (self.tx.src == account_id)}[direction]
        cols = ["txn_id", "src", "dst", "ts", "amount", "channel", "txn_type"]
        return self.tx[m].sort_values("ts", ascending=False).head(limit)[cols].to_dict("records")

    def paths(self, src, dst, max_hops=4, limit=5):
        max_hops = check_hops(max_hops)
        if src not in self.G or dst not in self.G:
            raise KeyError("unknown account")
        try:
            out = []
            for p in nx.all_shortest_paths(self.G, src, dst):
                if len(p) - 1 <= max_hops:
                    out.append(p)
                if len(out) >= limit:
                    break
            return out
        except nx.NetworkXNoPath:
            return []
