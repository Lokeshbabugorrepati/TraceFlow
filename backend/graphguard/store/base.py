from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict


@dataclass
class StoreStatus:
    requested: str            # backend the operator asked for
    active: str               # backend actually serving queries: "neo4j" | "networkx"
    reachable: bool           # was Neo4j reachable when we tried?
    reason: str = ""          # why we fell back (empty when requested == active)
    uri: str = ""

    def to_dict(self):
        return asdict(self)


class GraphStore(ABC):
    backend: str = ""
    status: StoreStatus

    @abstractmethod
    def stats(self) -> dict: ...
    @abstractmethod
    def neighbourhood(self, account_id: str, hops: int = 1, limit: int = 200) -> dict:
        """{'nodes': [{'id', ...props}], 'edges': [{'src','dst','n_txn','amount'}]} incl. the seed."""
    @abstractmethod
    def transactions(self, account_id: str, direction: str = "both", limit: int = 100) -> list[dict]: ...
    @abstractmethod
    def paths(self, src: str, dst: str, max_hops: int = 4, limit: int = 5) -> list[list[str]]:
        """Directed shortest paths src -> dst (account ids)."""


def check_hops(hops, lo=1, hi=4) -> int:
    h = int(hops)
    if not lo <= h <= hi:
        raise ValueError(f"hops must be in [{lo},{hi}]")
    return h


def check_direction(d: str) -> str:
    if d not in ("in", "out", "both"):
        raise ValueError("direction must be in/out/both")
    return d
