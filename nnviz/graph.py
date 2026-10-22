"""Lightweight dataflow graph used by every stage of nnviz.

A traced model becomes a ``Graph`` of ``Node`` objects (modules, functional
ops, model inputs/outputs, free parameters) connected by ``Edge`` objects that
carry tensor shapes.  Transform passes rewrite this graph; renderers draw it.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Optional

Shape = Optional[tuple[int, ...]]


@dataclass
class Node:
    id: str
    kind: str                      # "module" | "op" | "input" | "output" | "param"
    type: str                      # class name ("Linear") or op name ("add")
    name: str = ""                 # qualified module name, arg name, ...
    path: str = ""                 # qualified name of the owning module scope
    params: int = 0                # parameter count represented by this node
    order: float = 0               # execution order (for stable layouts)
    label: Optional[str] = None    # display title (set by transforms)
    detail: Optional[str] = None   # extra display line (e.g. "512 → 2048")
    category: Optional[str] = None # style category (attention, ffn, norm, ...)
    meta: dict = field(default_factory=dict)

    @property
    def title(self) -> str:
        return self.label or self.type

    @property
    def sort_key(self) -> tuple[float, str]:
        """Execution order, ties broken by id: sorting by it is deterministic."""
        return (self.order, self.id)


@dataclass
class Edge:
    src: str
    dst: str
    shape: Shape = None
    kind: str = "data"             # "data" | "residual" (renderer adds a few more)


def in_scope(path: str, scope: str) -> bool:
    """``path`` is ``scope`` itself or nested in it (``a.b`` is in ``a``, ``ab`` is not)."""
    return path == scope or path.startswith(scope + ".")


def common_scope(paths: Iterable[str]) -> str:
    """Longest dotted prefix shared by all ``paths``."""
    common: list[str] = []
    for level in zip(*(p.split(".") for p in paths)):
        if len(set(level)) != 1:
            break
        common.append(level[0])
    return ".".join(common)


class Graph:
    """Nodes by id plus an edge list with at most one edge per ``(src, dst)``.

    ``edges`` may be read freely and reassigned as a whole (``graph.edges =
    [...]``); add single edges with :meth:`add_edge` so duplicates are merged.
    """

    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self._edges: list[Edge] = []
        self._index: dict[tuple[str, str], Edge] = {}
        # Extra information collected while tracing / transforming.
        self.meta: dict = {}

    # ------------------------------------------------------------------ basics
    @property
    def edges(self) -> list[Edge]:
        return self._edges

    @edges.setter
    def edges(self, edges: Iterable[Edge]) -> None:
        self._edges, self._index = [], {}
        for e in edges:
            self._append(e)

    def _append(self, e: Edge) -> None:
        old = self._index.get((e.src, e.dst))
        if old is not None:
            if old.shape is None:
                old.shape = e.shape
            return
        self._index[(e.src, e.dst)] = e
        self._edges.append(e)

    def add_node(self, node: Node) -> Node:
        self.nodes[node.id] = node
        return node

    def add_edge(self, src: str, dst: str, shape: Shape = None, kind: str = "data") -> None:
        if src != dst:
            self._append(Edge(src, dst, shape, kind))

    def has_edge(self, src: str, dst: str) -> bool:
        return (src, dst) in self._index

    def in_edges(self, nid: str) -> list[Edge]:
        return [e for e in self._edges if e.dst == nid]

    def out_edges(self, nid: str) -> list[Edge]:
        return [e for e in self._edges if e.src == nid]

    def preds(self, nid: str) -> list[str]:
        return [e.src for e in self.in_edges(nid)]

    def succs(self, nid: str) -> list[str]:
        return [e.dst for e in self.out_edges(nid)]

    def sorted_nodes(self) -> list[Node]:
        return sorted(self.nodes.values(), key=lambda n: n.sort_key)

    # ----------------------------------------------------------- rewriting
    def remove_node(self, nid: str) -> None:
        self.nodes.pop(nid, None)
        self.edges = [e for e in self._edges if e.src != nid and e.dst != nid]

    def dissolve(self, nid: str) -> None:
        """Remove a node, wiring each predecessor to each successor."""
        ins, outs = self.in_edges(nid), self.out_edges(nid)
        self.remove_node(nid)
        for i in ins:
            for o in outs:
                self.add_edge(i.src, o.dst, o.shape, o.kind)

    def merge(self, nids: Iterable[str], new: Node) -> Node:
        """Replace a set of nodes by a single node, keeping external edges."""
        group = set(nids)
        ext_in = [e for e in self._edges if e.dst in group and e.src not in group]
        ext_out = [e for e in self._edges if e.src in group and e.dst not in group]
        self.edges = [e for e in self._edges if e.src not in group and e.dst not in group]
        for nid in group:
            self.nodes.pop(nid, None)
        self.add_node(new)
        for e in ext_in:
            self.add_edge(e.src, new.id, e.shape, e.kind)
        for e in ext_out:
            self.add_edge(new.id, e.dst, e.shape, e.kind)
        return new

    # ----------------------------------------------------------- analysis
    def _reach(self, nid: str, forward: bool) -> set[str]:
        nxt: dict[str, list[str]] = {}
        for e in self._edges:
            a, b = (e.src, e.dst) if forward else (e.dst, e.src)
            nxt.setdefault(a, []).append(b)
        seen: set[str] = set()
        stack = [nid]
        while stack:
            for n in nxt.get(stack.pop(), ()):
                if n not in seen:
                    seen.add(n)
                    stack.append(n)
        return seen

    def ancestors(self, nid: str) -> set[str]:
        return self._reach(nid, forward=False)

    def descendants(self, nid: str) -> set[str]:
        return self._reach(nid, forward=True)

    def prune_to_outputs(self) -> None:
        """Drop everything that does not contribute to an output node."""
        keep: set[str] = set()
        for o in (n.id for n in self.nodes.values() if n.kind == "output"):
            keep |= {o} | self.ancestors(o)
        for nid in [n for n in self.nodes if n not in keep]:
            self.nodes.pop(nid)
        self.edges = [e for e in self._edges if e.src in keep and e.dst in keep]
