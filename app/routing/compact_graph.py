"""
compact_graph.py — array-backed street graph for the web server
===============================================================

A networkx MultiDiGraph of Kolkata costs 110–135 MB of RAM per mode
(drive / walk / bike) because every edge is a Python dict.  Render's free
tier gives the whole server 512 MB, so the three graphs cannot all stay
resident in that form.

CompactGraph keeps the same information in numpy arrays (~10 MB per graph)
and implements the small part of the networkx API the app uses:

    graph.nodes[n]["x"|"y"],  n in graph.nodes,  len(graph.nodes)
    len(graph.edges)
    graph.get_edge_data(u, v)        -> {key: {"length", "name", "highway"}}
    graph.get_edge_data(u, v, key)   -> {"length", "name", "highway"}
    graph.graph                      -> the original graph-level attributes

plus `nearest_node()` and `shortest_path()` below, which match
osmnx.distance.nearest_nodes and networkx.shortest_path(weight="length")
(Dijkstra on the minimum length over parallel edges).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

_EARTH_RADIUS_M = 6_371_009  # same constant as osmnx


def _hashable(v):
    return tuple(v) if isinstance(v, list) else v


class _NodeView:
    __slots__ = ("_g",)

    def __init__(self, g: "CompactGraph"):
        self._g = g

    def __getitem__(self, n):
        i = self._g._index(n)
        if i < 0:
            raise KeyError(n)
        return {"x": float(self._g.x[i]), "y": float(self._g.y[i])}

    def __contains__(self, n):
        return self._g._index(n) >= 0

    def __len__(self):
        return len(self._g.node_ids)

    def __iter__(self):
        return (int(n) for n in self._g.node_ids)


class _EdgeView:
    __slots__ = ("_g",)

    def __init__(self, g: "CompactGraph"):
        self._g = g

    def __len__(self):
        return len(self._g.e_v)


class CompactGraph:
    def __init__(self, nx_graph):
        nodes = sorted(nx_graph.nodes)
        self.node_ids = np.asarray(nodes, dtype=np.int64)
        self.x = np.array([nx_graph.nodes[n]["x"] for n in nodes], dtype=np.float64)
        self.y = np.array([nx_graph.nodes[n]["y"] for n in nodes], dtype=np.float64)
        self.graph = dict(nx_graph.graph)

        # All parallel edges, ordered by (u, v, key) — keeps networkx key order.
        rows = []
        for u, v, k, d in nx_graph.edges(keys=True, data=True):
            rows.append((self._index(u), self._index(v), k, d))
        rows.sort(key=lambda r: (r[0], r[1], r[2]))

        self._names: list = []
        self._hw: list = []
        name_ix: dict = {}
        hw_ix: dict = {}

        def intern(val, table, index):
            if val is None:
                return -1
            h = _hashable(val)
            if h not in index:
                index[h] = len(table)
                table.append(val)
            return index[h]

        n_e = len(rows)
        self.e_u = np.empty(n_e, dtype=np.int32)
        self.e_v = np.empty(n_e, dtype=np.int32)
        self.e_key = np.empty(n_e, dtype=np.int32)
        self.e_len = np.empty(n_e, dtype=np.float64)
        self.e_has_len = np.empty(n_e, dtype=bool)
        self.e_name = np.empty(n_e, dtype=np.int32)
        self.e_hw = np.empty(n_e, dtype=np.int32)
        for i, (ui, vi, k, d) in enumerate(rows):
            self.e_u[i], self.e_v[i], self.e_key[i] = ui, vi, k
            self.e_has_len[i] = "length" in d
            self.e_len[i] = d.get("length", 1.0)   # networkx default weight is 1
            self.e_name[i] = intern(d.get("name"), self._names, name_ix)
            self.e_hw[i] = intern(d.get("highway"), self._hw, hw_ix)

        n = len(nodes)
        self.e_ptr = np.searchsorted(self.e_u, np.arange(n + 1)).astype(np.int64)

        # Routing matrix: one entry per (u, v) with the minimum parallel length.
        pair_start = np.ones(n_e, dtype=bool)
        if n_e:
            pair_start[1:] = (self.e_u[1:] != self.e_u[:-1]) | (self.e_v[1:] != self.e_v[:-1])
        starts = np.flatnonzero(pair_start)
        p_u = self.e_u[starts]
        p_v = self.e_v[starts]
        p_len = np.minimum.reduceat(self.e_len, starts) if n_e else np.empty(0)
        self.p_ptr = np.searchsorted(p_u, np.arange(n + 1)).astype(np.int64)
        self.p_v = p_v.astype(np.int32)
        self.p_len = p_len.astype(np.float64)

        self.nodes = _NodeView(self)
        self.edges = _EdgeView(self)

    # ── lookups ─────────────────────────────────────────────────────────────
    def _index(self, n) -> int:
        i = int(np.searchsorted(self.node_ids, n))
        return i if i < len(self.node_ids) and self.node_ids[i] == n else -1

    def _pair_slot(self, ui: int, vi: int) -> int:
        a, b = self.p_ptr[ui], self.p_ptr[ui + 1]
        j = a + int(np.searchsorted(self.p_v[a:b], vi))
        return j if j < b and self.p_v[j] == vi else -1

    def _edge_dict(self, i: int) -> dict:
        d = {}
        if self.e_has_len[i]:
            d["length"] = float(self.e_len[i])
        if self.e_name[i] >= 0:
            d["name"] = self._names[self.e_name[i]]
        if self.e_hw[i] >= 0:
            d["highway"] = self._hw[self.e_hw[i]]
        return d

    def get_edge_data(self, u, v, key=None, default=None):
        ui, vi = self._index(u), self._index(v)
        if ui < 0 or vi < 0:
            return default
        a, b = self.e_ptr[ui], self.e_ptr[ui + 1]
        idx = [i for i in range(a, b) if self.e_v[i] == vi]
        if not idx:
            return default
        if key is None:
            return {int(self.e_key[i]): self._edge_dict(i) for i in idx}
        for i in idx:
            if self.e_key[i] == key:
                return self._edge_dict(i)
        return default


def nearest_node(graph, X: float, Y: float, return_dist: bool = False):
    """Great-circle nearest node, as osmnx.distance.nearest_nodes for scalar X/Y."""
    if not isinstance(graph, CompactGraph):
        import osmnx as ox
        return ox.distance.nearest_nodes(graph, X=X, Y=Y, return_dist=return_dist)
    lat1, lon1 = np.radians(Y), np.radians(X)
    lat2, lon2 = np.radians(graph.y), np.radians(graph.x)
    h = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    i = int(np.argmin(h))
    node = int(graph.node_ids[i])
    if return_dist:
        return node, float(2 * _EARTH_RADIUS_M * np.arcsin(np.sqrt(min(1.0, h[i]))))
    return node


def shortest_path(graph: CompactGraph, src, dst, penalty: dict | None = None):
    """
    Dijkstra on min parallel length × penalty[(u, v)]; returns a node list or
    None when no path exists (as osmnx.shortest_path does).
    """
    si, di = graph._index(src), graph._index(dst)
    if si < 0 or di < 0:
        return None
    if si == di:
        return [src]
    data = graph.p_len
    if penalty:
        data = data.copy()
        for (u, v), f in penalty.items():
            j = graph._pair_slot(graph._index(u), graph._index(v))
            if j >= 0:
                data[j] *= f
    n = len(graph.node_ids)
    # Explicit zero-length edges must stay edges: shift them by a negligible amount.
    data = np.where(data == 0, 1e-12, data)
    m = csr_matrix((data, graph.p_v, graph.p_ptr), shape=(n, n))
    dist, pred = dijkstra(m, directed=True, indices=si, return_predecessors=True)
    if not np.isfinite(dist[di]):
        return None
    path = [di]
    while path[-1] != si:
        path.append(pred[path[-1]])
    return [int(graph.node_ids[i]) for i in reversed(path)]
