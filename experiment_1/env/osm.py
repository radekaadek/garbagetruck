"""Road graph from OpenStreetMap (Overpass API), reduced to intersections.

Data (c) OpenStreetMap contributors, ODbL. The graph is treated as undirected,
so one-way streets are ignored. Edge length is the road length in metres.
"""

from __future__ import annotations

import heapq
import itertools
import json
import math
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

MIRRORS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)
HIGHWAYS = (
    "motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|"
    "motorway_link|trunk_link|primary_link|secondary_link|tertiary_link"
)


def fetch_osm(bbox: tuple[float, float, float, float], path: Path, tries: int = 6) -> None:
    """Download drivable roads in `bbox` = (south, west, north, east) into a JSON file."""
    s, w, n, e = bbox
    query = (
        f'[out:json][timeout:90];way["highway"~"^({HIGHWAYS})$"]({s},{w},{n},{e});(._;>;);out body;'
    )
    data = urllib.parse.urlencode({"data": query}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        for url in MIRRORS:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "garbagetruck-rl"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    body = r.read()
                if len(body) > 10_000:
                    path.write_bytes(body)
                    return
            except OSError:
                pass
        time.sleep(8 * (attempt + 1))
    raise RuntimeError("Overpass API is not available, try again later")


@dataclass
class RoadGraph:
    xy: np.ndarray  # (V, 2) local coordinates in metres
    nbrs: list[list[tuple[int, float]]]  # per node: (neighbour, length), sorted by bearing
    dist: np.ndarray  # (V, V) shortest path lengths
    nxt: np.ndarray  # (V, V): nxt[t, u] = next node on the way from u to t
    lat0: float
    lon0: float

    @property
    def n(self) -> int:
        return len(self.nbrs)

    @property
    def max_degree(self) -> int:
        return max(len(a) for a in self.nbrs)

    def nearest_node(self, lat: float, lon: float) -> int:
        x, y = to_xy(lat, lon, self.lat0, self.lon0)
        return int(np.argmin(((self.xy - np.array([x, y])) ** 2).sum(axis=1)))


def to_xy(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    return (
        (lon - lon0) * 111_320.0 * math.cos(math.radians(lat0)),
        (lat - lat0) * 110_540.0,
    )


def _dijkstra(nbrs: list[list[tuple[int, float]]], src: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(nbrs)
    d = np.full(n, np.inf)
    pred = np.full(n, -1, np.int32)
    d[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        du, u = heapq.heappop(pq)
        if du > d[u]:
            continue
        for v, w in nbrs[u]:
            nd = du + w
            if nd < d[v]:
                d[v] = nd
                pred[v] = u
                heapq.heappush(pq, (nd, v))
    return d, pred


def build_graph(raw: dict) -> RoadGraph:
    coords: dict[int, tuple[float, float]] = {}
    ways: list[list[int]] = []
    for el in raw["elements"]:
        if el["type"] == "node":
            coords[el["id"]] = (el["lat"], el["lon"])
        elif el["type"] == "way":
            ways.append(el["nodes"])
    lat0 = float(np.mean([c[0] for c in coords.values()]))
    lon0 = float(np.mean([c[1] for c in coords.values()]))
    xy_all = {i: to_xy(la, lo, lat0, lon0) for i, (la, lo) in coords.items()}
    adj: dict[int, dict[int, float]] = {}
    for nodes in ways:
        for a, b in itertools.pairwise(nodes):
            if a == b or a not in xy_all or b not in xy_all:
                continue
            w = math.dist(xy_all[a], xy_all[b])
            adj.setdefault(a, {})[b] = min(w, adj.get(a, {}).get(b, w))
            adj.setdefault(b, {})[a] = min(w, adj.get(b, {}).get(a, w))
    # largest connected component
    seen: set[int] = set()
    best: list[int] = []
    for s in adj:
        if s in seen:
            continue
        comp, stack = [], [s]
        seen.add(s)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        if len(comp) > len(best):
            best = comp
    keep_comp = set(best)
    adj = {
        u: {v: w for v, w in nb.items() if v in keep_comp}
        for u, nb in adj.items()
        if u in keep_comp
    }
    # contract nodes of degree 2: keep intersections and dead ends only
    keep = [u for u, nb in adj.items() if len(nb) != 2]
    index = {u: i for i, u in enumerate(keep)}
    kept = set(keep)
    edges: dict[tuple[int, int], float] = {}
    for u in keep:
        for v, w in adj[u].items():
            prev, cur, total = u, v, w
            while cur not in kept:
                nxt = next(x for x in adj[cur] if x != prev)
                total += adj[cur][nxt]
                prev, cur = cur, nxt
            if cur != u:
                key = (index[u], index[cur])
                edges[key] = min(total, edges.get(key, total))
    n = len(keep)
    xy = np.array([xy_all[u] for u in keep])
    nbrs: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for (a, b), w in edges.items():
        nbrs[a].append((b, w))
    for a in range(n):  # sort by bearing: slot 0 points north, then clockwise
        nbrs[a].sort(
            key=lambda t, a=a: (
                math.atan2(xy[t[0], 0] - xy[a, 0], xy[t[0], 1] - xy[a, 1]) % (2 * math.pi)
            )
        )
    dist = np.empty((n, n), np.float32)
    nxt = np.empty((n, n), np.int32)
    for s in range(n):
        d, pred = _dijkstra(nbrs, s)
        dist[s] = d
        nxt[s] = pred  # pred[u] is the node before u on the path s -> u = next hop from u to s
    return RoadGraph(xy, nbrs, dist, nxt, lat0, lon0)


@lru_cache(maxsize=4)
def load_road_graph(path: str) -> RoadGraph:
    with open(path) as f:
        return build_graph(json.load(f))
