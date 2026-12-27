"""Weisfeiler-Lehman canonicalization for ComfyUI workflow graphs (Inc 7c, C6, GR-22/GR-23).

Produces a relabel-invariant, wiring-sensitive canonical workflow dict so two
graphs can be compared for structural + literal equality regardless of arbitrary
node-id assignment (e.g. template vs NodeAllocator ids).
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from typing import Any


def _is_link(val: Any, node_ids: set[str]) -> bool:
    return (
        isinstance(val, list)
        and len(val) == 2
        and isinstance(val[0], str)
        and isinstance(val[1], int)
        and not isinstance(val[1], bool)
        and val[0] in node_ids
    )


def _hash_payload(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


_EXACT_INT_LIMIT = 2**53


def _normalize_literal(val: Any) -> Any:
    """Normalise literals so ``1`` and ``1.0`` hash (and compare) identically.

    Bools stay bools. An int exactly representable as a float becomes a float; integral floats
    stay floats (and ``-0.0`` becomes ``0.0``). Huge ints keep full precision.
    """
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return float(val) if abs(val) <= _EXACT_INT_LIMIT else val
    if isinstance(val, float):
        return 0.0 if val == 0.0 else val
    if isinstance(val, dict):
        return {k: _normalize_literal(v) for k, v in sorted(val.items())}
    if isinstance(val, list):
        return [_normalize_literal(v) for v in val]
    return val


_OUTPUT_CLASS_TYPES: frozenset[str] = frozenset({"SaveImage"})


def prune_unreachable(wf: dict[str, Any]) -> dict[str, Any]:
    """Return ``wf`` restricted to nodes reachable (via input links) from a ``SaveImage``.

    ComfyUI only executes nodes an output node depends on, so orphan nodes
    (e.g. a skipped FaceDetailer left in a recorded graph) cannot affect the
    image and must not affect the canonical hash. A graph with no output node
    is returned unchanged (nothing to anchor reachability on).
    """
    roots = [nid for nid, n in wf.items() if n.get("class_type") in _OUTPUT_CLASS_TYPES]
    if not roots:
        return wf
    node_ids = set(wf)
    seen: set[str] = set()
    stack = list(roots)
    while stack:
        nid = stack.pop()
        if nid in seen:
            continue
        seen.add(nid)
        for val in wf[nid].get("inputs", {}).values():
            if _is_link(val, node_ids) and val[0] not in seen:
                stack.append(val[0])
    return {nid: n for nid, n in wf.items() if nid in seen}


def canonicalize(wf: dict[str, Any]) -> dict[str, Any]:
    """Return a relabel-invariant, wiring-sensitive canonical copy of ``wf``.

    Nodes unreachable from every ``SaveImage`` are pruned first (see
    ``prune_unreachable``): they are never executed, so they are not part of
    the recorded image's identity.

    Algorithm (Weisfeiler-Lehman refinement + canonical sink BFS):
      1. Initial color of each node ``u`` = hash of ``(class_type, sorted literal inputs)``.
      2. Refine colors up to ``|V|`` rounds until the partition stabilizes:
         each round hashes ``(own_color, sorted in-edges (input_key, src_color, slot),
         sorted out-edges (dst_color, input_key, slot))``.
      3. Break any remaining color ties via a canonical BFS starting from sink
         nodes (out-degree 0, sorted by color), traversing in-edges in
         ``(input_key, src_color, slot)`` order.
      4. Relabel nodes to ``"0"``, ``"1"``, ..., ``str(N - 1)`` in canonical order
         and rewrite all internal link references accordingly.
    """
    if not wf:
        return {}

    wf = prune_unreachable(wf)
    node_ids = set(wf.keys())

    # Precompute literal inputs, in-edges, and out-edges.
    in_edges: dict[str, list[tuple[str, str, int]]] = {u: [] for u in node_ids}
    out_edges: dict[str, list[tuple[str, str, int]]] = {u: [] for u in node_ids}
    colors: dict[str, str] = {}

    for u in node_ids:
        node = wf[u]
        class_type = node.get("class_type", "")
        inputs = node.get("inputs", {})
        literals: list[tuple[str, Any]] = []
        for key in sorted(inputs.keys()):
            val = inputs[key]
            if _is_link(val, node_ids):
                src, slot = val[0], val[1]
                in_edges[u].append((key, src, slot))
                out_edges[src].append((u, key, slot))
            else:
                literals.append((key, _normalize_literal(val)))
        colors[u] = _hash_payload([class_type, literals])

    # Iterative Weisfeiler-Lehman color refinement (<= |V| rounds).
    prev_partition_size = len(set(colors.values()))
    for _ in range(len(node_ids)):
        next_colors: dict[str, str] = {}
        for u in node_ids:
            in_sig = sorted((key, colors[src], slot) for key, src, slot in in_edges[u])
            out_sig = sorted((colors[dst], key, slot) for dst, key, slot in out_edges[u])
            next_colors[u] = _hash_payload([colors[u], in_sig, out_sig])
        colors = next_colors
        partition_size = len(set(colors.values()))
        if partition_size == prev_partition_size:
            break
        prev_partition_size = partition_size

    # Canonical BFS from sink nodes (out-degree 0) to break any remaining ties.
    sinks = sorted(
        (u for u in node_ids if not out_edges[u]),
        key=lambda u: colors[u],
    )
    bfs_rank: dict[str, int] = {}
    queue: deque[str] = deque(sinks)
    for u in sinks:
        bfs_rank[u] = len(bfs_rank)

    while queue:
        u = queue.popleft()
        for _key, src, _slot in sorted(in_edges[u], key=lambda e: (e[0], colors[e[1]], e[2])):
            if src not in bfs_rank:
                bfs_rank[src] = len(bfs_rank)
                queue.append(src)

    # Include any disconnected / cyclic nodes not reached from sinks.
    for u in sorted((n for n in node_ids if n not in bfs_rank), key=lambda n: colors[n]):
        bfs_rank[u] = len(bfs_rank)

    ordered = sorted(node_ids, key=lambda u: (colors[u], bfs_rank[u]))
    id_map = {old_id: str(idx) for idx, old_id in enumerate(ordered)}

    canonical: dict[str, Any] = {}
    for old_id in ordered:
        node = wf[old_id]
        new_inputs: dict[str, Any] = {}
        for key in sorted(node.get("inputs", {}).keys()):
            val = node["inputs"][key]
            if _is_link(val, node_ids):
                new_inputs[key] = [id_map[val[0]], val[1]]
            else:
                new_inputs[key] = _normalize_literal(val)
        canonical[id_map[old_id]] = {
            "class_type": node.get("class_type", ""),
            "inputs": new_inputs,
        }

    return canonical
