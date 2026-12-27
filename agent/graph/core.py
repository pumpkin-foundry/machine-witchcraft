"""Core ComfyUI workflow-graph primitives (node lookup, patching, reservation)."""

from typing import Any

# 8 is the VAE's spatial downscale; Flux's 2x2 patchification wants the
# latent's dims even, i.e. 16 in pixel space. Snapping UP (never to
# nearest) guarantees the tile is never smaller than the scaled crop.
_TILE_MULTIPLE = 16

_NODE_MAP: dict[str, tuple[str, str]] = {
    "prompt": ("6", "text"),
    "width": ("27", "width"),
    "height": ("27", "height"),
    "seed": ("25", "noise_seed"),
    "steps": ("17", "steps"),
    "cfg": ("26", "guidance"),
}


def _require_node(wf: dict[str, Any], node_id: str) -> None:
    if node_id not in wf:
        raise KeyError(f"node {node_id} not found in workflow template")


def _patch(wf: dict[str, Any], node_id: str, key: str, value: Any) -> None:
    _require_node(wf, node_id)
    wf[node_id]["inputs"][key] = value


def reserve(wf: dict[str, Any], node_id: str) -> None:
    """Guard against injecting a node at an id the template already owns.

    This is the single place the "node id already exists" collision check
    lives -- every injector (currently just apply_loras(), later the
    ControlNet and detail-region-inpaint phases) must call this instead of
    duplicating the check inline, so the error message and semantics stay
    consistent as more node ranges come into use.

    Args:
        wf: The workflow graph dict being mutated.
        node_id: The node id about to be injected.

    Raises:
        ValueError: If ``node_id`` already exists in ``wf``.
    """
    if node_id in wf:
        raise ValueError(
            f"cannot inject node at id {node_id!r} -- it already exists in the workflow template"
        )


def _snap_up(value: int, multiple: int) -> int:
    """Round ``value`` up to the next multiple of ``multiple``.

    Never rounds down -- the caller relies on this to guarantee a sampled
    tile is never smaller than the scale that was computed for it.

    Args:
        value: The value to round up.
        multiple: The multiple to snap to.

    Returns:
        The smallest multiple of ``multiple`` that is ``>= value``.
    """
    return -(-value // multiple) * multiple


def _max_numeric_id(wf: dict[str, Any]) -> int:
    """Return the highest integer node id in ``wf``, or ``-1`` if none are numeric."""
    highest = -1
    for key in wf:
        if isinstance(key, str) and key.isdigit():
            val = int(key)
            if val > highest:
                highest = val
    return highest


class NodeAllocator:
    """Monotonic, deterministic node-id allocator for new graph injectors.

    Single-owner rule: a workflow build should create one ``NodeAllocator``
    and pass it through all new injectors. If two allocators are nonetheless
    constructed on the same ``wf``, ``add()`` skips any already-present key
    before calling ``reserve()`` so they still yield strictly disjoint ids.

    New injectors must emit only ids ``>= floor`` (default ``1000``), keeping
    them strictly disjoint from template nodes (``0-99``) and all legacy
    injector bands (``100-519``).
    """

    def __init__(self, wf: dict[str, Any], *, floor: int = 1000) -> None:
        if floor < 1000:
            raise ValueError(f"NodeAllocator floor must be >= 1000, got {floor}")
        self._floor = floor
        self._next = max(floor, _max_numeric_id(wf) + 1)

    @property
    def floor(self) -> int:
        """Minimum numeric id this allocator will ever emit."""
        return self._floor

    def add(self, wf: dict[str, Any], class_type: str, inputs: dict[str, Any]) -> str:
        """Allocate the next free id >= floor, reserve it, insert the node, and return the id."""
        while str(self._next) in wf:
            self._next += 1
        node_id = str(self._next)
        reserve(wf, node_id)
        wf[node_id] = {"inputs": inputs, "class_type": class_type}
        self._next += 1
        return node_id
