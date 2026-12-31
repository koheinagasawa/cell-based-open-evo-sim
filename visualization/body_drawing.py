"""Backend-neutral body geometry and drawing shared by catalogs and experiments."""

from __future__ import annotations

from dataclasses import dataclass

from matplotlib.collections import EllipseCollection, LineCollection

PROFILE_COLORS = {0: "#2ca02c", 1: "#d62728", 2: "#4c78a8"}


@dataclass(frozen=True)
class Body:
    ids: list[str]
    positions: list[list[float]]
    profiles: list[int]
    bonds: list[tuple[str, str]]


def bond_neighbors(body: Body) -> dict[str, set[str]]:
    neighbors: dict[str, set[str]] = {cid: set() for cid in body.ids}
    for a, b in body.bonds:
        if a not in neighbors or b not in neighbors:
            raise ValueError(f"bond references unknown cell: {(a, b)}")
        neighbors[a].add(b)
        neighbors[b].add(a)
    return neighbors


def connected_pieces(body: Body) -> list[Body]:
    """Split a body into physically connected pieces, largest first.

    Cell death can cut one Agent into separate pieces that still share an ID, so
    an Agent's cell count is not the size of a connected body. Equal sizes keep
    the order of their first cell in ``body.ids``.
    """
    neighbors = bond_neighbors(body)
    unseen = set(body.ids)
    pieces = []
    for root in body.ids:
        if root not in unseen:
            continue
        unseen.discard(root)
        members, stack = {root}, [root]
        while stack:
            for other in neighbors[stack.pop()] & unseen:
                unseen.discard(other)
                members.add(other)
                stack.append(other)
        keep = [i for i, cid in enumerate(body.ids) if cid in members]
        pieces.append(
            Body(
                [body.ids[i] for i in keep],
                [body.positions[i] for i in keep],
                [body.profiles[i] for i in keep],
                [b for b in body.bonds if b[0] in members],
            )
        )
    return sorted(pieces, key=lambda piece: -len(piece.ids))


def draw_body(
    ax,
    body: Body,
    *,
    line_width: float = 1.0,
    center: bool = True,
    color: str | None = None,
) -> None:
    """Draw unit-diameter cells and bonds; an empty body draws nothing.

    ``color`` replaces the per-Profile colors.
    """
    if not body.ids:
        return
    cx = cy = 0.0
    if center:
        cx = sum(p[0] for p in body.positions) / len(body.positions)
        cy = sum(p[1] for p in body.positions) / len(body.positions)
    pts = [(x - cx, y - cy) for x, y in body.positions]
    at = dict(zip(body.ids, pts))
    ax.add_collection(
        LineCollection(
            [(at[a], at[b]) for a, b in body.bonds],
            colors="#222222",
            lw=line_width,
            zorder=3,
        )
    )
    ax.add_collection(
        EllipseCollection(
            [1.0] * len(pts),
            [1.0] * len(pts),
            [0.0] * len(pts),
            units="xy",
            offsets=pts,
            offset_transform=ax.transData,
            facecolors=[color or PROFILE_COLORS[p] for p in body.profiles],
            edgecolors="white",
            linewidths=0.4,
            zorder=2,
        )
    )
