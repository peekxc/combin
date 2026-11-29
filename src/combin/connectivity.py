"""Contains dynamic graph connectivity data structures: DisjointSet, RandomizedCutset, EulerTourTree, and DynamicGraph."""

from collections.abc import Iterable
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import ensure

DynamicMode: TypeAlias = Literal["las_vegas", "monte_carlo", "exact"]


def _as_edges_2d(edges: ArrayLike) -> NDArray[np.int64]:
    arr = np.asarray(edges, dtype=np.int64)
    arr_2d = np.ascontiguousarray(np.atleast_2d(arr), dtype=np.int64)
    ensure(
        arr_2d.ndim == 2 and arr_2d.shape[1] == 2,
        "edges must have shape (2,) or (m, 2)",
    )
    return arr_2d


class DisjointSet:
    """Incremental Disjoint-Set (Union-Find) data structure with union-by-size and $O(1)$ rollback.

    This class maintains a partition of `{0, 1, ..., n - 1}` into disjoint connected components
    using Tarjan's single-array signed-root encoding in Rust, supporting incremental edge merges,
    connectivity queries, component labeling, and state rollback to prior snapshots.
    """

    def __init__(self, n: int = 0) -> None:
        ensure(n >= 0, "number of vertices n must be non-negative")
        self._inner = _core.PyDisjointSet(int(n))

    def __len__(self) -> int:
        return self._inner.num_vertices()

    @property
    def num_vertices(self) -> int:
        """Return the number of vertices `n` in the disjoint-set."""
        return self._inner.num_vertices()

    @property
    def num_components(self) -> int:
        """Return the current number of disjoint connected components."""
        return self._inner.num_components()

    def find(self, u: int) -> int:
        """Find the canonical root representative of vertex `u` in $O(\\log n)$ time.

        Args:
            u: Vertex index in `[0, n)`.

        Returns:
            Root vertex index of the component containing `u`.
        """
        return self._inner.find(int(u))

    def union(self, u: int, v: int) -> bool:
        """Merge the connected components containing vertices `u` and `v`.

        Args:
            u: First endpoint in `[0, n)`.
            v: Second endpoint in `[0, n)`.

        Returns:
            True if two distinct components were merged, False if `u` and `v` were already connected.
        """
        return self._inner.union(int(u), int(v))

    def union_batch(self, edges: ArrayLike) -> int:
        """Merge a batch of undirected edges of shape `(2,)` or `(m, 2)`.

        Args:
            edges: Array-like of vertex index pairs `(u, v)`.

        Returns:
            Number of edge insertions that merged previously distinct components.
        """
        return self._inner.union_batch(_as_edges_2d(edges))

    def connected(self, u: int, v: int) -> bool:
        """Check whether vertices `u` and `v` belong to the same connected component.

        Args:
            u: First vertex index in `[0, n)`.
            v: Second vertex index in `[0, n)`.

        Returns:
            True if `u` and `v` share the same component root, False otherwise.
        """
        return self._inner.connected(int(u), int(v))

    def connected_batch(self, pairs: ArrayLike) -> NDArray[np.bool_]:
        """Evaluate pairwise connectivity across a 2D array of vertex pairs `(m, 2)`.

        Args:
            pairs: Array-like of vertex index pairs `(u, v)` of shape `(2,)` or `(m, 2)`.

        Returns:
            1D boolean NumPy array indicating connectivity for each pair.
        """
        return self._inner.connected_batch(_as_edges_2d(pairs))

    def component_size(self, u: int) -> int:
        """Return the cardinality of the connected component containing vertex `u`.

        Args:
            u: Vertex index in `[0, n)`.

        Returns:
            Number of vertices in `u`'s component.
        """
        return self._inner.component_size(int(u))

    def snapshot(self) -> int:
        """Record an $O(1)$ rollback snapshot token capturing the current union history length.

        Returns:
            Integer snapshot token accepted by `rollback`.
        """
        return self._inner.snapshot()

    def rollback(self, snapshot: int) -> None:
        """Revert all union merges performed after `snapshot` in $O(1)$ time per undone merge.

        Args:
            snapshot: Token previously returned by `snapshot()`.
        """
        self._inner.rollback(int(snapshot))

    def component_labels(self) -> NDArray[np.uint64]:
        """Assign contiguous 0-based component IDs in `[0, num_components)` to all `n` vertices.

        Returns:
            1D `uint64` array of length `n` mapping each vertex to its canonical component label.
        """
        return self._inner.component_labels()


class RandomizedCutset:
    r"""Kapron-King-Mountjoy (KKM13) XOR-based $\ell_0$ cutset sampler on `n` vertices.

    This class maintains a linear $\mathbb{F}_2$ XOR sketch over dyadic geometric subsampling
    levels at each vertex $u \in \{0, \dots, n - 1\}$, encoding each undirected edge $\{u, v\}$
    by its 1-based colexicographical 2-combination rank $\tilde{r}_e = \binom{\max(u,v)}{2} + \min(u,v) + 1$
    paired with a 64-bit SplitMix64 checksum tag. Taking the bitwise XOR of vertex sketches over
    any subset $S \subset V$ cancels every internal edge ($\tilde{r}_e \oplus \tilde{r}_e = 0$)
    and isolates a single crossing edge in $\partial(S) = E(S, V \setminus S)$.
    """

    def __init__(self, n: int = 0, num_trials: int = 8, seed: int = 42) -> None:
        ensure(n >= 0, "number of vertices n must be non-negative")
        self._inner = _core.PyRandomizedCutset(int(n), int(num_trials), int(seed))

    @property
    def num_vertices(self) -> int:
        """Return the number of vertices `n`."""
        return self._inner.num_vertices()

    @property
    def num_edges(self) -> int:
        """Return the number of currently active undirected edges."""
        return self._inner.num_edges()

    @property
    def num_levels(self) -> int:
        """Return the number of dyadic geometric subsampling levels per trial."""
        return self._inner.num_levels()

    @property
    def num_trials(self) -> int:
        """Return the number of independent hash trials."""
        return self._inner.num_trials()

    def insert_edge(self, u: int, v: int) -> bool:
        """Insert undirected edge `{u, v}` into the XOR sketches of endpoints `u` and `v`.

        Args:
            u: First endpoint in `[0, n)`.
            v: Second endpoint in `[0, n)`.

        Returns:
            True if the edge was newly inserted, False if it was already active.
        """
        return self._inner.insert_edge(int(u), int(v))

    def delete_edge(self, u: int, v: int) -> bool:
        """Delete undirected edge `{u, v}` from the XOR sketches of endpoints `u` and `v`.

        Args:
            u: First endpoint in `[0, n)`.
            v: Second endpoint in `[0, n)`.

        Returns:
            True if the edge was present and removed, False otherwise.
        """
        return self._inner.delete_edge(int(u), int(v))

    def toggle_edge(self, u: int, v: int) -> bool:
        """Toggle undirected edge `{u, v}` in the XOR sketch (`e ^ e = 0`).

        Args:
            u: First endpoint in `[0, n)`.
            v: Second endpoint in `[0, n)`.

        Returns:
            True if the edge is now active, False if it was removed.
        """
        return self._inner.toggle_edge(int(u), int(v))

    def sample_cut_edge(self, subset: Iterable[int]) -> tuple[int, int] | None:
        """Sample an active crossing edge `{u, v}` in the cutset $\\partial(S) = E(S, V \\setminus S)$.

        Args:
            subset: Iterable of vertex indices defining the cut subset $S \\subset V$.

        Returns:
            Canonical edge tuple `(u, v)` (`u < v`) crossing between `subset` and its complement,
            or `None` if no crossing edge is isolated.
        """
        verts = [int(u) for u in subset]
        return self._inner.sample_cut_edge(verts)


class EulerTourTree:
    """Dynamic forest data structure backed by a flat-arena implicit Treap over Euler tours.

    This class maintains a forest of unrooted trees on `{0, 1, ..., n - 1}` under $O(\\log n)$
    `link`, `cut`, `reroot`, `connected`, and `component_size` operations, while aggregating
    bottom-up XOR cutset sketches across every tree component.
    """

    def __init__(self, n: int = 0, num_trials: int = 4, seed: int = 42) -> None:
        ensure(n >= 0, "number of vertices n must be non-negative")
        self._inner = _core.PyEulerTourTree(int(n), int(num_trials), int(seed))

    def __len__(self) -> int:
        return self._inner.num_vertices()

    @property
    def num_vertices(self) -> int:
        """Return the number of vertices `n` in the forest."""
        return self._inner.num_vertices()

    @property
    def num_components(self) -> int:
        """Return the current number of tree components in the forest."""
        return self._inner.num_components()

    @property
    def num_edges(self) -> int:
        """Return the current number of undirected tree edges in the forest."""
        return self._inner.num_edges()

    def has_edge(self, u: int, v: int) -> bool:
        """Check whether `{u, v}` is currently an active tree edge in the forest.

        Args:
            u: First endpoint in `[0, n)`.
            v: Second endpoint in `[0, n)`.

        Returns:
            True if `{u, v}` is present in the forest, False otherwise.
        """
        return self._inner.has_edge(int(u), int(v))

    def connected(self, u: int, v: int) -> bool:
        """Check whether vertices `u` and `v` lie in the same tree of the forest in $O(\\log n)$ time.

        Args:
            u: First vertex index in `[0, n)`.
            v: Second vertex index in `[0, n)`.

        Returns:
            True if `u` and `v` belong to the same tree component, False otherwise.
        """
        return self._inner.connected(int(u), int(v))

    def component_size(self, u: int) -> int:
        """Return the number of vertices in the tree component containing `u` in $O(\\log n)$ time.

        Args:
            u: Vertex index in `[0, n)`.

        Returns:
            Cardinality of `u`'s tree component.
        """
        return self._inner.component_size(int(u))

    def reroot(self, u: int) -> None:
        """Cyclically rotate the Euler tour of `u`'s tree so that vertex `u` is the tour root.

        Args:
            u: New root vertex index in `[0, n)`.
        """
        self._inner.reroot(int(u))

    def link(self, u: int, v: int) -> bool:
        """Link two distinct tree components by inserting tree edge `{u, v}` in $O(\\log n)$ time.

        Args:
            u: First endpoint in `[0, n)`.
            v: Second endpoint in `[0, n)`.

        Returns:
            True if the trees were linked, False if `u` and `v` were already in the same tree.
        """
        return self._inner.link(int(u), int(v))

    def cut(self, u: int, v: int) -> bool:
        """Delete tree edge `{u, v}` from the forest, splitting its tree into two components.

        Args:
            u: First endpoint in `[0, n)`.
            v: Second endpoint in `[0, n)`.

        Returns:
            True if `{u, v}` was present and removed, False otherwise.
        """
        return self._inner.cut(int(u), int(v))

    def component_vertices(self, u: int) -> NDArray[np.uint64]:
        """Return the 1D `uint64` array of all vertices in the tree component containing `u`.

        Args:
            u: Vertex index in `[0, n)`.

        Returns:
            1D `uint64` array of vertex indices in `u`'s connected tree component.
        """
        return self._inner.component_vertices(int(u))


class DynamicGraph:
    """Unified fully dynamic undirected graph connectivity engine on `n` vertices.

    This class maintains a spanning forest in an internal `EulerTourTree` paired with a
    bottom-up `RandomizedCutset` XOR sketch over non-tree edges. When a spanning-tree edge
    is deleted, the smaller resulting subtree queries its aggregated XOR cutset sketch in
    $O(1)$ tree operations to locate a replacement edge reconnecting the cut.
    """

    def __init__(
        self,
        n: int = 0,
        mode: DynamicMode = "las_vegas",
        num_trials: int = 8,
        seed: int = 42,
    ) -> None:
        ensure(n >= 0, "number of vertices n must be non-negative")
        self._mode: DynamicMode = mode
        self._inner = _core.PyDynamicGraph(
            int(n), str(mode), int(num_trials), int(seed)
        )

    def __len__(self) -> int:
        return self._inner.num_vertices()

    @property
    def mode(self) -> DynamicMode:
        """Return the active replacement-edge search mode (`"las_vegas"`, `"monte_carlo"`, or `"exact"`)."""
        return self._mode

    @property
    def num_vertices(self) -> int:
        """Return the number of vertices `n` in the graph."""
        return self._inner.num_vertices()

    @property
    def num_components(self) -> int:
        """Return the current number of connected components."""
        return self._inner.num_components()

    @property
    def num_edges(self) -> int:
        """Return the total number of active undirected edges (tree + non-tree)."""
        return self._inner.num_edges()

    def has_edge(self, u: int, v: int) -> bool:
        """Check whether undirected edge `{u, v}` is currently present in the graph.

        Args:
            u: First endpoint in `[0, n)`.
            v: Second endpoint in `[0, n)`.

        Returns:
            True if `{u, v}` is an active tree or non-tree edge, False otherwise.
        """
        return self._inner.has_edge(int(u), int(v))

    def is_tree_edge(self, u: int, v: int) -> bool:
        """Check whether `{u, v}` is currently part of the maintained spanning forest.

        Args:
            u: First endpoint in `[0, n)`.
            v: Second endpoint in `[0, n)`.

        Returns:
            True if `{u, v}` is a spanning-forest tree edge, False otherwise.
        """
        return self._inner.is_tree_edge(int(u), int(v))

    def insert_edge(self, u: int, v: int) -> bool:
        """Insert undirected edge `{u, v}` into the dynamic graph.

        Args:
            u: First endpoint in `[0, n)`.
            v: Second endpoint in `[0, n)`.

        Returns:
            True if `{u, v}` was newly inserted, False if it was already present.
        """
        return self._inner.insert_edge(int(u), int(v))

    def delete_edge(self, u: int, v: int) -> bool:
        """Delete undirected edge `{u, v}` and automatically reconnect the spanning forest if a replacement edge exists.

        Args:
            u: First endpoint in `[0, n)`.
            v: Second endpoint in `[0, n)`.

        Returns:
            True if `{u, v}` was present and deleted, False otherwise.
        """
        return self._inner.delete_edge(int(u), int(v))

    def insert_batch(self, edges: ArrayLike) -> int:
        """Insert a 2D batch of undirected edges of shape `(2,)` or `(m, 2)`.

        Args:
            edges: Array-like of vertex index pairs `(u, v)`.

        Returns:
            Number of newly inserted edges.
        """
        return self._inner.insert_batch(_as_edges_2d(edges))

    def delete_batch(self, edges: ArrayLike) -> int:
        """Delete a 2D batch of undirected edges of shape `(2,)` or `(m, 2)`.

        Args:
            edges: Array-like of vertex index pairs `(u, v)`.

        Returns:
            Number of deleted edges.
        """
        return self._inner.delete_batch(_as_edges_2d(edges))

    def connected(self, u: int, v: int) -> bool:
        """Check whether vertices `u` and `v` lie in the same connected component in $O(\\log n)$ time.

        Args:
            u: First vertex index in `[0, n)`.
            v: Second vertex index in `[0, n)`.

        Returns:
            True if a path exists between `u` and `v`, False otherwise.
        """
        return self._inner.connected(int(u), int(v))

    def connected_batch(self, pairs: ArrayLike) -> NDArray[np.bool_]:
        """Evaluate pairwise connectivity across a 2D array of vertex pairs `(m, 2)`.

        Args:
            pairs: Array-like of vertex index pairs `(u, v)` of shape `(2,)` or `(m, 2)`.

        Returns:
            1D boolean NumPy array indicating connectivity for each query pair.
        """
        return self._inner.connected_batch(_as_edges_2d(pairs))

    def component_size(self, u: int) -> int:
        """Return the number of vertices in the connected component containing `u`.

        Args:
            u: Vertex index in `[0, n)`.

        Returns:
            Cardinality of `u`'s connected component.
        """
        return self._inner.component_size(int(u))
