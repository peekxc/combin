//! Dynamic graph connectivity data structures:
//! - [`DisjointSet`]: Incremental Union-Find with union-by-size and $O(1)$ rollback snapshots.
//! - [`RandomizedCutset`]: Kapron-King-Mountjoy (KKM13) XOR-based $\ell_0$ cutset sampler using
//!   1-based colexicographical 2-combination edge ranks and 64-bit SplitMix64 checksums.
//! - [`EulerTourTree`]: Flat-arena implicit Treap maintaining Euler tours of a dynamic forest
//!   with $O(\log n)$ `link`, `cut`, `reroot`, `connected`, and $O(1)$ subtree XOR cutset aggregation.
//! - [`DynamicGraph`]: Unified fully dynamic graph connectivity solver combining `EulerTourTree`
//!   and `RandomizedCutset` with configurable `"las_vegas"`, `"monte_carlo"`, and `"exact"` modes.

use std::collections::{BTreeMap, BTreeSet};

use combin_core::{rank_rows, CombinError};
use combin_hash::splitmix64_mix;
use ndarray::{Array1, Array2, ArrayView2, Zip};

const TAG_SALT: u64 = 0x9e37_79b9_7f4a_7c15;
const NONE_IDX: u32 = u32::MAX;

/// Encodes an undirected edge `{u, v}` (`u != v`) as its 1-based colexicographical 2-combination
/// rank `C(max(u, v), 2) + min(u, v) + 1`.
#[inline]
pub fn encode_edge_id(u: usize, v: usize, n: usize) -> Result<u64, CombinError> {
    if u >= n || v >= n || u == v {
        return Err(CombinError::InvalidArgument(
            "edge endpoints must be distinct indices in 0..n",
        ));
    }
    let (lo, hi) = if u < v {
        (u as u64, v as u64)
    } else {
        (v as u64, u as u64)
    };
    Ok((hi * (hi - 1)) / 2 + lo + 1)
}

/// Decodes a 1-based colexicographical 2-combination edge ID back into `(u, v)` with `0 <= u < v < n`.
#[inline]
pub fn decode_edge_id(edge_id: u64, n: usize) -> Option<(usize, usize)> {
    if edge_id == 0 {
        return None;
    }
    let r = (edge_id - 1) as u128;
    let hi = (8 * r + 1).isqrt().div_ceil(2) as usize;
    let tri = (hi as u128 * (hi.saturating_sub(1)) as u128) / 2;
    if r < tri {
        return None;
    }
    let lo = (r - tri) as usize;
    (lo < hi && hi < n).then_some((lo, hi))
}

#[inline]
const fn edge_tag(edge_id: u64) -> u64 {
    splitmix64_mix(edge_id ^ TAG_SALT)
}

#[inline]
fn check_edge_row(row: ndarray::ArrayView1<'_, i64>) -> Result<(usize, usize), CombinError> {
    if row[0] < 0 || row[1] < 0 {
        return Err(CombinError::InvalidArgument(
            "vertex indices must be non-negative",
        ));
    }
    Ok((row[0] as usize, row[1] as usize))
}

// ============================================================================
// 1. DisjointSet (Union-Find with Union-by-Size & O(1) Rollback History)
// ============================================================================

/// Incremental Disjoint-Set (Union-Find) data structure with union-by-size and rollback support.
///
/// Uses Tarjan's single-array signed encoding: `parent_or_size[u] < 0` indicates that `u` is a
/// root of a component of size `-parent_or_size[u]`, while `parent_or_size[u] >= 0` stores the
/// parent vertex index.
#[derive(Debug, Clone)]
pub struct DisjointSet {
    n: usize,
    parent_or_size: Vec<i64>,
    num_components: usize,
    history: Vec<(usize, usize, i64)>,
}

impl DisjointSet {
    /// Creates a new `DisjointSet` of `n` isolated vertices `{0, 1, ..., n - 1}`.
    pub fn new(n: usize) -> Self {
        Self {
            n,
            parent_or_size: vec![-1i64; n],
            num_components: n,
            history: Vec::new(),
        }
    }

    /// Returns the number of vertices `n`.
    #[inline]
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Returns `true` if the disjoint-set contains zero vertices.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Returns the current number of connected components.
    #[inline]
    pub const fn num_components(&self) -> usize {
        self.num_components
    }

    /// Finds the canonical root representative of vertex `u` in $O(\log n)$ time without mutating
    /// the rollback history.
    #[inline]
    pub fn find(&self, mut u: usize) -> Result<usize, CombinError> {
        if u >= self.n {
            return Err(CombinError::InvalidArgument(
                "vertex index out of bounds in DisjointSet",
            ));
        }
        while self.parent_or_size[u] >= 0 {
            u = self.parent_or_size[u] as usize;
        }
        Ok(u)
    }

    /// Returns `true` if `u` and `v` belong to the same connected component.
    #[inline]
    pub fn connected(&self, u: usize, v: usize) -> Result<bool, CombinError> {
        Ok(self.find(u)? == self.find(v)?)
    }

    /// Returns the cardinality of the connected component containing vertex `u`.
    #[inline]
    pub fn component_size(&self, u: usize) -> Result<usize, CombinError> {
        let root = self.find(u)?;
        Ok((-self.parent_or_size[root]) as usize)
    }

    /// Merges the connected components containing `u` and `v` by size, recording the transition
    /// on the rollback stack. Returns `true` if two distinct components were merged.
    pub fn union(&mut self, u: usize, v: usize) -> Result<bool, CombinError> {
        let (ru, rv) = (self.find(u)?, self.find(v)?);
        if ru == rv {
            return Ok(false);
        }
        let (size_u, size_v) = (-self.parent_or_size[ru], -self.parent_or_size[rv]);
        let (large, small) = if size_u >= size_v { (ru, rv) } else { (rv, ru) };
        self.history
            .push((small, large, self.parent_or_size[large]));
        self.parent_or_size[large] = -(size_u + size_v);
        self.parent_or_size[small] = large as i64;
        self.num_components -= 1;
        Ok(true)
    }

    /// Merges a 2D `(m, 2)` batch of undirected edges, returning the number of newly merged components.
    pub fn union_batch(&mut self, edges: ArrayView2<'_, i64>) -> Result<usize, CombinError> {
        if edges.ncols() != 2 {
            return Err(CombinError::InvalidArgument("edges must have shape (m, 2)"));
        }
        let mut merged = 0usize;
        for row in edges.rows() {
            let (u, v) = check_edge_row(row)?;
            merged += usize::from(self.union(u, v)?);
        }
        Ok(merged)
    }

    /// Evaluates connectivity across a 2D `(m, 2)` batch of vertex pairs.
    pub fn connected_batch(&self, pairs: ArrayView2<'_, i64>) -> Result<Array1<bool>, CombinError> {
        if pairs.ncols() != 2 {
            return Err(CombinError::InvalidArgument("pairs must have shape (m, 2)"));
        }
        rank_rows(pairs, |row| {
            let (u, v) = check_edge_row(row)?;
            self.connected(u, v)
        })
    }

    /// Returns a snapshot token capturing the current number of recorded union merges.
    #[inline]
    pub fn snapshot(&self) -> usize {
        self.history.len()
    }

    /// Rolls the disjoint-set state back to a previous `snapshot` token in $O(1)$ time per undone merge.
    pub fn rollback(&mut self, snapshot: usize) -> Result<(), CombinError> {
        if snapshot > self.history.len() {
            return Err(CombinError::InvalidArgument(
                "rollback snapshot exceeds current history length",
            ));
        }
        while self.history.len() > snapshot {
            if let Some((small, large, old_large_val)) = self.history.pop() {
                self.parent_or_size[small] = self.parent_or_size[large] - old_large_val;
                self.parent_or_size[large] = old_large_val;
                self.num_components += 1;
            }
        }
        Ok(())
    }

    /// Assigns contiguous 0-based component labels in `{0, ..., num_components - 1}` to all `n` vertices.
    pub fn component_labels(&self) -> Array1<u64> {
        let mut root_to_label = vec![u64::MAX; self.n];
        let mut next_label = 0u64;
        Array1::from_iter((0..self.n).map(|u| {
            let r = self.find(u).unwrap_or(u);
            if root_to_label[r] == u64::MAX {
                root_to_label[r] = next_label;
                next_label += 1;
            }
            root_to_label[r]
        }))
    }
}

// ============================================================================
// 2. RandomizedCutset (KKM13 XOR l_0-Sampler)
// ============================================================================

/// Linear $\mathbb{F}_2$ XOR cutset sketch over a `(num_trials, num_levels)` 2D array of dyadic cells.
///
/// Each cell stores `(xor_edge_id, xor_checksum_tag)`. Adding or removing an edge from a vertex
/// or merging two vertex sketches is bitwise XOR (`^=`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CutsetSketch {
    pub num_levels: usize,
    pub num_trials: usize,
    pub cells: Array2<(u64, u64)>,
}

impl CutsetSketch {
    /// Creates an empty zero-initialized `CutsetSketch`.
    pub fn new(num_levels: usize, num_trials: usize) -> Self {
        Self {
            num_levels,
            num_trials,
            cells: Array2::from_elem((num_trials, num_levels), (0u64, 0u64)),
        }
    }

    /// Resets all cells in the sketch to `(0, 0)`.
    #[inline]
    pub fn clear(&mut self) {
        self.cells.fill((0, 0));
    }

    /// Accumulates another `CutsetSketch` into `self` via componentwise bitwise XOR.
    #[inline]
    pub fn xor_assign(&mut self, other: &Self) {
        Zip::from(&mut self.cells)
            .and(&other.cells)
            .for_each(|dst, &src| {
                dst.0 ^= src.0;
                dst.1 ^= src.1;
            });
    }

    /// Toggles (inserts or deletes) a 1-based edge ID `edge_id` across all `num_trials` using `seed`.
    #[inline]
    pub fn toggle_edge_id(&mut self, edge_id: u64, seed: u64) {
        if self.num_levels == 0 || self.num_trials == 0 {
            return;
        }
        let tag = edge_tag(edge_id);
        for (t, mut row) in self.cells.rows_mut().into_iter().enumerate() {
            let trial_seed = splitmix64_mix(seed.wrapping_add(t as u64));
            let h = splitmix64_mix(edge_id ^ trial_seed);
            let max_lvl = (h.trailing_zeros() as usize).min(self.num_levels - 1);
            for cell in row.iter_mut().take(max_lvl + 1) {
                cell.0 ^= edge_id;
                cell.1 ^= tag;
            }
        }
    }

    /// Extracts all candidate `(u, v)` edges from cells whose XOR checksum matches a single edge.
    pub fn candidate_edges(&self, n: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for &(cand_id, cand_tag) in &self.cells {
            if cand_id != 0 && edge_tag(cand_id) == cand_tag {
                if let Some(edge) = decode_edge_id(cand_id, n) {
                    if !out.contains(&edge) {
                        out.push(edge);
                    }
                }
            }
        }
        out
    }
}

#[inline]
pub fn default_cutset_levels(n: usize) -> usize {
    let max_edges = (n.saturating_mul(n.saturating_sub(1))) / 2;
    let bits = (usize::BITS - max_edges.max(2).leading_zeros()) as usize;
    bits.clamp(2, 24)
}

/// Standalone Kapron-King-Mountjoy (KKM13) XOR-based randomized cutset data structure.
///
/// Maintains a linear $\mathbb{F}_2$ XOR sketch at each vertex $u \in \{0, \dots, n - 1\}$ such that
/// for any vertex subset $S \subset V$, the XOR sum $\bigoplus_{u \in S} \text{sketch}(u)$ cancels
/// every internal edge $(u, v) \in E(S, S)$ ($r_e \oplus r_e = 0$) and isolates a crossing cut edge
/// in $\partial(S) = E(S, V \setminus S)$ with high probability.
#[derive(Debug, Clone)]
pub struct RandomizedCutset {
    n: usize,
    num_levels: usize,
    num_trials: usize,
    seed: u64,
    sketches: Vec<CutsetSketch>,
    active_edges: BTreeSet<(usize, usize)>,
}

impl RandomizedCutset {
    /// Creates a new `RandomizedCutset` on `n` vertices.
    pub fn new(n: usize, num_trials: usize, seed: u64) -> Result<Self, CombinError> {
        if num_trials == 0 {
            return Err(CombinError::InvalidArgument("num_trials must be >= 1"));
        }
        let num_levels = default_cutset_levels(n);
        Ok(Self {
            n,
            num_levels,
            num_trials,
            seed,
            sketches: vec![CutsetSketch::new(num_levels, num_trials); n],
            active_edges: BTreeSet::new(),
        })
    }

    /// Returns the number of vertices `n`.
    #[inline]
    pub const fn num_vertices(&self) -> usize {
        self.n
    }

    /// Returns the number of currently active edges.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.active_edges.len()
    }

    /// Returns the number of dyadic subsampling levels per trial.
    #[inline]
    pub const fn num_levels(&self) -> usize {
        self.num_levels
    }

    /// Returns the number of independent hash trials.
    #[inline]
    pub const fn num_trials(&self) -> usize {
        self.num_trials
    }

    /// Inserts undirected edge `{u, v}` into the cutset sketch if not already present.
    pub fn insert_edge(&mut self, u: usize, v: usize) -> Result<bool, CombinError> {
        let edge_id = encode_edge_id(u, v, self.n)?;
        let key = if u < v { (u, v) } else { (v, u) };
        if !self.active_edges.insert(key) {
            return Ok(false);
        }
        self.sketches[u].toggle_edge_id(edge_id, self.seed);
        self.sketches[v].toggle_edge_id(edge_id, self.seed);
        Ok(true)
    }

    /// Deletes undirected edge `{u, v}` from the cutset sketch if present.
    pub fn delete_edge(&mut self, u: usize, v: usize) -> Result<bool, CombinError> {
        let edge_id = encode_edge_id(u, v, self.n)?;
        let key = if u < v { (u, v) } else { (v, u) };
        if !self.active_edges.remove(&key) {
            return Ok(false);
        }
        self.sketches[u].toggle_edge_id(edge_id, self.seed);
        self.sketches[v].toggle_edge_id(edge_id, self.seed);
        Ok(true)
    }

    /// Toggles undirected edge `{u, v}` in the cutset sketch, returning `true` if inserted or `false` if removed.
    pub fn toggle_edge(&mut self, u: usize, v: usize) -> Result<bool, CombinError> {
        let key = if u < v { (u, v) } else { (v, u) };
        if self.active_edges.contains(&key) {
            self.delete_edge(u, v)?;
            Ok(false)
        } else {
            self.insert_edge(u, v)?;
            Ok(true)
        }
    }

    /// Computes the aggregated XOR sketch across a subset of vertices `subset`.
    pub fn subset_sketch(&self, subset: &[usize]) -> Result<CutsetSketch, CombinError> {
        let mut agg = CutsetSketch::new(self.num_levels, self.num_trials);
        let mut seen = vec![false; self.n];
        for &u in subset {
            if u >= self.n {
                return Err(CombinError::InvalidArgument(
                    "vertex index out of bounds in subset",
                ));
            }
            if !seen[u] {
                seen[u] = true;
                agg.xor_assign(&self.sketches[u]);
            }
        }
        Ok(agg)
    }

    /// Samples an active edge `{u, v}` crossing the cut between `subset` and `V \ subset`.
    pub fn sample_cut_edge(&self, subset: &[usize]) -> Result<Option<(usize, usize)>, CombinError> {
        let mut in_subset = vec![false; self.n];
        for &u in subset {
            if u >= self.n {
                return Err(CombinError::InvalidArgument(
                    "vertex index out of bounds in subset",
                ));
            }
            in_subset[u] = true;
        }
        let agg = self.subset_sketch(subset)?;
        Ok(agg
            .candidate_edges(self.n)
            .into_iter()
            .find(|&(u, v)| in_subset[u] != in_subset[v] && self.active_edges.contains(&(u, v))))
    }
}

// ============================================================================
// 3. EulerTourTree (Flat-Arena Implicit Treap with Subtree XOR Sketch)
// ============================================================================

#[derive(Debug, Clone)]
struct EttNode {
    left: u32,
    right: u32,
    parent: u32,
    prio: u64,
    vertex: u32,
    node_count: u32,
    vert_count: u32,
    self_sketch: CutsetSketch,
    sub_sketch: CutsetSketch,
}

impl EttNode {
    fn new(prio: u64, vertex: u32, sketch: CutsetSketch) -> Self {
        Self {
            left: NONE_IDX,
            right: NONE_IDX,
            parent: NONE_IDX,
            prio,
            vertex,
            node_count: 1,
            vert_count: u32::from(vertex != NONE_IDX),
            self_sketch: sketch.clone(),
            sub_sketch: sketch,
        }
    }
}

/// Dynamic forest data structure backed by a flat-arena implicit Treap over Euler tours.
///
/// Supports $O(\log n)$ `link`, `cut`, `reroot`, `connected`, and `component_size` operations,
/// while maintaining the bottom-up XOR sum of vertex [`CutsetSketch`]es across every tree component.
#[derive(Debug, Clone)]
pub struct EulerTourTree {
    n: usize,
    num_levels: usize,
    num_trials: usize,
    seed: u64,
    num_components: usize,
    nodes: Vec<EttNode>,
    free_darts: Vec<u32>,
    tree_edges: BTreeMap<(usize, usize), (u32, u32)>,
}

impl EulerTourTree {
    /// Creates an `EulerTourTree` of `n` isolated vertices `{0, ..., n - 1}`.
    pub fn new(n: usize, num_trials: usize, seed: u64) -> Self {
        let num_levels = if num_trials > 0 {
            default_cutset_levels(n)
        } else {
            0
        };
        let empty = CutsetSketch::new(num_levels, num_trials);
        let nodes = (0..n)
            .map(|u| {
                let prio = splitmix64_mix(seed.wrapping_add(u as u64).wrapping_add(1));
                EttNode::new(prio, u as u32, empty.clone())
            })
            .collect();
        Self {
            n,
            num_levels,
            num_trials,
            seed,
            num_components: n,
            nodes,
            free_darts: Vec::new(),
            tree_edges: BTreeMap::new(),
        }
    }

    /// Returns the number of vertices `n`.
    #[inline]
    pub const fn num_vertices(&self) -> usize {
        self.n
    }

    /// Returns the current number of connected tree components in the forest.
    #[inline]
    pub const fn num_components(&self) -> usize {
        self.num_components
    }

    /// Returns the current number of undirected edges in the forest.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.tree_edges.len()
    }

    /// Returns `true` if undirected edge `{u, v}` is currently in the forest.
    #[inline]
    pub fn has_edge(&self, u: usize, v: usize) -> bool {
        let key = if u < v { (u, v) } else { (v, u) };
        self.tree_edges.contains_key(&key)
    }

    #[inline]
    fn alloc_dart(&mut self, salt: u64) -> u32 {
        let prio = splitmix64_mix(
            self.seed
                .wrapping_add(self.nodes.len() as u64)
                .wrapping_add(salt),
        );
        let node = EttNode::new(
            prio,
            NONE_IDX,
            CutsetSketch::new(self.num_levels, self.num_trials),
        );
        if let Some(idx) = self.free_darts.pop() {
            self.nodes[idx as usize] = node;
            idx
        } else {
            let idx = self.nodes.len() as u32;
            self.nodes.push(node);
            idx
        }
    }

    #[inline]
    fn pull(&mut self, x: u32) {
        if x == NONE_IDX {
            return;
        }
        let xi = x as usize;
        let (l, r) = (self.nodes[xi].left, self.nodes[xi].right);
        let mut n_cnt = 1u32;
        let mut v_cnt = u32::from(self.nodes[xi].vertex != NONE_IDX);
        let mut agg = self.nodes[xi].self_sketch.clone();

        for child in [l, r] {
            if child != NONE_IDX {
                let ci = child as usize;
                self.nodes[ci].parent = x;
                n_cnt += self.nodes[ci].node_count;
                v_cnt += self.nodes[ci].vert_count;
                if self.num_trials > 0 {
                    agg.xor_assign(&self.nodes[ci].sub_sketch);
                }
            }
        }
        self.nodes[xi].node_count = n_cnt;
        self.nodes[xi].vert_count = v_cnt;
        self.nodes[xi].sub_sketch = agg;
    }

    #[inline]
    fn bst_root(&self, mut x: u32) -> u32 {
        while x != NONE_IDX && self.nodes[x as usize].parent != NONE_IDX {
            x = self.nodes[x as usize].parent;
        }
        x
    }

    #[inline]
    fn subtree_nodes(&self, x: u32) -> u32 {
        if x != NONE_IDX {
            self.nodes[x as usize].node_count
        } else {
            0
        }
    }

    /// Computes the 0-based in-order index of treap node `x` within its BST.
    #[inline]
    fn order_index(&self, mut x: u32) -> u32 {
        let mut idx = self.subtree_nodes(self.nodes[x as usize].left);
        while self.nodes[x as usize].parent != NONE_IDX {
            let p = self.nodes[x as usize].parent;
            if self.nodes[p as usize].right == x {
                idx += 1 + self.subtree_nodes(self.nodes[p as usize].left);
            }
            x = p;
        }
        idx
    }

    fn split_at(&mut self, root: u32, k: u32) -> (u32, u32) {
        if root == NONE_IDX {
            return (NONE_IDX, NONE_IDX);
        }
        let ri = root as usize;
        let l = self.nodes[ri].left;
        let left_sz = self.subtree_nodes(l);
        if k <= left_sz {
            let (ll, lr) = self.split_at(l, k);
            self.nodes[ri].left = lr;
            self.nodes[ri].parent = NONE_IDX;
            self.pull(root);
            if ll != NONE_IDX {
                self.nodes[ll as usize].parent = NONE_IDX;
            }
            (ll, root)
        } else {
            let r = self.nodes[ri].right;
            let (rl, rr) = self.split_at(r, k - left_sz - 1);
            self.nodes[ri].right = rl;
            self.nodes[ri].parent = NONE_IDX;
            self.pull(root);
            if rr != NONE_IDX {
                self.nodes[rr as usize].parent = NONE_IDX;
            }
            (root, rr)
        }
    }

    fn join(&mut self, left_root: u32, right_root: u32) -> u32 {
        if left_root == NONE_IDX {
            if right_root != NONE_IDX {
                self.nodes[right_root as usize].parent = NONE_IDX;
            }
            return right_root;
        }
        if right_root == NONE_IDX {
            self.nodes[left_root as usize].parent = NONE_IDX;
            return left_root;
        }
        let (li, ri) = (left_root as usize, right_root as usize);
        if self.nodes[li].prio >= self.nodes[ri].prio {
            let merged = self.join(self.nodes[li].right, right_root);
            self.nodes[li].right = merged;
            self.nodes[li].parent = NONE_IDX;
            self.pull(left_root);
            left_root
        } else {
            let merged = self.join(left_root, self.nodes[ri].left);
            self.nodes[ri].left = merged;
            self.nodes[ri].parent = NONE_IDX;
            self.pull(right_root);
            right_root
        }
    }

    /// Cyclically rotates the Euler tour of `u`'s tree component so that vertex node `u` is first.
    pub fn reroot(&mut self, u: usize) -> Result<u32, CombinError> {
        if u >= self.n {
            return Err(CombinError::InvalidArgument(
                "vertex index out of bounds in EulerTourTree",
            ));
        }
        let u_node = u as u32;
        let root = self.bst_root(u_node);
        let pos = self.order_index(u_node);
        if pos == 0 {
            return Ok(root);
        }
        let (prefix, suffix) = self.split_at(root, pos);
        Ok(self.join(suffix, prefix))
    }

    /// Returns `true` if vertices `u` and `v` belong to the same tree in the forest.
    #[inline]
    pub fn connected(&self, u: usize, v: usize) -> Result<bool, CombinError> {
        if u >= self.n || v >= self.n {
            return Err(CombinError::InvalidArgument(
                "vertex index out of bounds in EulerTourTree",
            ));
        }
        Ok(self.bst_root(u as u32) == self.bst_root(v as u32))
    }

    /// Returns the number of vertices in the tree component containing `u` in $O(\log n)$ time.
    #[inline]
    pub fn component_size(&self, u: usize) -> Result<usize, CombinError> {
        if u >= self.n {
            return Err(CombinError::InvalidArgument(
                "vertex index out of bounds in EulerTourTree",
            ));
        }
        let root = self.bst_root(u as u32);
        Ok(self.nodes[root as usize].vert_count as usize)
    }

    /// Links two vertices `u` and `v` belonging to distinct trees by inserting edge `{u, v}`.
    /// Returns `false` if `u` and `v` are already connected.
    pub fn link(&mut self, u: usize, v: usize) -> Result<bool, CombinError> {
        if u >= self.n || v >= self.n || u == v {
            return Err(CombinError::InvalidArgument(
                "link endpoints must be distinct indices in 0..n",
            ));
        }
        if self.connected(u, v)? {
            return Ok(false);
        }
        let (root_u, root_v) = (self.reroot(u)?, self.reroot(v)?);
        let d_uv = self.alloc_dart((u * self.n + v) as u64);
        let d_vu = self.alloc_dart((v * self.n + u) as u64);
        let key = if u < v { (u, v) } else { (v, u) };
        self.tree_edges.insert(key, (d_uv, d_vu));

        let left_half = self.join(root_u, d_uv);
        let right_half = self.join(root_v, d_vu);
        self.join(left_half, right_half);
        self.num_components -= 1;
        Ok(true)
    }

    /// Cuts tree edge `{u, v}` from the forest, splitting its tree into two components.
    /// Returns `false` if `{u, v}` is not a present tree edge.
    pub fn cut(&mut self, u: usize, v: usize) -> Result<bool, CombinError> {
        if u >= self.n || v >= self.n || u == v {
            return Err(CombinError::InvalidArgument(
                "cut endpoints must be distinct indices in 0..n",
            ));
        }
        let key = if u < v { (u, v) } else { (v, u) };
        let Some((d1, d2)) = self.tree_edges.remove(&key) else {
            return Ok(false);
        };
        let root = self.bst_root(d1);
        let (first, second) = if self.order_index(d1) < self.order_index(d2) {
            (d1, d2)
        } else {
            (d2, d1)
        };

        let (left_part, rest1) = self.split_at(root, self.order_index(first));
        let (_first_node, after_first) = self.split_at(rest1, 1);
        let (_middle_tree, rest2) = self.split_at(after_first, self.order_index(second));
        let (_second_node, right_part) = self.split_at(rest2, 1);

        self.join(right_part, left_part);
        self.free_darts.extend([first, second]);
        self.num_components += 1;
        Ok(true)
    }

    /// Toggles non-tree edge `edge_id` in vertex `u`'s sketch and propagates the XOR update to
    /// the root of `u`'s Euler Tour Tree in $O(\log n)$ time.
    pub fn toggle_vertex_edge(&mut self, u: usize, edge_id: u64) -> Result<(), CombinError> {
        if u >= self.n {
            return Err(CombinError::InvalidArgument(
                "vertex index out of bounds in EulerTourTree",
            ));
        }
        if self.num_trials == 0 {
            return Ok(());
        }
        self.nodes[u].self_sketch.toggle_edge_id(edge_id, self.seed);
        let mut cur = u as u32;
        while cur != NONE_IDX {
            let p = self.nodes[cur as usize].parent;
            self.pull(cur);
            cur = p;
        }
        Ok(())
    }

    /// Returns a reference to the aggregated [`CutsetSketch`] for the entire tree component containing `u` in $O(\log n)$ time.
    pub fn component_sketch(&self, u: usize) -> Result<&CutsetSketch, CombinError> {
        if u >= self.n {
            return Err(CombinError::InvalidArgument(
                "vertex index out of bounds in EulerTourTree",
            ));
        }
        let root = self.bst_root(u as u32);
        Ok(&self.nodes[root as usize].sub_sketch)
    }

    /// Collects all vertex indices belonging to the tree component containing `u`.
    pub fn component_vertices(&self, u: usize) -> Result<Array1<u64>, CombinError> {
        if u >= self.n {
            return Err(CombinError::InvalidArgument(
                "vertex index out of bounds in EulerTourTree",
            ));
        }
        let root = self.bst_root(u as u32);
        let mut out = Vec::with_capacity(self.nodes[root as usize].vert_count as usize);
        let mut stack = vec![root];
        while let Some(curr) = stack.pop() {
            if curr == NONE_IDX {
                continue;
            }
            let node = &self.nodes[curr as usize];
            if node.right != NONE_IDX {
                stack.push(node.right);
            }
            if node.vertex != NONE_IDX {
                out.push(node.vertex as u64);
            }
            if node.left != NONE_IDX {
                stack.push(node.left);
            }
        }
        Ok(Array1::from_vec(out))
    }
}

// ============================================================================
// 4. DynamicGraph (Unified Fully Dynamic Connectivity via ET-Tree + Cutset)
// ============================================================================

/// Replacement-edge search strategy when a spanning-tree edge is deleted in [`DynamicGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynamicMode {
    /// Queries the $O(\log n)$ `RandomizedCutset` XOR-sketch first and falls back to an exact
    /// smaller-component non-tree adjacency check only if all hash trials collide (100% exact).
    LasVegas,
    /// Pure Kapron-King-Mountjoy (KKM13) randomized cutset query from the Euler Tour Tree's
    /// aggregated XOR sketch without fallback scanning.
    MonteCarlo,
    /// Deterministic smaller-component cut scan without maintaining randomized XOR sketches.
    Exact,
}

impl DynamicMode {
    /// Parses a `DynamicMode` from a string identifier.
    pub fn parse(name: &str) -> Result<Self, CombinError> {
        match name {
            "las_vegas" | "lasvegas" => Ok(Self::LasVegas),
            "monte_carlo" | "montecarlo" | "kkm" => Ok(Self::MonteCarlo),
            "exact" | "deterministic" => Ok(Self::Exact),
            _ => Err(CombinError::InvalidArgument(
                "unknown DynamicGraph mode (expected 'las_vegas', 'monte_carlo', or 'exact')",
            )),
        }
    }
}

/// Unified fully dynamic undirected graph connectivity structure on `n` vertices.
///
/// Composes an [`EulerTourTree`] (maintaining a spanning forest $F \subseteq G$) with an internal
/// [`CutsetSketch`] aggregated bottom-up over non-tree edges.
#[derive(Debug, Clone)]
pub struct DynamicGraph {
    n: usize,
    mode: DynamicMode,
    ett: EulerTourTree,
    non_tree_edges: BTreeSet<(usize, usize)>,
    non_tree_adj: Vec<BTreeSet<usize>>,
}

impl DynamicGraph {
    /// Creates a new `DynamicGraph` on `n` vertices with the specified replacement-edge `mode`.
    pub fn new(
        n: usize,
        mode: DynamicMode,
        num_trials: usize,
        seed: u64,
    ) -> Result<Self, CombinError> {
        if mode != DynamicMode::Exact && num_trials == 0 {
            return Err(CombinError::InvalidArgument(
                "num_trials must be >= 1 for 'las_vegas' and 'monte_carlo' modes",
            ));
        }
        let eff_trials = if mode == DynamicMode::Exact {
            0
        } else {
            num_trials
        };
        Ok(Self {
            n,
            mode,
            ett: EulerTourTree::new(n, eff_trials, seed),
            non_tree_edges: BTreeSet::new(),
            non_tree_adj: vec![BTreeSet::new(); n],
        })
    }

    /// Returns the number of vertices `n`.
    #[inline]
    pub const fn num_vertices(&self) -> usize {
        self.n
    }

    /// Returns the current number of connected components.
    #[inline]
    pub const fn num_components(&self) -> usize {
        self.ett.num_components()
    }

    /// Returns the total number of active edges (tree edges + non-tree edges).
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.ett.num_edges() + self.non_tree_edges.len()
    }

    /// Returns `true` if `{u, v}` is currently an active edge in the graph.
    #[inline]
    pub fn has_edge(&self, u: usize, v: usize) -> bool {
        let key = if u < v { (u, v) } else { (v, u) };
        self.ett.has_edge(u, v) || self.non_tree_edges.contains(&key)
    }

    /// Returns `true` if `{u, v}` is currently a spanning-forest tree edge.
    #[inline]
    pub fn is_tree_edge(&self, u: usize, v: usize) -> bool {
        self.ett.has_edge(u, v)
    }

    /// Returns `true` if vertices `u` and `v` lie in the same connected component.
    #[inline]
    pub fn connected(&self, u: usize, v: usize) -> Result<bool, CombinError> {
        self.ett.connected(u, v)
    }

    /// Returns the size of the connected component containing `u`.
    #[inline]
    pub fn component_size(&self, u: usize) -> Result<usize, CombinError> {
        self.ett.component_size(u)
    }

    fn toggle_non_tree(&mut self, u: usize, v: usize, insert: bool) -> Result<bool, CombinError> {
        let key = if u < v { (u, v) } else { (v, u) };
        let changed = if insert {
            self.non_tree_edges.insert(key)
        } else {
            self.non_tree_edges.remove(&key)
        };
        if changed {
            if insert {
                self.non_tree_adj[u].insert(v);
                self.non_tree_adj[v].insert(u);
            } else {
                self.non_tree_adj[u].remove(&v);
                self.non_tree_adj[v].remove(&u);
            }
            if self.mode != DynamicMode::Exact {
                let edge_id = encode_edge_id(u, v, self.n)?;
                self.ett.toggle_vertex_edge(u, edge_id)?;
                self.ett.toggle_vertex_edge(v, edge_id)?;
            }
        }
        Ok(changed)
    }

    /// Inserts undirected edge `{u, v}` into the dynamic graph.
    /// Returns `true` if the edge was newly added, or `false` if it was already present.
    pub fn insert_edge(&mut self, u: usize, v: usize) -> Result<bool, CombinError> {
        let _ = encode_edge_id(u, v, self.n)?;
        if self.has_edge(u, v) {
            return Ok(false);
        }
        if !self.ett.connected(u, v)? {
            self.ett.link(u, v)?;
        } else {
            self.toggle_non_tree(u, v, true)?;
        }
        Ok(true)
    }

    /// Deletes undirected edge `{u, v}` from the dynamic graph, automatically searching for a
    /// replacement spanning-tree edge via the `EulerTourTree` cutset sketch when `{u, v}` is a tree edge.
    pub fn delete_edge(&mut self, u: usize, v: usize) -> Result<bool, CombinError> {
        let _ = encode_edge_id(u, v, self.n)?;
        if self.toggle_non_tree(u, v, false)? {
            return Ok(true);
        }
        if !self.ett.cut(u, v)? {
            return Ok(false);
        }

        // {u, v} was a spanning-tree edge; pick the smaller of the two resulting subtrees T_1
        let small_rep = if self.ett.component_size(u)? <= self.ett.component_size(v)? {
            u
        } else {
            v
        };
        let root_small = self.ett.bst_root(small_rep as u32);
        let mut replacement: Option<(usize, usize)> = None;

        // Phase 1: Query O(1) aggregated RandomizedCutset XOR sketch at the root of T_1 in the ET-Tree
        if self.mode != DynamicMode::Exact {
            replacement = self
                .ett
                .component_sketch(small_rep)?
                .candidate_edges(self.n)
                .into_iter()
                .find(|&(x, y)| {
                    self.non_tree_edges.contains(&(x, y))
                        && (self.ett.bst_root(x as u32) == root_small)
                            != (self.ett.bst_root(y as u32) == root_small)
                });
        }

        // Phase 2: Exact fallback scan over the smaller subtree T_1 when in LasVegas or Exact mode
        if replacement.is_none() && self.mode != DynamicMode::MonteCarlo {
            let small_verts = self.ett.component_vertices(small_rep)?;
            'outer: for &w64 in &small_verts {
                let w = w64 as usize;
                for &nbr in &self.non_tree_adj[w] {
                    if self.ett.bst_root(nbr as u32) != root_small {
                        replacement = Some(if w < nbr { (w, nbr) } else { (nbr, w) });
                        break 'outer;
                    }
                }
            }
        }

        // Promote replacement non-tree edge into the spanning forest F
        if let Some((rx, ry)) = replacement {
            self.toggle_non_tree(rx, ry, false)?;
            self.ett.link(rx, ry)?;
        }
        Ok(true)
    }

    /// Inserts a 2D `(m, 2)` batch of undirected edges, returning the number of newly added edges.
    pub fn insert_batch(&mut self, edges: ArrayView2<'_, i64>) -> Result<usize, CombinError> {
        if edges.ncols() != 2 {
            return Err(CombinError::InvalidArgument("edges must have shape (m, 2)"));
        }
        let mut added = 0usize;
        for row in edges.rows() {
            let (u, v) = check_edge_row(row)?;
            added += usize::from(self.insert_edge(u, v)?);
        }
        Ok(added)
    }

    /// Deletes a 2D `(m, 2)` batch of undirected edges, returning the number of deleted edges.
    pub fn delete_batch(&mut self, edges: ArrayView2<'_, i64>) -> Result<usize, CombinError> {
        if edges.ncols() != 2 {
            return Err(CombinError::InvalidArgument("edges must have shape (m, 2)"));
        }
        let mut removed = 0usize;
        for row in edges.rows() {
            let (u, v) = check_edge_row(row)?;
            removed += usize::from(self.delete_edge(u, v)?);
        }
        Ok(removed)
    }

    /// Evaluates connectivity across a 2D `(m, 2)` batch of vertex pairs.
    pub fn connected_batch(&self, pairs: ArrayView2<'_, i64>) -> Result<Array1<bool>, CombinError> {
        if pairs.ncols() != 2 {
            return Err(CombinError::InvalidArgument("pairs must have shape (m, 2)"));
        }
        rank_rows(pairs, |row| {
            let (u, v) = check_edge_row(row)?;
            self.connected(u, v)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_disjoint_set_and_rollback() {
        let mut dsu = DisjointSet::new(6);
        assert_eq!(dsu.num_components(), 6);
        assert!(dsu.union(0, 1).unwrap());
        assert!(dsu.union(2, 3).unwrap());
        let snap = dsu.snapshot();
        assert_eq!(dsu.num_components(), 4);

        assert!(dsu.union(1, 2).unwrap());
        assert!(dsu.connected(0, 3).unwrap());
        assert_eq!(dsu.component_size(0).unwrap(), 4);
        assert_eq!(dsu.num_components(), 3);

        dsu.rollback(snap).unwrap();
        assert!(!dsu.connected(0, 3).unwrap());
        assert!(dsu.connected(0, 1).unwrap());
        assert!(dsu.connected(2, 3).unwrap());
        assert_eq!(dsu.num_components(), 4);
    }

    #[test]
    fn test_randomized_cutset_xor_cancellation() {
        // Build a graph with two triangles {0,1,2} and {3,4,5} joined by two cut edges (2,3) and (1,4)
        let mut cutset = RandomizedCutset::new(6, 12, 42).unwrap();
        for &(u, v) in &[
            (0, 1),
            (1, 2),
            (0, 2),
            (3, 4),
            (4, 5),
            (3, 5),
            (2, 3),
            (1, 4),
        ] {
            cutset.insert_edge(u, v).unwrap();
        }
        // Internal triangle edges (0,1), (1,2), (0,2) cancel in subset {0, 1, 2}
        let sampled = cutset.sample_cut_edge(&[0, 1, 2]).unwrap();
        assert!(sampled == Some((2, 3)) || sampled == Some((1, 4)));

        // Delete one cut edge (1, 4); now (2, 3) is the unique bridge
        cutset.delete_edge(1, 4).unwrap();
        assert_eq!(cutset.sample_cut_edge(&[0, 1, 2]).unwrap(), Some((2, 3)));

        // Delete the remaining cut edge (2, 3); now the cutset is empty
        cutset.delete_edge(2, 3).unwrap();
        assert_eq!(cutset.sample_cut_edge(&[0, 1, 2]).unwrap(), None);
    }

    #[test]
    fn test_euler_tour_tree_link_cut_reroot() {
        let mut ett = EulerTourTree::new(5, 4, 99);
        assert_eq!(ett.num_components(), 5);
        ett.link(0, 1).unwrap();
        ett.link(1, 2).unwrap();
        ett.link(2, 3).unwrap();
        ett.link(1, 4).unwrap();
        assert_eq!(ett.num_components(), 1);
        assert_eq!(ett.component_size(0).unwrap(), 5);

        // Cut (1, 2) -> splits {0, 1, 4} (size 3) from {2, 3} (size 2)
        assert!(ett.cut(1, 2).unwrap());
        assert_eq!(ett.num_components(), 2);
        assert!(!ett.connected(0, 2).unwrap());
        assert!(ett.connected(0, 4).unwrap());
        assert_eq!(ett.component_size(4).unwrap(), 3);
        assert_eq!(ett.component_size(3).unwrap(), 2);
    }

    #[test]
    fn test_dynamic_graph_cycle_replacement() {
        for mode in [
            DynamicMode::LasVegas,
            DynamicMode::MonteCarlo,
            DynamicMode::Exact,
        ] {
            let mut g = DynamicGraph::new(6, mode, 12, 12345).unwrap();
            // Form a 6-cycle 0-1-2-3-4-5-0 plus chord 1-4
            for &(u, v) in &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5), (1, 4)] {
                g.insert_edge(u, v).unwrap();
            }
            assert_eq!(g.num_components(), 1);
            assert_eq!(g.num_edges(), 7);

            // Delete tree edge (0, 1); replacement edge keeps graph connected!
            g.delete_edge(0, 1).unwrap();
            assert_eq!(g.num_components(), 1);
            assert!(g.connected(0, 1).unwrap());

            // Delete (0, 5); now vertex 0 is isolated!
            g.delete_edge(0, 5).unwrap();
            assert_eq!(g.num_components(), 2);
            assert!(!g.connected(0, 1).unwrap());
            assert_eq!(g.component_size(0).unwrap(), 1);
            assert_eq!(g.component_size(1).unwrap(), 5);
        }
    }
}
