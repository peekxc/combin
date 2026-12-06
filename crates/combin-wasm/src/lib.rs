//! WebAssembly (`wasm-bindgen`) bindings for `combin-core`.
//!
//! Exposes exact 64-bit (`u64` / `i64` <-> JS `bigint` / `BigUint64Array` / `BigInt64Array`)
//! combinatorial kernels over flat row-major TypedArrays for both Node.js and browser runtimes.

use combin_core::{
    balseq, combinations, composition, pairing, partition, permutations, product, special,
    subsets as subset_mod, tree, CombinError,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use wasm_bindgen::prelude::*;

fn to_js_err(err: CombinError) -> JsError {
    JsError::new(&err.to_string())
}

fn flat_view2(data: &[i64], cols: usize) -> Result<ArrayView2<'_, i64>, JsError> {
    if cols == 0 {
        return if data.is_empty() {
            ArrayView2::from_shape((0, 0), data).map_err(|_| JsError::new("invalid 2D shape"))
        } else {
            Err(JsError::new("cols must be > 0 for non-empty flat array"))
        };
    }
    if !data.len().is_multiple_of(cols) {
        return Err(JsError::new("flat array length must be a multiple of cols"));
    }
    ArrayView2::from_shape((data.len() / cols, cols), data)
        .map_err(|_| JsError::new("invalid 2D shape"))
}

fn into_flat1<T>(arr: Array1<T>) -> Vec<T> {
    let (vec, offset) = arr.into_raw_vec_and_offset();
    debug_assert_eq!(offset, Some(0));
    vec
}

fn into_flat2<T: Clone>(arr: Array2<T>) -> Vec<T> {
    if arr.is_standard_layout() {
        let len = arr.len();
        let (mut vec, offset) = arr.into_raw_vec_and_offset();
        let off = offset.unwrap_or(0);
        if off > 0 {
            vec.drain(..off);
        }
        vec.truncate(len);
        vec
    } else {
        arr.iter().cloned().collect()
    }
}

/// Owned successor step output returned across the WASM boundary.
///
/// The TypeScript wrapper extracts `rank` and `take_state()` and frees this handle immediately.
#[wasm_bindgen]
pub struct SuccessorResult {
    state: Vec<i64>,
    rank: u64,
}

#[wasm_bindgen]
impl SuccessorResult {
    /// Returns the 0-based rank of the successor state.
    #[wasm_bindgen(getter)]
    pub fn rank(&self) -> u64 {
        self.rank
    }

    /// Moves the successor state buffer out as a `BigInt64Array` without cloning.
    pub fn take_state(&mut self) -> Vec<i64> {
        std::mem::take(&mut self.state)
    }
}

fn into_succ(res: Result<(Array1<i64>, u64), CombinError>) -> Result<SuccessorResult, JsError> {
    let (arr, rank) = res.map_err(to_js_err)?;
    Ok(SuccessorResult {
        state: into_flat1(arr),
        rank,
    })
}

// ============================================================================
// Special functions (binom, find_n, get_max_vertex, inverse_choose)
// ============================================================================

#[wasm_bindgen]
pub fn binom_scalar(n: i64, k: i64) -> u64 {
    special::binom_u64(n, k)
}

#[wasm_bindgen]
pub fn binom_exact_scalar(n: i64, k: i64) -> Result<u64, JsError> {
    special::binom_checked(n, k).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn binom_1d(ns: &[i64], ks: &[i64]) -> Result<Vec<u64>, JsError> {
    special::binom_1d(ArrayView1::from(ns), ArrayView1::from(ks))
        .map(into_flat1)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn binom_exact_1d(ns: &[i64], ks: &[i64]) -> Result<Vec<u64>, JsError> {
    special::binom_exact_1d(ArrayView1::from(ns), ArrayView1::from(ks))
        .map(into_flat1)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn find_n(r: u64, k: usize) -> u64 {
    special::find_n(r, k)
}

#[wasm_bindgen]
pub fn get_max_vertex(r: u64, m: usize, n: u64, use_lb: bool, c_val: u64) -> u64 {
    special::get_max_vertex(r, m, n, use_lb, c_val)
}

#[wasm_bindgen]
pub fn inverse_choose(x: u64, k: usize, exact: bool) -> Result<u64, JsError> {
    special::inverse_choose(x, k, exact).map_err(to_js_err)
}

// ============================================================================
// Combinations, Simplicial Boundary, & Multisets
// ============================================================================

#[wasm_bindgen]
pub fn comb_count(n: i64, k: i64) -> Result<u64, JsError> {
    special::binom_checked(n, k).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn comb_check(c: &[i64], n: usize) -> bool {
    combinations::comb_check(c, n)
}

#[wasm_bindgen]
pub fn combs(n: usize, k: usize, order: &str) -> Result<Vec<i64>, JsError> {
    combinations::combs_ordered(n, k, order, false)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn comb_rank_colex(combs_flat: &[i64], k: usize, is_sorted: bool) -> Result<Vec<u64>, JsError> {
    let view = flat_view2(combs_flat, k)?;
    Ok(into_flat1(combinations::comb_rank_colex(view, is_sorted)))
}

#[wasm_bindgen]
pub fn comb_rank_gray(combs_flat: &[i64], k: usize, is_sorted: bool) -> Result<Vec<u64>, JsError> {
    let view = flat_view2(combs_flat, k)?;
    Ok(into_flat1(combinations::comb_rank_gray(view, is_sorted)))
}

#[wasm_bindgen]
pub fn comb_rank_lex(
    combs_flat: &[i64],
    k: usize,
    n: usize,
    total: Option<u64>,
    is_sorted: bool,
) -> Result<Vec<u64>, JsError> {
    let view = flat_view2(combs_flat, k)?;
    combinations::comb_rank_lex(view, n, total, is_sorted)
        .map(into_flat1)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn comb_unrank_colex(ranks: &[u64], k: usize) -> Vec<i64> {
    into_flat2(combinations::comb_unrank_colex(ArrayView1::from(ranks), k))
}

#[wasm_bindgen]
pub fn comb_unrank_gray(ranks: &[u64], k: usize) -> Vec<i64> {
    into_flat2(combinations::comb_unrank_gray(ArrayView1::from(ranks), k))
}

#[wasm_bindgen]
pub fn comb_unrank_lex(ranks: &[u64], n: usize, k: usize) -> Result<Vec<i64>, JsError> {
    combinations::comb_unrank_lex(ArrayView1::from(ranks), n, k)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn comb_successor(
    c: &[i64],
    n: usize,
    k: usize,
    rank: i64,
    is_gray: bool,
) -> Result<SuccessorResult, JsError> {
    let res = if is_gray {
        combinations::comb_gray_successor(c, n, k, rank)
    } else {
        combinations::comb_lex_successor(c, n, k, rank)
    };
    into_succ(res)
}

#[wasm_bindgen]
pub fn comb_boundary_ranks(
    ranks: &[u64],
    n: usize,
    k: usize,
    is_lex: bool,
) -> Result<Vec<u64>, JsError> {
    combinations::comb_boundary_ranks(ArrayView1::from(ranks), n, k, is_lex)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn multiset_count(n: usize, k: usize) -> Result<u64, JsError> {
    combinations::multiset_count(n, k).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn multiset_check(m: &[i64], n: usize) -> bool {
    combinations::multiset_check(m, n)
}

#[wasm_bindgen]
pub fn multiset_rank(
    multisets_flat: &[i64],
    k: usize,
    n: usize,
    is_lex: bool,
    is_sorted: bool,
) -> Result<Vec<u64>, JsError> {
    let view = flat_view2(multisets_flat, k)?;
    combinations::multiset_rank(view, n, is_lex, is_sorted)
        .map(into_flat1)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn multiset_unrank(
    ranks: &[u64],
    n: usize,
    k: usize,
    is_lex: bool,
) -> Result<Vec<i64>, JsError> {
    combinations::multiset_unrank(ArrayView1::from(ranks), n, k, is_lex)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn multiset_lex_successor(
    m: &[i64],
    n: usize,
    k: usize,
    rank: i64,
) -> Result<SuccessorResult, JsError> {
    into_succ(combinations::multiset_lex_successor(m, n, k, rank))
}

#[wasm_bindgen]
pub fn multisets(n: usize, k: usize, is_lex: bool) -> Result<Vec<i64>, JsError> {
    combinations::multisets(n, k, is_lex)
        .map(into_flat2)
        .map_err(to_js_err)
}

// ============================================================================
// Cartesian Products (mixed-radix)
// ============================================================================

#[wasm_bindgen]
pub fn product_count(dims: &[i64]) -> Result<u64, JsError> {
    product::product_count(dims).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn product_check(tuples_flat: &[i64], m: usize, dims: &[i64]) -> bool {
    ArrayView2::from_shape((m, dims.len()), tuples_flat)
        .is_ok_and(|v| product::product_check(v, dims))
}

#[wasm_bindgen]
pub fn products(dims: &[i64], order: &str) -> Result<Vec<i64>, JsError> {
    let parsed = product::ProductOrder::parse(order).map_err(to_js_err)?;
    product::products(dims, parsed)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn product_rank(tuples_flat: &[i64], dims: &[i64], order: &str) -> Result<Vec<u64>, JsError> {
    let parsed = product::ProductOrder::parse(order).map_err(to_js_err)?;
    let view = flat_view2(tuples_flat, dims.len())?;
    product::product_rank(view, dims, parsed)
        .map(into_flat1)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn product_unrank(ranks: &[u64], dims: &[i64], order: &str) -> Result<Vec<i64>, JsError> {
    let parsed = product::ProductOrder::parse(order).map_err(to_js_err)?;
    product::product_unrank(ArrayView1::from(ranks), dims, parsed)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn product_successor(
    t: &[i64],
    dims: &[i64],
    rank: i64,
    order: &str,
) -> Result<SuccessorResult, JsError> {
    let parsed = product::ProductOrder::parse(order).map_err(to_js_err)?;
    into_succ(product::product_successor(t, dims, rank, parsed))
}

// ============================================================================
// Subsets (binary indicator matrices)
// ============================================================================

#[wasm_bindgen]
pub fn subset_count(n: usize) -> Result<u64, JsError> {
    subset_mod::subset_count(n).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn subset_check(indicators_flat: &[i64], m: usize, n: usize) -> bool {
    ArrayView2::from_shape((m, n), indicators_flat).is_ok_and(subset_mod::subset_check)
}

#[wasm_bindgen]
pub fn subset_rank(indicators_flat: &[i64], n: usize, order: &str) -> Result<Vec<u64>, JsError> {
    let parsed = subset_mod::SubsetOrder::parse(order).map_err(to_js_err)?;
    let view = flat_view2(indicators_flat, n)?;
    subset_mod::subset_rank(view, parsed)
        .map(into_flat1)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn subset_unrank(ranks: &[u64], n: usize, order: &str) -> Result<Vec<i64>, JsError> {
    let parsed = subset_mod::SubsetOrder::parse(order).map_err(to_js_err)?;
    subset_mod::subset_unrank(ArrayView1::from(ranks), n, parsed)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn subsets(n: usize, order: &str) -> Result<Vec<i64>, JsError> {
    let parsed = subset_mod::SubsetOrder::parse(order).map_err(to_js_err)?;
    subset_mod::subsets(n, parsed)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn subset_successor(
    indicator: &[i64],
    rank: i64,
    order: &str,
) -> Result<SuccessorResult, JsError> {
    let parsed = subset_mod::SubsetOrder::parse(order).map_err(to_js_err)?;
    into_succ(subset_mod::subset_successor(indicator, rank, parsed))
}

// ============================================================================
// Permutations & Arrangements (0-based)
// ============================================================================

#[wasm_bindgen]
pub fn perm_check(p: &[i64]) -> bool {
    permutations::perm_check(p)
}

#[wasm_bindgen]
pub fn perm_count(n: usize) -> Result<u64, JsError> {
    permutations::perm_count(n).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn perm_inv(p: &[i64]) -> Result<Vec<i64>, JsError> {
    permutations::perm_inv(p).map(into_flat1).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn perm_inv_batch(perms_flat: &[i64], n: usize) -> Result<Vec<i64>, JsError> {
    let view = flat_view2(perms_flat, n)?;
    permutations::perm_inv_batch(view)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn perms(n: usize, is_gray: bool) -> Result<Vec<i64>, JsError> {
    permutations::perms(n, is_gray)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn perm_rank(perms_flat: &[i64], n: usize, is_gray: bool) -> Result<Vec<u64>, JsError> {
    let view = flat_view2(perms_flat, n)?;
    permutations::perm_rank_batch(view, is_gray)
        .map(into_flat1)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn perm_unrank(ranks: &[u64], n: usize, is_gray: bool) -> Result<Vec<i64>, JsError> {
    permutations::perm_unrank_batch(ArrayView1::from(ranks), n, is_gray)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn perm_successor(p: &[i64], rank: i64, is_gray: bool) -> Result<SuccessorResult, JsError> {
    let res = if is_gray {
        permutations::perm_gray_successor(p, rank)
    } else {
        permutations::perm_lex_successor(p, rank)
    };
    into_succ(res)
}

#[wasm_bindgen]
pub fn arrangement_count(n: usize, k: usize) -> Result<u64, JsError> {
    permutations::arrangement_count(n, k).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn arrangement_check(a: &[i64], n: usize, k: usize) -> bool {
    permutations::arrangement_check(a, n, k)
}

#[wasm_bindgen]
pub fn arrangement_rank_lex(arrs_flat: &[i64], n: usize, k: usize) -> Result<Vec<u64>, JsError> {
    let view = flat_view2(arrs_flat, k)?;
    permutations::arrangement_rank_lex(view, n)
        .map(into_flat1)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn arrangement_unrank_lex(ranks: &[u64], n: usize, k: usize) -> Result<Vec<i64>, JsError> {
    permutations::arrangement_unrank_lex(ArrayView1::from(ranks), n, k)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn arrangement_lex_successor(
    a: &[i64],
    n: usize,
    k: usize,
    rank: i64,
) -> Result<SuccessorResult, JsError> {
    into_succ(permutations::arrangement_lex_successor(a, n, k, rank))
}

#[wasm_bindgen]
pub fn arrangements(n: usize, k: usize) -> Result<Vec<i64>, JsError> {
    permutations::arrangements(n, k)
        .map(into_flat2)
        .map_err(to_js_err)
}

// ============================================================================
// Partitions
// ============================================================================

#[wasm_bindgen]
pub fn npart_table(n: usize, npart: usize) -> Vec<i64> {
    into_flat2(partition::npart_table(n, npart))
}

#[wasm_bindgen]
pub fn npart_count(n: i64, npart: i64) -> i64 {
    partition::npart_count(n, npart)
}

#[wasm_bindgen]
pub fn npart_check(a: &[i64], n: usize, npart: usize) -> bool {
    partition::npart_rsf_check(a, n, npart)
}

#[wasm_bindgen]
pub fn npart_rank_batch(parts_flat: &[i64], n: usize, npart: usize) -> Result<Vec<u64>, JsError> {
    let view = flat_view2(parts_flat, npart)?;
    partition::npart_rsf_lex_rank_batch(view, n, npart)
        .map(into_flat1)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn npart_unrank_batch(ranks: &[u64], n: i64, npart: i64) -> Result<Vec<i64>, JsError> {
    partition::npart_rsf_lex_unrank_batch(ArrayView1::from(ranks), n, npart)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn nparts(n: i64, npart: i64) -> Result<Vec<i64>, JsError> {
    partition::nparts(n, npart)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn npart_successor(
    a: &[i64],
    n: usize,
    npart: usize,
    rank: i64,
) -> Result<SuccessorResult, JsError> {
    into_succ(partition::npart_rsf_lex_successor(a, n, npart, rank))
}

// ============================================================================
// Balanced Sequences (Catalan / Dyck paths)
// ============================================================================

#[wasm_bindgen]
pub fn mountain(n: usize, x: usize, y: usize) -> Result<u64, JsError> {
    balseq::mountain(n, x, y).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn bal_seq_check(t: &[i64], n: usize) -> bool {
    balseq::bal_seq_check(t, n)
}

#[wasm_bindgen]
pub fn bal_seq_count(n: usize) -> Result<u64, JsError> {
    balseq::bal_seq_enum(n).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn bal_seq_rank_batch(seqs_flat: &[i64], n: usize) -> Result<Vec<u64>, JsError> {
    let view = flat_view2(seqs_flat, 2 * n)?;
    balseq::bal_seq_rank_batch(view, n)
        .map(into_flat1)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn bal_seq_unrank_batch(ranks: &[u64], n: usize) -> Result<Vec<i64>, JsError> {
    balseq::bal_seq_unrank_batch(ArrayView1::from(ranks), n)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn bal_seqs(n: usize) -> Result<Vec<i64>, JsError> {
    balseq::bal_seqs(n).map(into_flat2).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn bal_seq_successor(t: &[i64], n: usize, rank: i64) -> Result<SuccessorResult, JsError> {
    into_succ(balseq::bal_seq_successor(t, n, rank))
}

// ============================================================================
// Integer Compositions (stars-and-bars bijection)
// ============================================================================

#[wasm_bindgen]
pub fn comp_count(n: usize, k: usize) -> Result<u64, JsError> {
    composition::comp_count(n, k).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn comp_check(a: &[i64], n: usize, k: usize) -> bool {
    composition::comp_check(a, n, k)
}

#[wasm_bindgen]
pub fn comps(n: usize, k: usize, is_lex: bool) -> Result<Vec<i64>, JsError> {
    composition::comps(n, k, is_lex)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn comp_rank(
    comps_flat: &[i64],
    n: usize,
    k: usize,
    is_lex: bool,
) -> Result<Vec<u64>, JsError> {
    let view = flat_view2(comps_flat, k)?;
    composition::comp_rank(view, n, is_lex)
        .map(into_flat1)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn comp_unrank(ranks: &[u64], n: usize, k: usize, is_lex: bool) -> Result<Vec<i64>, JsError> {
    composition::comp_unrank(ArrayView1::from(ranks), n, k, is_lex)
        .map(into_flat2)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn comp_lex_successor(
    a: &[i64],
    n: usize,
    k: usize,
    rank: i64,
) -> Result<SuccessorResult, JsError> {
    into_succ(composition::comp_lex_successor(a, n, k, rank))
}

// ============================================================================
// Trees & Prüfer Sequences (0-based)
// ============================================================================

#[wasm_bindgen]
pub fn pruefer_check(p: &[i64]) -> bool {
    tree::pruefer_check(p)
}

#[wasm_bindgen]
pub fn pruefer_count(n: i64) -> u64 {
    tree::pruefer_enum(n)
}

#[wasm_bindgen]
pub fn pruefer_rank_batch(seqs_flat: &[i64], width: usize) -> Result<Vec<u64>, JsError> {
    let view = flat_view2(seqs_flat, width)?;
    tree::pruefer_rank_batch(view)
        .map(into_flat1)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn pruefer_unrank_batch(ranks: &[u64], n: i64) -> Result<Option<Vec<i64>>, JsError> {
    let res = tree::pruefer_unrank_batch(ArrayView1::from(ranks), n).map_err(to_js_err)?;
    Ok(res.map(into_flat2))
}

#[wasm_bindgen]
pub fn pruefers(n: i64) -> Result<Vec<i64>, JsError> {
    tree::pruefers(n).map(into_flat2).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn pruefer_successor(p: &[i64], rank: i64) -> Result<SuccessorResult, JsError> {
    into_succ(tree::pruefer_successor(p, rank))
}

#[wasm_bindgen]
pub fn pruefer_to_tree(p: &[i64]) -> Result<Vec<i64>, JsError> {
    tree::pruefer_to_tree(p).map(into_flat2).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn tree_to_pruefer(edges_flat: &[i64], num_edges: usize) -> Result<Vec<i64>, JsError> {
    let view = ArrayView2::from_shape((num_edges, 2), edges_flat)
        .map_err(|_| JsError::new("tree edge array must have shape (num_edges, 2)"))?;
    tree::tree_to_pruefer(view)
        .map(into_flat1)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn tree_check(edges_flat: &[i64], num_edges: usize) -> bool {
    ArrayView2::from_shape((num_edges, 2), edges_flat).is_ok_and(tree::tree_check)
}

#[wasm_bindgen]
pub fn tree_count(n: i64) -> u64 {
    tree::tree_enum(n)
}

// ============================================================================
// Pairing Functions & 2D Morton Codes
// ============================================================================

#[wasm_bindgen]
pub fn pair_check(pairs_flat: &[i64], num_pairs: usize, is_morton: bool) -> bool {
    ArrayView2::from_shape((num_pairs, 2), pairs_flat)
        .is_ok_and(|v| pairing::pair_check(v, is_morton))
}

#[wasm_bindgen]
pub fn pair_rank(pairs_flat: &[i64], method: &str) -> Result<Vec<u64>, JsError> {
    let parsed = pairing::PairingMethod::parse(method).map_err(to_js_err)?;
    let view = flat_view2(pairs_flat, 2)?;
    pairing::pair_rank(view, parsed)
        .map(into_flat1)
        .map_err(to_js_err)
}

#[wasm_bindgen]
pub fn pair_unrank(ranks: &[u64], method: &str) -> Result<Vec<i64>, JsError> {
    let parsed = pairing::PairingMethod::parse(method).map_err(to_js_err)?;
    Ok(into_flat2(pairing::pair_unrank(
        ArrayView1::from(ranks),
        parsed,
    )))
}

#[wasm_bindgen]
pub fn pair_successor(pair: &[i64], rank: i64, method: &str) -> Result<SuccessorResult, JsError> {
    let parsed = pairing::PairingMethod::parse(method).map_err(to_js_err)?;
    into_succ(pairing::pair_successor(pair, rank, parsed))
}
