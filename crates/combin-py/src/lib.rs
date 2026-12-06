//! PyO3 + `rust-numpy` Python extension module (`combin._core`).

use combin_core::{
    balseq, combinations, composition, pairing, partition, permutations, product, special,
    subsets as subset_mod, tree, CombinError,
};
use numpy::ndarray::{Array1, Array2, ArrayView2};
use numpy::{Element, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;

fn to_py_err(err: CombinError) -> PyErr {
    match err {
        CombinError::InvalidArgument(msg) => PyValueError::new_err(msg),
        CombinError::RankOutOfBounds { .. } => PyValueError::new_err(err.to_string()),
        CombinError::Overflow(msg) => PyOverflowError::new_err(msg),
    }
}

fn into_py1<'py, T: Element>(
    py: Python<'py>,
    res: Result<Array1<T>, CombinError>,
) -> PyResult<Bound<'py, PyArray1<T>>> {
    res.map(|a| PyArray1::from_owned_array(py, a))
        .map_err(to_py_err)
}

fn into_py2<'py, T: Element>(
    py: Python<'py>,
    res: Result<Array2<T>, CombinError>,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    res.map(|a| PyArray2::from_owned_array(py, a))
        .map_err(to_py_err)
}

fn into_py_succ<'py>(
    py: Python<'py>,
    res: Result<(Array1<i64>, u64), CombinError>,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    res.map(|(a, r)| (PyArray1::from_owned_array(py, a), r))
        .map_err(to_py_err)
}

// ============================================================================
// Special functions (binom, binom_int_exact, find_n, get_max_vertex, inverse_choose)
// ============================================================================

#[pyfunction]
fn binom_1d<'py>(
    py: Python<'py>,
    ns: PyReadonlyArray1<'py, i64>,
    ks: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let (n_view, k_view) = (ns.as_array(), ks.as_array());
    into_py1(py, py.allow_threads(|| special::binom_1d(n_view, k_view)))
}

#[pyfunction]
fn binom_exact_1d<'py>(
    py: Python<'py>,
    ns: PyReadonlyArray1<'py, i64>,
    ks: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let (n_view, k_view) = (ns.as_array(), ks.as_array());
    into_py1(
        py,
        py.allow_threads(|| special::binom_exact_1d(n_view, k_view)),
    )
}

#[pyfunction]
fn find_n(r: u64, k: usize) -> u64 {
    special::find_n(r, k)
}

#[pyfunction]
#[pyo3(signature = (r, m, n, use_lb=true, c_val=0))]
fn get_max_vertex(r: u64, m: usize, n: u64, use_lb: bool, c_val: u64) -> u64 {
    special::get_max_vertex(r, m, n, use_lb, c_val)
}

#[pyfunction]
#[pyo3(signature = (x, k, exact=true))]
fn inverse_choose(x: i64, k: usize, exact: bool) -> PyResult<u64> {
    if x < 0 {
        return Err(PyValueError::new_err("x must be a non-negative integer"));
    }
    special::inverse_choose(x as u64, k, exact).map_err(to_py_err)
}

// ============================================================================
// Combinations, Simplicial Boundary, & Multisets
// ============================================================================

#[pyfunction]
fn comb_check(c: Vec<i64>, n: usize) -> bool {
    combinations::comb_check(&c, n)
}

#[pyfunction]
#[pyo3(signature = (n, k, col_major=false, order="lex"))]
fn combs<'py>(
    py: Python<'py>,
    n: usize,
    k: usize,
    col_major: bool,
    order: &str,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    into_py2(
        py,
        py.allow_threads(|| combinations::combs_ordered(n, k, order, col_major)),
    )
}

#[pyfunction]
#[pyo3(signature = (combs, is_sorted=false))]
fn comb_rank_colex<'py>(
    py: Python<'py>,
    combs: PyReadonlyArray2<'py, i64>,
    is_sorted: bool,
) -> Bound<'py, PyArray1<u64>> {
    let view = combs.as_array();
    let out = py.allow_threads(|| combinations::comb_rank_colex(view, is_sorted));
    PyArray1::from_owned_array(py, out)
}

#[pyfunction]
#[pyo3(signature = (combs, is_sorted=false))]
fn comb_rank_gray<'py>(
    py: Python<'py>,
    combs: PyReadonlyArray2<'py, i64>,
    is_sorted: bool,
) -> Bound<'py, PyArray1<u64>> {
    let view = combs.as_array();
    let out = py.allow_threads(|| combinations::comb_rank_gray(view, is_sorted));
    PyArray1::from_owned_array(py, out)
}

#[pyfunction]
#[pyo3(signature = (combs, n, total=None, is_sorted=false))]
fn comb_rank_lex<'py>(
    py: Python<'py>,
    combs: PyReadonlyArray2<'py, i64>,
    n: usize,
    total: Option<u64>,
    is_sorted: bool,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let view = combs.as_array();
    into_py1(
        py,
        py.allow_threads(|| combinations::comb_rank_lex(view, n, total, is_sorted)),
    )
}

#[pyfunction]
fn comb_unrank_colex<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    k: usize,
) -> Bound<'py, PyArray2<i64>> {
    let view = ranks.as_array();
    let out = py.allow_threads(|| combinations::comb_unrank_colex(view, k));
    PyArray2::from_owned_array(py, out)
}

#[pyfunction]
fn comb_unrank_gray<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    k: usize,
) -> Bound<'py, PyArray2<i64>> {
    let view = ranks.as_array();
    let out = py.allow_threads(|| combinations::comb_unrank_gray(view, k));
    PyArray2::from_owned_array(py, out)
}

#[pyfunction]
fn comb_unrank_lex<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    n: usize,
    k: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let view = ranks.as_array();
    into_py2(
        py,
        py.allow_threads(|| combinations::comb_unrank_lex(view, n, k)),
    )
}

#[pyfunction]
#[pyo3(signature = (c, n, k, rank, is_gray=false))]
fn comb_successor<'py>(
    py: Python<'py>,
    c: Vec<i64>,
    n: usize,
    k: usize,
    rank: i64,
    is_gray: bool,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    let res = if is_gray {
        combinations::comb_gray_successor(&c, n, k, rank)
    } else {
        combinations::comb_lex_successor(&c, n, k, rank)
    };
    into_py_succ(py, res)
}

#[pyfunction]
#[pyo3(signature = (ranks, n, k, is_lex=false))]
fn comb_boundary_ranks<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    n: usize,
    k: usize,
    is_lex: bool,
) -> PyResult<Bound<'py, PyArray2<u64>>> {
    let view = ranks.as_array();
    into_py2(
        py,
        py.allow_threads(|| combinations::comb_boundary_ranks(view, n, k, is_lex)),
    )
}

#[pyfunction]
fn multiset_count(n: usize, k: usize) -> PyResult<u64> {
    combinations::multiset_count(n, k).map_err(to_py_err)
}

#[pyfunction]
fn multiset_check(m: Vec<i64>, n: usize) -> bool {
    combinations::multiset_check(&m, n)
}

#[pyfunction]
#[pyo3(signature = (multisets, n, is_lex=false, is_sorted=false))]
fn multiset_rank<'py>(
    py: Python<'py>,
    multisets: PyReadonlyArray2<'py, i64>,
    n: usize,
    is_lex: bool,
    is_sorted: bool,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let view = multisets.as_array();
    into_py1(
        py,
        py.allow_threads(|| combinations::multiset_rank(view, n, is_lex, is_sorted)),
    )
}

#[pyfunction]
#[pyo3(signature = (ranks, n, k, is_lex=false))]
fn multiset_unrank<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    n: usize,
    k: usize,
    is_lex: bool,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let view = ranks.as_array();
    into_py2(
        py,
        py.allow_threads(|| combinations::multiset_unrank(view, n, k, is_lex)),
    )
}

#[pyfunction]
fn multiset_lex_successor<'py>(
    py: Python<'py>,
    m: Vec<i64>,
    n: usize,
    k: usize,
    rank: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    into_py_succ(py, combinations::multiset_lex_successor(&m, n, k, rank))
}

#[pyfunction]
#[pyo3(signature = (n, k, is_lex=true))]
fn multisets<'py>(
    py: Python<'py>,
    n: usize,
    k: usize,
    is_lex: bool,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    into_py2(
        py,
        py.allow_threads(|| combinations::multisets(n, k, is_lex)),
    )
}

// ============================================================================
// Permutations & Arrangements (0-based)
// ============================================================================

#[pyfunction]
fn perm_check(p: Vec<i64>) -> bool {
    permutations::perm_check(&p)
}

#[pyfunction]
fn perm_count(n: i64) -> PyResult<u64> {
    if n < 0 {
        return Err(PyValueError::new_err("n must be nonnegative"));
    }
    permutations::perm_count(n as usize).map_err(to_py_err)
}

#[pyfunction]
fn perm_inv<'py>(py: Python<'py>, p: Vec<i64>) -> PyResult<Bound<'py, PyArray1<i64>>> {
    into_py1(py, permutations::perm_inv(&p))
}

#[pyfunction]
fn perm_inv_batch<'py>(
    py: Python<'py>,
    perms: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let view = perms.as_array();
    into_py2(py, py.allow_threads(|| permutations::perm_inv_batch(view)))
}

#[pyfunction]
#[pyo3(signature = (n, is_gray=false))]
fn perms<'py>(py: Python<'py>, n: usize, is_gray: bool) -> PyResult<Bound<'py, PyArray2<i64>>> {
    into_py2(py, py.allow_threads(|| permutations::perms(n, is_gray)))
}

#[pyfunction]
#[pyo3(signature = (perms, is_gray=false))]
fn perm_rank<'py>(
    py: Python<'py>,
    perms: PyReadonlyArray2<'py, i64>,
    is_gray: bool,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let view = perms.as_array();
    into_py1(
        py,
        py.allow_threads(|| permutations::perm_rank_batch(view, is_gray)),
    )
}

#[pyfunction]
#[pyo3(signature = (ranks, n, is_gray=false))]
fn perm_unrank<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    n: i64,
    is_gray: bool,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    if n < 1 {
        return Err(PyValueError::new_err("n must be >= 1"));
    }
    let view = ranks.as_array();
    into_py2(
        py,
        py.allow_threads(|| permutations::perm_unrank_batch(view, n as usize, is_gray)),
    )
}

#[pyfunction]
#[pyo3(signature = (p, rank, is_gray=false))]
fn perm_successor<'py>(
    py: Python<'py>,
    p: Vec<i64>,
    rank: i64,
    is_gray: bool,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    let res = if is_gray {
        permutations::perm_gray_successor(&p, rank)
    } else {
        permutations::perm_lex_successor(&p, rank)
    };
    into_py_succ(py, res)
}

#[pyfunction]
fn arrangement_count(n: i64, k: i64) -> PyResult<u64> {
    if n < 0 || k < 0 {
        return Err(PyValueError::new_err("n and k must be non-negative"));
    }
    permutations::arrangement_count(n as usize, k as usize).map_err(to_py_err)
}

#[pyfunction]
fn arrangement_check(a: Vec<i64>, n: usize, k: usize) -> bool {
    permutations::arrangement_check(&a, n, k)
}

#[pyfunction]
fn arrangement_rank_lex<'py>(
    py: Python<'py>,
    arrs: PyReadonlyArray2<'py, i64>,
    n: usize,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let view = arrs.as_array();
    into_py1(
        py,
        py.allow_threads(|| permutations::arrangement_rank_lex(view, n)),
    )
}

#[pyfunction]
fn arrangement_unrank_lex<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    n: usize,
    k: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let view = ranks.as_array();
    into_py2(
        py,
        py.allow_threads(|| permutations::arrangement_unrank_lex(view, n, k)),
    )
}

#[pyfunction]
fn arrangement_lex_successor<'py>(
    py: Python<'py>,
    a: Vec<i64>,
    n: usize,
    k: usize,
    rank: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    into_py_succ(py, permutations::arrangement_lex_successor(&a, n, k, rank))
}

#[pyfunction]
fn arrangements<'py>(py: Python<'py>, n: usize, k: usize) -> PyResult<Bound<'py, PyArray2<i64>>> {
    into_py2(py, py.allow_threads(|| permutations::arrangements(n, k)))
}

// ============================================================================
// Partitions
// ============================================================================

#[pyfunction]
fn npart_table<'py>(py: Python<'py>, n: i64, npart: i64) -> PyResult<Bound<'py, PyArray2<i64>>> {
    if n < 0 || npart < 0 {
        return Err(PyValueError::new_err("n and npart must be nonnegative"));
    }
    Ok(PyArray2::from_owned_array(
        py,
        partition::npart_table(n as usize, npart as usize),
    ))
}

#[pyfunction]
fn npart_count(n: i64, npart: i64) -> i64 {
    partition::npart_count(n, npart)
}

#[pyfunction]
fn npart_check(a: Vec<i64>, n: i64, npart: i64) -> bool {
    n >= 1 && npart >= 1 && partition::npart_rsf_check(&a, n as usize, npart as usize)
}

#[pyfunction]
fn npart_rank(a: Vec<i64>, n: i64, npart: i64) -> PyResult<u64> {
    if n < 1 || npart < 1 {
        return Err(PyValueError::new_err("n and npart must be >= 1"));
    }
    partition::npart_rsf_lex_rank(&a, n as usize, npart as usize).map_err(to_py_err)
}

#[pyfunction]
fn npart_unrank<'py>(
    py: Python<'py>,
    rank: i64,
    n: i64,
    npart: i64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    into_py1(py, partition::npart_rsf_lex_unrank(rank, n, npart))
}

#[pyfunction]
fn npart_rank_batch<'py>(
    py: Python<'py>,
    parts: PyReadonlyArray2<'py, i64>,
    n: i64,
    npart: i64,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    if n < 1 || npart < 1 {
        return Err(PyValueError::new_err("n and npart must be >= 1"));
    }
    let view = parts.as_array();
    into_py1(
        py,
        py.allow_threads(|| partition::npart_rsf_lex_rank_batch(view, n as usize, npart as usize)),
    )
}

#[pyfunction]
fn npart_unrank_batch<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    n: i64,
    npart: i64,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let view = ranks.as_array();
    into_py2(
        py,
        py.allow_threads(|| partition::npart_rsf_lex_unrank_batch(view, n, npart)),
    )
}

#[pyfunction]
fn nparts<'py>(py: Python<'py>, n: i64, npart: i64) -> PyResult<Bound<'py, PyArray2<i64>>> {
    into_py2(py, py.allow_threads(|| partition::nparts(n, npart)))
}

#[pyfunction]
fn npart_successor<'py>(
    py: Python<'py>,
    a: Vec<i64>,
    n: i64,
    npart: i64,
    rank: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    if n < 1 || npart < 1 {
        return Err(PyValueError::new_err("n and npart must be >= 1"));
    }
    into_py_succ(
        py,
        partition::npart_rsf_lex_successor(&a, n as usize, npart as usize, rank),
    )
}

// ============================================================================
// Trees & Prüfer sequences (0-based)
// ============================================================================

#[pyfunction]
fn pruefer_check(p: Vec<i64>) -> bool {
    tree::pruefer_check(&p)
}

#[pyfunction]
fn pruefer_count(n: i64) -> u64 {
    tree::pruefer_enum(n)
}

#[pyfunction]
fn pruefer_rank(p: Vec<i64>) -> PyResult<u64> {
    tree::pruefer_rank(&p).map_err(to_py_err)
}

#[pyfunction]
fn pruefer_unrank<'py>(
    py: Python<'py>,
    rank: i64,
    n: i64,
) -> PyResult<Option<Bound<'py, PyArray1<i64>>>> {
    let res = tree::pruefer_unrank(rank, n).map_err(to_py_err)?;
    Ok(res.map(|v| PyArray1::from_owned_array(py, v)))
}

#[pyfunction]
fn pruefer_rank_batch<'py>(
    py: Python<'py>,
    seqs: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let view = seqs.as_array();
    into_py1(py, py.allow_threads(|| tree::pruefer_rank_batch(view)))
}

#[pyfunction]
fn pruefer_unrank_batch<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    n: i64,
) -> PyResult<Option<Bound<'py, PyArray2<i64>>>> {
    let view = ranks.as_array();
    let res = py
        .allow_threads(|| tree::pruefer_unrank_batch(view, n))
        .map_err(to_py_err)?;
    Ok(res.map(|v| PyArray2::from_owned_array(py, v)))
}

#[pyfunction]
fn pruefers<'py>(py: Python<'py>, n: i64) -> PyResult<Bound<'py, PyArray2<i64>>> {
    into_py2(py, py.allow_threads(|| tree::pruefers(n)))
}

#[pyfunction]
fn pruefer_successor<'py>(
    py: Python<'py>,
    p: Vec<i64>,
    rank: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    into_py_succ(py, tree::pruefer_successor(&p, rank))
}

#[pyfunction]
fn pruefer_to_tree<'py>(py: Python<'py>, p: Vec<i64>) -> PyResult<Bound<'py, PyArray2<i64>>> {
    into_py2(py, tree::pruefer_to_tree(&p))
}

#[pyfunction]
fn tree_to_pruefer<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    into_py1(py, tree::tree_to_pruefer(edges.as_array()))
}

#[pyfunction]
fn tree_check(edges_flat: Vec<i64>, num_edges: usize) -> bool {
    ArrayView2::from_shape((num_edges, 2), &edges_flat).is_ok_and(tree::tree_check)
}

#[pyfunction]
fn tree_count(n: i64) -> u64 {
    tree::tree_enum(n)
}

// ============================================================================
// Balanced sequences
// ============================================================================

#[pyfunction]
fn mountain(n: i64, x: i64, y: i64) -> PyResult<u64> {
    if n <= 0 || x < 0 {
        return Err(PyValueError::new_err("n must be >= 1 and x >= 0"));
    }
    if y < 0 {
        return Ok(0);
    }
    balseq::mountain(n as usize, x as usize, y as usize).map_err(to_py_err)
}

#[pyfunction]
fn bal_seq_check(t: Vec<i64>, n: i64) -> bool {
    n >= 1 && balseq::bal_seq_check(&t, n as usize)
}

#[pyfunction]
fn bal_seq_count(n: i64) -> PyResult<u64> {
    if n < 0 {
        return Ok(0);
    }
    balseq::bal_seq_enum(n as usize).map_err(to_py_err)
}

#[pyfunction]
fn bal_seq_rank(t: Vec<i64>, n: i64) -> PyResult<u64> {
    if n < 1 {
        return Err(PyValueError::new_err("n must be >= 1"));
    }
    balseq::bal_seq_rank(&t, n as usize).map_err(to_py_err)
}

#[pyfunction]
fn bal_seq_unrank<'py>(py: Python<'py>, rank: i64, n: i64) -> PyResult<Bound<'py, PyArray1<i64>>> {
    if n < 1 {
        return Err(PyValueError::new_err("n must be >= 1"));
    }
    if rank < 0 {
        return Err(PyValueError::new_err("illegal rank"));
    }
    into_py1(py, balseq::bal_seq_unrank(rank as u64, n as usize))
}

#[pyfunction]
fn bal_seq_rank_batch<'py>(
    py: Python<'py>,
    seqs: PyReadonlyArray2<'py, i64>,
    n: i64,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    if n < 1 {
        return Err(PyValueError::new_err("n must be >= 1"));
    }
    let view = seqs.as_array();
    into_py1(
        py,
        py.allow_threads(|| balseq::bal_seq_rank_batch(view, n as usize)),
    )
}

#[pyfunction]
fn bal_seq_unrank_batch<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    n: i64,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    if n < 1 {
        return Err(PyValueError::new_err("n must be >= 1"));
    }
    let view = ranks.as_array();
    into_py2(
        py,
        py.allow_threads(|| balseq::bal_seq_unrank_batch(view, n as usize)),
    )
}

#[pyfunction]
fn bal_seqs<'py>(py: Python<'py>, n: i64) -> PyResult<Bound<'py, PyArray2<i64>>> {
    if n < 1 {
        return Err(PyValueError::new_err("n must be >= 1"));
    }
    into_py2(py, py.allow_threads(|| balseq::bal_seqs(n as usize)))
}

#[pyfunction]
fn bal_seq_successor<'py>(
    py: Python<'py>,
    t: Vec<i64>,
    n: i64,
    rank: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    if n < 1 {
        return Err(PyValueError::new_err("n must be >= 1"));
    }
    into_py_succ(py, balseq::bal_seq_successor(&t, n as usize, rank))
}

// ============================================================================
// Pairing functions & 2D Morton codes
// ============================================================================

#[pyfunction]
#[pyo3(signature = (pairs_flat, num_pairs, is_morton=false))]
fn pair_check(pairs_flat: Vec<i64>, num_pairs: usize, is_morton: bool) -> bool {
    ArrayView2::from_shape((num_pairs, 2), &pairs_flat)
        .is_ok_and(|v| pairing::pair_check(v, is_morton))
}

#[pyfunction]
fn cantor_rank<'py>(
    py: Python<'py>,
    pairs: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let view = pairs.as_array();
    into_py1(py, py.allow_threads(|| pairing::cantor_rank(view)))
}

#[pyfunction]
fn cantor_unrank<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
) -> Bound<'py, PyArray2<i64>> {
    let view = ranks.as_array();
    PyArray2::from_owned_array(py, py.allow_threads(|| pairing::cantor_unrank(view)))
}

#[pyfunction]
fn szudzik_rank<'py>(
    py: Python<'py>,
    pairs: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let view = pairs.as_array();
    into_py1(py, py.allow_threads(|| pairing::szudzik_rank(view)))
}

#[pyfunction]
fn szudzik_unrank<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
) -> Bound<'py, PyArray2<i64>> {
    let view = ranks.as_array();
    PyArray2::from_owned_array(py, py.allow_threads(|| pairing::szudzik_unrank(view)))
}

#[pyfunction]
fn rosenberg_strong_rank<'py>(
    py: Python<'py>,
    pairs: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let view = pairs.as_array();
    into_py1(
        py,
        py.allow_threads(|| pairing::rosenberg_strong_rank(view)),
    )
}

#[pyfunction]
fn rosenberg_strong_unrank<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
) -> Bound<'py, PyArray2<i64>> {
    let view = ranks.as_array();
    PyArray2::from_owned_array(
        py,
        py.allow_threads(|| pairing::rosenberg_strong_unrank(view)),
    )
}

#[pyfunction]
fn morton_rank<'py>(
    py: Python<'py>,
    pairs: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let view = pairs.as_array();
    into_py1(py, py.allow_threads(|| pairing::morton_rank(view)))
}

#[pyfunction]
fn morton_unrank<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
) -> Bound<'py, PyArray2<i64>> {
    let view = ranks.as_array();
    PyArray2::from_owned_array(py, py.allow_threads(|| pairing::morton_unrank(view)))
}

#[pyfunction]
#[pyo3(signature = (pair, rank=0, method="cantor"))]
fn pair_successor<'py>(
    py: Python<'py>,
    pair: Vec<i64>,
    rank: i64,
    method: &str,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    let parsed = pairing::PairingMethod::parse(method).map_err(to_py_err)?;
    into_py_succ(py, pairing::pair_successor(&pair, rank, parsed))
}

// ============================================================================
// Subsets (binary indicator matrices)
// ============================================================================

#[pyfunction]
fn subset_count(n: i64) -> PyResult<u64> {
    if n < 0 {
        return Err(PyValueError::new_err(
            "n must satisfy 0 <= n < 64 for 64-bit subset counts",
        ));
    }
    subset_mod::subset_count(n as usize).map_err(to_py_err)
}

#[pyfunction]
fn subset_check(indicators_flat: Vec<i64>, m: usize, n: usize) -> bool {
    ArrayView2::from_shape((m, n), &indicators_flat).is_ok_and(subset_mod::subset_check)
}

#[pyfunction]
#[pyo3(signature = (indicators, order="lex"))]
fn subset_rank<'py>(
    py: Python<'py>,
    indicators: PyReadonlyArray2<'py, i64>,
    order: &str,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let parsed = subset_mod::SubsetOrder::parse(order).map_err(to_py_err)?;
    let view = indicators.as_array();
    into_py1(
        py,
        py.allow_threads(|| subset_mod::subset_rank(view, parsed)),
    )
}

#[pyfunction]
#[pyo3(signature = (ranks, n, order="lex"))]
fn subset_unrank<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    n: i64,
    order: &str,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    if n < 0 {
        return Err(PyValueError::new_err("n must satisfy 0 <= n < 64"));
    }
    let parsed = subset_mod::SubsetOrder::parse(order).map_err(to_py_err)?;
    let view = ranks.as_array();
    into_py2(
        py,
        py.allow_threads(|| subset_mod::subset_unrank(view, n as usize, parsed)),
    )
}

#[pyfunction]
#[pyo3(signature = (n, order="lex"))]
fn subsets<'py>(py: Python<'py>, n: i64, order: &str) -> PyResult<Bound<'py, PyArray2<i64>>> {
    if n < 0 {
        return Err(PyValueError::new_err("n must satisfy 0 <= n < 64"));
    }
    let parsed = subset_mod::SubsetOrder::parse(order).map_err(to_py_err)?;
    into_py2(
        py,
        py.allow_threads(|| subset_mod::subsets(n as usize, parsed)),
    )
}

#[pyfunction]
#[pyo3(signature = (indicator, rank=0, order="lex"))]
fn subset_successor<'py>(
    py: Python<'py>,
    indicator: Vec<i64>,
    rank: i64,
    order: &str,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    let parsed = subset_mod::SubsetOrder::parse(order).map_err(to_py_err)?;
    into_py_succ(py, subset_mod::subset_successor(&indicator, rank, parsed))
}

// ============================================================================
// Cartesian Products (mixed-radix)
// ============================================================================

#[pyfunction]
fn product_count(dims: Vec<i64>) -> PyResult<u64> {
    product::product_count(&dims).map_err(to_py_err)
}

#[pyfunction]
fn product_check(tuples_flat: Vec<i64>, m: usize, dims: Vec<i64>) -> bool {
    ArrayView2::from_shape((m, dims.len()), &tuples_flat)
        .is_ok_and(|v| product::product_check(v, &dims))
}

#[pyfunction]
#[pyo3(signature = (dims, order="lex"))]
fn products<'py>(
    py: Python<'py>,
    dims: Vec<i64>,
    order: &str,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let parsed = product::ProductOrder::parse(order).map_err(to_py_err)?;
    into_py2(py, py.allow_threads(|| product::products(&dims, parsed)))
}

#[pyfunction]
#[pyo3(signature = (tuples, dims, order="lex"))]
fn product_rank<'py>(
    py: Python<'py>,
    tuples: PyReadonlyArray2<'py, i64>,
    dims: Vec<i64>,
    order: &str,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let parsed = product::ProductOrder::parse(order).map_err(to_py_err)?;
    let view = tuples.as_array();
    into_py1(
        py,
        py.allow_threads(|| product::product_rank(view, &dims, parsed)),
    )
}

#[pyfunction]
#[pyo3(signature = (ranks, dims, order="lex"))]
fn product_unrank<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    dims: Vec<i64>,
    order: &str,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let parsed = product::ProductOrder::parse(order).map_err(to_py_err)?;
    let view = ranks.as_array();
    into_py2(
        py,
        py.allow_threads(|| product::product_unrank(view, &dims, parsed)),
    )
}

#[pyfunction]
#[pyo3(signature = (t, dims, rank, order="lex"))]
fn product_successor<'py>(
    py: Python<'py>,
    t: Vec<i64>,
    dims: Vec<i64>,
    rank: i64,
    order: &str,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    let parsed = product::ProductOrder::parse(order).map_err(to_py_err)?;
    into_py_succ(py, product::product_successor(&t, &dims, rank, parsed))
}

// ============================================================================
// Integer Compositions (stars-and-bars bijection)
// ============================================================================

#[pyfunction]
fn comp_count(n: i64, k: i64) -> PyResult<u64> {
    if n < 0 || k < 0 {
        return Ok(0);
    }
    composition::comp_count(n as usize, k as usize).map_err(to_py_err)
}

#[pyfunction]
fn comp_check(a: Vec<i64>, n: i64, k: i64) -> bool {
    n >= 0 && k >= 1 && composition::comp_check(&a, n as usize, k as usize)
}

#[pyfunction]
#[pyo3(signature = (n, k, is_lex=true))]
fn comps<'py>(
    py: Python<'py>,
    n: usize,
    k: usize,
    is_lex: bool,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    into_py2(py, py.allow_threads(|| composition::comps(n, k, is_lex)))
}

#[pyfunction]
#[pyo3(signature = (comps, n, is_lex=true))]
fn comp_rank<'py>(
    py: Python<'py>,
    comps: PyReadonlyArray2<'py, i64>,
    n: usize,
    is_lex: bool,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let view = comps.as_array();
    into_py1(
        py,
        py.allow_threads(|| composition::comp_rank(view, n, is_lex)),
    )
}

#[pyfunction]
#[pyo3(signature = (ranks, n, k, is_lex=true))]
fn comp_unrank<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    n: usize,
    k: usize,
    is_lex: bool,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let view = ranks.as_array();
    into_py2(
        py,
        py.allow_threads(|| composition::comp_unrank(view, n, k, is_lex)),
    )
}

#[pyfunction]
fn comp_lex_successor<'py>(
    py: Python<'py>,
    a: Vec<i64>,
    n: usize,
    k: usize,
    rank: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    into_py_succ(py, composition::comp_lex_successor(&a, n, k, rank))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Special
    m.add_function(wrap_pyfunction!(binom_1d, m)?)?;
    m.add_function(wrap_pyfunction!(binom_exact_1d, m)?)?;
    m.add_function(wrap_pyfunction!(find_n, m)?)?;
    m.add_function(wrap_pyfunction!(get_max_vertex, m)?)?;
    m.add_function(wrap_pyfunction!(inverse_choose, m)?)?;

    // Combinations, simplicial boundary, & multisets
    m.add_function(wrap_pyfunction!(comb_check, m)?)?;
    m.add_function(wrap_pyfunction!(combs, m)?)?;
    m.add_function(wrap_pyfunction!(comb_rank_colex, m)?)?;
    m.add_function(wrap_pyfunction!(comb_rank_gray, m)?)?;
    m.add_function(wrap_pyfunction!(comb_rank_lex, m)?)?;
    m.add_function(wrap_pyfunction!(comb_unrank_colex, m)?)?;
    m.add_function(wrap_pyfunction!(comb_unrank_gray, m)?)?;
    m.add_function(wrap_pyfunction!(comb_unrank_lex, m)?)?;
    m.add_function(wrap_pyfunction!(comb_successor, m)?)?;
    m.add_function(wrap_pyfunction!(comb_boundary_ranks, m)?)?;
    m.add_function(wrap_pyfunction!(multiset_count, m)?)?;
    m.add_function(wrap_pyfunction!(multiset_check, m)?)?;
    m.add_function(wrap_pyfunction!(multiset_rank, m)?)?;
    m.add_function(wrap_pyfunction!(multiset_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(multiset_lex_successor, m)?)?;
    m.add_function(wrap_pyfunction!(multisets, m)?)?;

    // Permutations & arrangements
    m.add_function(wrap_pyfunction!(perm_check, m)?)?;
    m.add_function(wrap_pyfunction!(perm_count, m)?)?;
    m.add_function(wrap_pyfunction!(perm_inv, m)?)?;
    m.add_function(wrap_pyfunction!(perm_inv_batch, m)?)?;
    m.add_function(wrap_pyfunction!(perms, m)?)?;
    m.add_function(wrap_pyfunction!(perm_rank, m)?)?;
    m.add_function(wrap_pyfunction!(perm_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(perm_successor, m)?)?;
    m.add_function(wrap_pyfunction!(arrangement_count, m)?)?;
    m.add_function(wrap_pyfunction!(arrangement_check, m)?)?;
    m.add_function(wrap_pyfunction!(arrangement_rank_lex, m)?)?;
    m.add_function(wrap_pyfunction!(arrangement_unrank_lex, m)?)?;
    m.add_function(wrap_pyfunction!(arrangement_lex_successor, m)?)?;
    m.add_function(wrap_pyfunction!(arrangements, m)?)?;

    // Partitions
    m.add_function(wrap_pyfunction!(npart_table, m)?)?;
    m.add_function(wrap_pyfunction!(npart_count, m)?)?;
    m.add_function(wrap_pyfunction!(npart_check, m)?)?;
    m.add_function(wrap_pyfunction!(npart_rank, m)?)?;
    m.add_function(wrap_pyfunction!(npart_rank_batch, m)?)?;
    m.add_function(wrap_pyfunction!(npart_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(npart_unrank_batch, m)?)?;
    m.add_function(wrap_pyfunction!(nparts, m)?)?;
    m.add_function(wrap_pyfunction!(npart_successor, m)?)?;

    // Trees & Prüfer
    m.add_function(wrap_pyfunction!(pruefer_check, m)?)?;
    m.add_function(wrap_pyfunction!(pruefer_count, m)?)?;
    m.add_function(wrap_pyfunction!(pruefer_rank, m)?)?;
    m.add_function(wrap_pyfunction!(pruefer_rank_batch, m)?)?;
    m.add_function(wrap_pyfunction!(pruefer_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(pruefer_unrank_batch, m)?)?;
    m.add_function(wrap_pyfunction!(pruefers, m)?)?;
    m.add_function(wrap_pyfunction!(pruefer_successor, m)?)?;
    m.add_function(wrap_pyfunction!(pruefer_to_tree, m)?)?;
    m.add_function(wrap_pyfunction!(tree_to_pruefer, m)?)?;
    m.add_function(wrap_pyfunction!(tree_check, m)?)?;
    m.add_function(wrap_pyfunction!(tree_count, m)?)?;

    // Balanced sequences
    m.add_function(wrap_pyfunction!(mountain, m)?)?;
    m.add_function(wrap_pyfunction!(bal_seq_check, m)?)?;
    m.add_function(wrap_pyfunction!(bal_seq_count, m)?)?;
    m.add_function(wrap_pyfunction!(bal_seq_rank, m)?)?;
    m.add_function(wrap_pyfunction!(bal_seq_rank_batch, m)?)?;
    m.add_function(wrap_pyfunction!(bal_seq_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(bal_seq_unrank_batch, m)?)?;
    m.add_function(wrap_pyfunction!(bal_seqs, m)?)?;
    m.add_function(wrap_pyfunction!(bal_seq_successor, m)?)?;

    // Pairing functions & 2D Morton codes
    m.add_function(wrap_pyfunction!(pair_check, m)?)?;
    m.add_function(wrap_pyfunction!(cantor_rank, m)?)?;
    m.add_function(wrap_pyfunction!(cantor_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(szudzik_rank, m)?)?;
    m.add_function(wrap_pyfunction!(szudzik_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(rosenberg_strong_rank, m)?)?;
    m.add_function(wrap_pyfunction!(rosenberg_strong_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(morton_rank, m)?)?;
    m.add_function(wrap_pyfunction!(morton_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(pair_successor, m)?)?;

    // Subsets
    m.add_function(wrap_pyfunction!(subset_count, m)?)?;
    m.add_function(wrap_pyfunction!(subset_check, m)?)?;
    m.add_function(wrap_pyfunction!(subset_rank, m)?)?;
    m.add_function(wrap_pyfunction!(subset_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(subsets, m)?)?;
    m.add_function(wrap_pyfunction!(subset_successor, m)?)?;

    // Cartesian Products
    m.add_function(wrap_pyfunction!(product_count, m)?)?;
    m.add_function(wrap_pyfunction!(product_check, m)?)?;
    m.add_function(wrap_pyfunction!(products, m)?)?;
    m.add_function(wrap_pyfunction!(product_rank, m)?)?;
    m.add_function(wrap_pyfunction!(product_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(product_successor, m)?)?;

    // Integer Compositions
    m.add_function(wrap_pyfunction!(comp_count, m)?)?;
    m.add_function(wrap_pyfunction!(comp_check, m)?)?;
    m.add_function(wrap_pyfunction!(comps, m)?)?;
    m.add_function(wrap_pyfunction!(comp_rank, m)?)?;
    m.add_function(wrap_pyfunction!(comp_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(comp_lex_successor, m)?)?;

    Ok(())
}
