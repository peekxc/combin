//! PyO3 + `rust-numpy` Python extension module (`combin._core`).

use combin_core::{
    balseq, combinations, composition, connectivity, graycode, hashing, pairing, partition,
    permutations, product, special, tree, CombinError,
};
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;

fn to_py_err(err: CombinError) -> PyErr {
    match err {
        CombinError::InvalidArgument(msg) => PyValueError::new_err(msg),
        CombinError::RankOutOfBounds { .. } => PyValueError::new_err(err.to_string()),
        CombinError::Overflow(msg) => PyOverflowError::new_err(msg),
    }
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
    let n_slice = ns.as_slice()?;
    let k_slice = ks.as_slice()?;
    let mut out = vec![0u64; n_slice.len()];
    py.allow_threads(|| special::binom_slice_into(n_slice, k_slice, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn binom_exact_1d<'py>(
    py: Python<'py>,
    ns: PyReadonlyArray1<'py, i64>,
    ks: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let n_slice = ns.as_slice()?;
    let k_slice = ks.as_slice()?;
    let mut out = vec![0u64; n_slice.len()];
    py.allow_threads(|| special::binom_exact_slice_into(n_slice, k_slice, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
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
// Combinations
// ============================================================================

#[pyfunction]
fn comb_check(c: Vec<i64>, n: usize) -> bool {
    combinations::comb_check(&c, n)
}

#[pyfunction]
#[pyo3(signature = (n, k, col_major=false))]
fn combs<'py>(
    py: Python<'py>,
    n: usize,
    k: usize,
    col_major: bool,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    if k > n {
        return PyArray2::from_vec2(py, &Vec::<Vec<i64>>::new()).map_err(Into::into);
    }
    let total = special::binom_checked(n as i64, k as i64).map_err(to_py_err)? as usize;
    let mut flat = vec![0i64; total * k];
    if col_major {
        py.allow_threads(|| combinations::combs_col_into(n, k, &mut flat))
            .map_err(to_py_err)?;
        let arr1 = PyArray1::from_vec(py, flat);
        arr1.reshape([k, total])
    } else {
        py.allow_threads(|| combinations::combs_into(n, k, &mut flat))
            .map_err(to_py_err)?;
        let arr1 = PyArray1::from_vec(py, flat);
        arr1.reshape([total, k])
    }
}

#[pyfunction]
#[pyo3(signature = (combs, is_sorted=false))]
fn comb_rank_colex<'py>(
    py: Python<'py>,
    combs: PyReadonlyArray2<'py, i64>,
    is_sorted: bool,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let shape = combs.shape();
    let (m, k) = (shape[0], shape[1]);
    let slice = combs.as_slice()?;
    let mut out = vec![0u64; m];
    py.allow_threads(|| combinations::comb_rank_colex_into(slice, m, k, is_sorted, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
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
    let shape = combs.shape();
    let (m, k) = (shape[0], shape[1]);
    let slice = combs.as_slice()?;
    let mut out = vec![0u64; m];
    py.allow_threads(|| {
        combinations::comb_rank_lex_into(slice, m, n, k, total, is_sorted, &mut out)
    })
    .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn comb_unrank_colex<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    k: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let r_slice = ranks.as_slice()?;
    let m = r_slice.len();
    let mut out = vec![0i64; m * k];
    py.allow_threads(|| combinations::comb_unrank_colex_into(r_slice, k, &mut out))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, out).reshape([m, k])
}

#[pyfunction]
fn comb_unrank_lex<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    n: usize,
    k: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let r_slice = ranks.as_slice()?;
    let m = r_slice.len();
    let mut out = vec![0i64; m * k];
    py.allow_threads(|| combinations::comb_unrank_lex_into(r_slice, n, k, &mut out))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, out).reshape([m, k])
}

#[pyfunction]
fn comb_lex_successor<'py>(
    py: Python<'py>,
    c: Vec<i64>,
    n: usize,
    k: usize,
    rank: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    let (next, next_rank) = combinations::comb_lex_successor(&c, n, k, rank).map_err(to_py_err)?;
    Ok((PyArray1::from_vec(py, next), next_rank))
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
    let slice = ranks.as_slice()?;
    let m = slice.len();
    let mut out = vec![0u64; m * k];
    py.allow_threads(|| combinations::comb_boundary_ranks_into(slice, n, k, is_lex, &mut out))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, out).reshape([m, k])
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
    let shape = multisets.shape();
    let (m_count, k) = (shape[0], shape[1]);
    let slice = multisets.as_slice()?;
    let mut out = vec![0u64; m_count];
    py.allow_threads(|| {
        combinations::multiset_rank_into(slice, m_count, n, k, is_lex, is_sorted, &mut out)
    })
    .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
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
    let slice = ranks.as_slice()?;
    let m = slice.len();
    let mut out = vec![0i64; m * k];
    py.allow_threads(|| combinations::multiset_unrank_into(slice, n, k, is_lex, &mut out))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, out).reshape([m, k])
}

#[pyfunction]
fn multiset_lex_successor<'py>(
    py: Python<'py>,
    m: Vec<i64>,
    n: usize,
    k: usize,
    rank: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    let (next, next_rank) =
        combinations::multiset_lex_successor(&m, n, k, rank).map_err(to_py_err)?;
    Ok((PyArray1::from_vec(py, next), next_rank))
}

// ============================================================================
// Gray codes
// ============================================================================

#[pyfunction]
fn gray_code_check(t: Vec<i64>) -> bool {
    graycode::gray_code_check(&t)
}

#[pyfunction]
fn gray_code_count(n: usize) -> PyResult<u64> {
    graycode::gray_code_count(n).map_err(to_py_err)
}

#[pyfunction]
fn gray_code_rank(t: Vec<i64>) -> PyResult<u64> {
    graycode::gray_code_rank(&t).map_err(to_py_err)
}

#[pyfunction]
fn gray_code_unrank<'py>(
    py: Python<'py>,
    rank: i64,
    n: i64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    if n < 1 {
        return Err(PyValueError::new_err("n must be >= 1"));
    }
    if rank < 0 {
        return Err(PyValueError::new_err("Illegal rank"));
    }
    let nu = n as usize;
    let mut out = vec![0i64; nu];
    graycode::gray_code_unrank_into(rank as u64, nu, &mut out).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn gray_code_successor<'py>(
    py: Python<'py>,
    t: Vec<i64>,
    rank: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    let (next, next_rank) = graycode::gray_code_successor(&t, rank).map_err(to_py_err)?;
    Ok((PyArray1::from_vec(py, next), next_rank))
}

// ============================================================================
// Permutations (0-based)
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
    let inv = permutations::perm_inv(&p).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, inv))
}

#[pyfunction]
fn perm_lex_rank(p: Vec<i64>) -> PyResult<u64> {
    permutations::perm_lex_rank(&p).map_err(to_py_err)
}

#[pyfunction]
fn perm_lex_unrank<'py>(py: Python<'py>, rank: i64, n: i64) -> PyResult<Bound<'py, PyArray1<i64>>> {
    if n < 1 {
        return Err(PyValueError::new_err("n must be >= 1"));
    }
    if rank < 0 {
        return Err(PyValueError::new_err("illegal rank"));
    }
    let out = permutations::perm_lex_unrank(rank as u64, n as usize).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn perm_lex_successor<'py>(
    py: Python<'py>,
    p: Vec<i64>,
    rank: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    let (next, next_rank) = permutations::perm_lex_successor(&p, rank).map_err(to_py_err)?;
    Ok((PyArray1::from_vec(py, next), next_rank))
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
    let shape = arrs.shape();
    let (m, k) = (shape[0], shape[1]);
    let slice = arrs.as_slice()?;
    let mut out = vec![0u64; m];
    py.allow_threads(|| permutations::arrangement_rank_lex_into(slice, m, n, k, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn arrangement_unrank_lex<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    n: usize,
    k: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let slice = ranks.as_slice()?;
    let m = slice.len();
    let mut out = vec![0i64; m * k];
    py.allow_threads(|| permutations::arrangement_unrank_lex_into(slice, n, k, &mut out))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, out).reshape([m, k])
}

#[pyfunction]
fn arrangement_lex_successor<'py>(
    py: Python<'py>,
    a: Vec<i64>,
    n: usize,
    k: usize,
    rank: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    let (next, next_rank) =
        permutations::arrangement_lex_successor(&a, n, k, rank).map_err(to_py_err)?;
    Ok((PyArray1::from_vec(py, next), next_rank))
}

// ============================================================================
// Partitions
// ============================================================================

#[pyfunction]
fn npart_table<'py>(py: Python<'py>, n: i64, npart: i64) -> PyResult<Bound<'py, PyArray2<i64>>> {
    if n < 0 || npart < 0 {
        return Err(PyValueError::new_err("n and npart must be nonnegative"));
    }
    let nu = n as usize;
    let ku = npart as usize;
    let flat = partition::npart_table(nu, ku);
    PyArray1::from_vec(py, flat).reshape([nu + 1, ku + 1])
}

#[pyfunction]
fn npart_count(n: i64, npart: i64) -> i64 {
    partition::npart_count(n, npart)
}

#[pyfunction]
fn npart_rsf_check(a: Vec<i64>, n: i64, npart: i64) -> bool {
    if n < 1 || npart < 1 {
        return false;
    }
    partition::npart_rsf_check(&a, n as usize, npart as usize)
}

#[pyfunction]
fn npart_rsf_lex_rank(a: Vec<i64>, n: i64, npart: i64) -> PyResult<u64> {
    if n < 1 || npart < 1 {
        return Err(PyValueError::new_err("n and npart must be >= 1"));
    }
    partition::npart_rsf_lex_rank(&a, n as usize, npart as usize).map_err(to_py_err)
}

#[pyfunction]
fn npart_rsf_lex_unrank<'py>(
    py: Python<'py>,
    rank: i64,
    n: i64,
    npart: i64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let out = partition::npart_rsf_lex_unrank(rank, n, npart).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn npart_rsf_lex_successor<'py>(
    py: Python<'py>,
    a: Vec<i64>,
    n: i64,
    npart: i64,
    rank: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    if n < 1 || npart < 1 {
        return Err(PyValueError::new_err("n and npart must be >= 1"));
    }
    let (next, next_rank) =
        partition::npart_rsf_lex_successor(&a, n as usize, npart as usize, rank)
            .map_err(to_py_err)?;
    Ok((PyArray1::from_vec(py, next), next_rank))
}

// ============================================================================
// Trees & Prüfer sequences (0-based)
// ============================================================================

#[pyfunction]
fn pruefer_check(p: Vec<i64>) -> bool {
    tree::pruefer_check(&p)
}

#[pyfunction]
fn pruefer_enum(n: i64) -> u64 {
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
    Ok(res.map(|v| PyArray1::from_vec(py, v)))
}

#[pyfunction]
fn pruefer_successor<'py>(
    py: Python<'py>,
    p: Vec<i64>,
    rank: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    let (next, next_rank) = tree::pruefer_successor(&p, rank).map_err(to_py_err)?;
    Ok((PyArray1::from_vec(py, next), next_rank))
}

#[pyfunction]
fn pruefer_to_tree<'py>(py: Python<'py>, p: Vec<i64>) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let num_edges = p.len() + 1;
    let flat = tree::pruefer_to_tree(&p).map_err(to_py_err)?;
    PyArray1::from_vec(py, flat).reshape([num_edges, 2])
}

#[pyfunction]
fn tree_to_pruefer<'py>(
    py: Python<'py>,
    edges: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let shape = edges.shape();
    if shape[1] != 2 {
        return Err(PyValueError::new_err("edges must have shape (n - 1, 2)"));
    }
    let slice = edges.as_slice()?;
    let code = tree::tree_to_pruefer(slice, shape[0]).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, code))
}

#[pyfunction]
fn tree_check(edges_flat: Vec<i64>, num_edges: usize) -> bool {
    tree::tree_check(&edges_flat, num_edges)
}

#[pyfunction]
fn tree_enum(n: i64) -> u64 {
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
    if n < 1 {
        return false;
    }
    balseq::bal_seq_check(&t, n as usize)
}

#[pyfunction]
fn bal_seq_enum(n: i64) -> PyResult<u64> {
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
    let out = balseq::bal_seq_unrank(rank as u64, n as usize).map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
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
    let (next, next_rank) = balseq::bal_seq_successor(&t, n as usize, rank).map_err(to_py_err)?;
    Ok((PyArray1::from_vec(py, next), next_rank))
}

// ============================================================================
// Pairing functions & 2D Morton codes
// ============================================================================

#[pyfunction]
#[pyo3(signature = (pairs_flat, num_pairs, is_morton=false))]
fn pair_check(pairs_flat: Vec<i64>, num_pairs: usize, is_morton: bool) -> bool {
    pairing::pair_check(&pairs_flat, num_pairs, is_morton)
}

#[pyfunction]
fn cantor_rank<'py>(
    py: Python<'py>,
    pairs: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let shape = pairs.shape();
    if shape[1] != 2 {
        return Err(PyValueError::new_err("pairs must have shape (m, 2)"));
    }
    let m = shape[0];
    let slice = pairs.as_slice()?;
    let mut out = vec![0u64; m];
    py.allow_threads(|| pairing::cantor_rank_into(slice, m, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn cantor_unrank<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let slice = ranks.as_slice()?;
    let m = slice.len();
    let mut out = vec![0i64; m * 2];
    py.allow_threads(|| pairing::cantor_unrank_into(slice, &mut out))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, out).reshape([m, 2])
}

#[pyfunction]
fn szudzik_rank<'py>(
    py: Python<'py>,
    pairs: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let shape = pairs.shape();
    if shape[1] != 2 {
        return Err(PyValueError::new_err("pairs must have shape (m, 2)"));
    }
    let m = shape[0];
    let slice = pairs.as_slice()?;
    let mut out = vec![0u64; m];
    py.allow_threads(|| pairing::szudzik_rank_into(slice, m, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn szudzik_unrank<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let slice = ranks.as_slice()?;
    let m = slice.len();
    let mut out = vec![0i64; m * 2];
    py.allow_threads(|| pairing::szudzik_unrank_into(slice, &mut out))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, out).reshape([m, 2])
}

#[pyfunction]
fn rosenberg_strong_rank<'py>(
    py: Python<'py>,
    pairs: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let shape = pairs.shape();
    if shape[1] != 2 {
        return Err(PyValueError::new_err("pairs must have shape (m, 2)"));
    }
    let m = shape[0];
    let slice = pairs.as_slice()?;
    let mut out = vec![0u64; m];
    py.allow_threads(|| pairing::rosenberg_strong_rank_into(slice, m, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn rosenberg_strong_unrank<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let slice = ranks.as_slice()?;
    let m = slice.len();
    let mut out = vec![0i64; m * 2];
    py.allow_threads(|| pairing::rosenberg_strong_unrank_into(slice, &mut out))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, out).reshape([m, 2])
}

#[pyfunction]
fn morton_rank<'py>(
    py: Python<'py>,
    pairs: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let shape = pairs.shape();
    if shape[1] != 2 {
        return Err(PyValueError::new_err("pairs must have shape (m, 2)"));
    }
    let m = shape[0];
    let slice = pairs.as_slice()?;
    let mut out = vec![0u64; m];
    py.allow_threads(|| pairing::morton_rank_into(slice, m, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn morton_unrank<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let slice = ranks.as_slice()?;
    let m = slice.len();
    let mut out = vec![0i64; m * 2];
    py.allow_threads(|| pairing::morton_unrank_into(slice, &mut out))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, out).reshape([m, 2])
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
    product::product_check(&tuples_flat, m, &dims)
}

#[pyfunction]
#[pyo3(signature = (dims, is_colex=false))]
fn products<'py>(
    py: Python<'py>,
    dims: Vec<i64>,
    is_colex: bool,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let k = dims.len();
    let total = product::product_count(&dims).map_err(to_py_err)? as usize;
    let mut flat = vec![0i64; total * k];
    py.allow_threads(|| product::products_into(&dims, is_colex, &mut flat))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, flat).reshape([total, k])
}

#[pyfunction]
fn product_rank_lex<'py>(
    py: Python<'py>,
    tuples: PyReadonlyArray2<'py, i64>,
    dims: Vec<i64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let shape = tuples.shape();
    let m = shape[0];
    let slice = tuples.as_slice()?;
    let mut out = vec![0u64; m];
    py.allow_threads(|| product::product_rank_lex_into(slice, m, &dims, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn product_rank_colex<'py>(
    py: Python<'py>,
    tuples: PyReadonlyArray2<'py, i64>,
    dims: Vec<i64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let shape = tuples.shape();
    let m = shape[0];
    let slice = tuples.as_slice()?;
    let mut out = vec![0u64; m];
    py.allow_threads(|| product::product_rank_colex_into(slice, m, &dims, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn product_unrank_lex<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    dims: Vec<i64>,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let slice = ranks.as_slice()?;
    let m = slice.len();
    let k = dims.len();
    let mut out = vec![0i64; m * k];
    py.allow_threads(|| product::product_unrank_lex_into(slice, &dims, &mut out))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, out).reshape([m, k])
}

#[pyfunction]
fn product_unrank_colex<'py>(
    py: Python<'py>,
    ranks: PyReadonlyArray1<'py, u64>,
    dims: Vec<i64>,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let slice = ranks.as_slice()?;
    let m = slice.len();
    let k = dims.len();
    let mut out = vec![0i64; m * k];
    py.allow_threads(|| product::product_unrank_colex_into(slice, &dims, &mut out))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, out).reshape([m, k])
}

#[pyfunction]
#[pyo3(signature = (t, dims, rank, is_colex=false))]
fn product_successor<'py>(
    py: Python<'py>,
    t: Vec<i64>,
    dims: Vec<i64>,
    rank: i64,
    is_colex: bool,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    let (next, next_rank) =
        product::product_successor(&t, &dims, rank, is_colex).map_err(to_py_err)?;
    Ok((PyArray1::from_vec(py, next), next_rank))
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
    if n < 0 || k < 1 {
        return false;
    }
    composition::comp_check(&a, n as usize, k as usize)
}

#[pyfunction]
#[pyo3(signature = (n, k, is_lex=true))]
fn comps<'py>(
    py: Python<'py>,
    n: usize,
    k: usize,
    is_lex: bool,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let total = composition::comp_count(n, k).map_err(to_py_err)? as usize;
    let mut flat = vec![0i64; total * k];
    py.allow_threads(|| composition::comps_into(n, k, is_lex, &mut flat))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, flat).reshape([total, k])
}

#[pyfunction]
#[pyo3(signature = (comps, n, is_lex=true))]
fn comp_rank<'py>(
    py: Python<'py>,
    comps: PyReadonlyArray2<'py, i64>,
    n: usize,
    is_lex: bool,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let shape = comps.shape();
    let (m, k) = (shape[0], shape[1]);
    let slice = comps.as_slice()?;
    let mut out = vec![0u64; m];
    py.allow_threads(|| composition::comp_rank_into(slice, m, n, k, is_lex, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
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
    let slice = ranks.as_slice()?;
    let m = slice.len();
    let mut out = vec![0i64; m * k];
    py.allow_threads(|| composition::comp_unrank_into(slice, n, k, is_lex, &mut out))
        .map_err(to_py_err)?;
    PyArray1::from_vec(py, out).reshape([m, k])
}

#[pyfunction]
fn comp_lex_successor<'py>(
    py: Python<'py>,
    a: Vec<i64>,
    n: usize,
    k: usize,
    rank: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, u64)> {
    let (next, next_rank) = composition::comp_lex_successor(&a, n, k, rank).map_err(to_py_err)?;
    Ok((PyArray1::from_vec(py, next), next_rank))
}

// ============================================================================
// Hashing, Primality, LCGs, & Minimal Perfect Hash Functions (MPHF)
// ============================================================================

#[pyfunction]
fn is_prime_1d<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let slice = values.as_slice()?;
    let mut out = vec![false; slice.len()];
    py.allow_threads(|| hashing::is_prime_into(slice, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn next_prime(m: i64) -> PyResult<u64> {
    let start = if m <= 2 { 2u64 } else { m as u64 };
    hashing::next_prime(start).map_err(to_py_err)
}

#[pyfunction]
fn primes_above<'py>(py: Python<'py>, m: i64, count: usize) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let start = if m <= 2 { 2u64 } else { m as u64 };
    let primes = py
        .allow_threads(|| hashing::primes_above(start, count))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, primes))
}

#[pyfunction]
fn int_hash_1d<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, u64>,
    method: &str,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let scheme = hashing::IntHashMethod::parse(method).map_err(to_py_err)?;
    let slice = values.as_slice()?;
    let mut out = vec![0u64; slice.len()];
    py.allow_threads(|| hashing::int_hash_into(slice, scheme, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn int_unhash_1d<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'py, u64>,
    method: &str,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let scheme = hashing::IntHashMethod::parse(method).map_err(to_py_err)?;
    let slice = values.as_slice()?;
    let mut out = vec![0u64; slice.len()];
    py.allow_threads(|| hashing::int_unhash_into(slice, scheme, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn lcg_hash_1d<'py>(
    py: Python<'py>,
    keys: PyReadonlyArray1<'py, u64>,
    a: u64,
    b: u64,
    p: u64,
    m: u64,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let params = hashing::LcgHashParams::new(a, b, p, m).map_err(to_py_err)?;
    let slice = keys.as_slice()?;
    let mut out = vec![0u64; slice.len()];
    py.allow_threads(|| hashing::lcg_hash_into(slice, params, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn hash_tuples_2d<'py>(
    py: Python<'py>,
    tuples: PyReadonlyArray2<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let shape = tuples.shape();
    let (m, k) = (shape[0], shape[1]);
    let slice = tuples.as_slice()?;
    let mut out = vec![0u64; m];
    py.allow_threads(|| hashing::hash_tuples_into(slice, m, k, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn hash_strings_1d<'py>(
    py: Python<'py>,
    strings: Vec<String>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let out: Vec<u64> = py.allow_threads(|| {
        strings
            .iter()
            .map(|s| hashing::hash_bytes_scalar(s.as_bytes()))
            .collect()
    });
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
fn hull_dobell_params(m: u64, seed: u64) -> PyResult<(u64, u64)> {
    hashing::hull_dobell_params(m, seed).map_err(to_py_err)
}

#[pyfunction]
fn lcg_sequence<'py>(
    py: Python<'py>,
    m: u64,
    a: u64,
    c: u64,
    x0: u64,
    count: usize,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let mut out = vec![0u64; count];
    py.allow_threads(|| hashing::lcg_sequence_into(m, a, c, x0, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

type LcgTuple = (u64, u64, u64, u64);
type MphfBuildOutput<'py> = (
    Bound<'py, PyArray1<u64>>,
    Vec<LcgTuple>,
    usize,
    usize,
    String,
);

#[pyfunction]
#[pyo3(signature = (keys, arity=2, gamma=0.0, n_tries=100, seed=42))]
fn mphf_build<'py>(
    py: Python<'py>,
    keys: PyReadonlyArray1<'py, u64>,
    arity: usize,
    gamma: f64,
    n_tries: usize,
    seed: u64,
) -> PyResult<MphfBuildOutput<'py>> {
    let slice = keys.as_slice()?;
    let mphf = py
        .allow_threads(|| hashing::Mphf::build(slice, arity, gamma, n_tries, seed))
        .map_err(to_py_err)?;
    let expr = mphf.expression();
    let hashes: Vec<(u64, u64, u64, u64)> =
        mphf.hashes.iter().map(|h| (h.a, h.b, h.p, h.m)).collect();
    let table_arr = PyArray1::from_vec(py, mphf.table);
    Ok((table_arr, hashes, mphf.table_size, mphf.attempts, expr))
}

#[pyfunction]
fn mphf_eval_1d<'py>(
    py: Python<'py>,
    keys: PyReadonlyArray1<'py, u64>,
    table: PyReadonlyArray1<'py, u64>,
    hashes: Vec<(u64, u64, u64, u64)>,
    n_keys: usize,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let k_slice = keys.as_slice()?;
    let t_slice = table.as_slice()?;
    let mut lcg_vec = Vec::with_capacity(hashes.len());
    for (a, b, p, m) in hashes {
        lcg_vec.push(hashing::LcgHashParams::new(a, b, p, m).map_err(to_py_err)?);
    }
    let mut out = vec![0u64; k_slice.len()];
    py.allow_threads(|| hashing::mphf_eval_raw_into(k_slice, t_slice, &lcg_vec, n_keys, &mut out))
        .map_err(to_py_err)?;
    Ok(PyArray1::from_vec(py, out))
}

// ============================================================================
// Dynamic Connectivity (DisjointSet, RandomizedCutset, EulerTourTree, DynamicGraph)
// ============================================================================

#[pyclass(name = "PyDisjointSet")]
struct PyDisjointSet {
    inner: connectivity::DisjointSet,
}

#[pymethods]
impl PyDisjointSet {
    #[new]
    fn new(n: usize) -> Self {
        Self {
            inner: connectivity::DisjointSet::new(n),
        }
    }

    fn num_vertices(&self) -> usize {
        self.inner.len()
    }

    fn num_components(&self) -> usize {
        self.inner.num_components()
    }

    fn find(&self, u: usize) -> PyResult<usize> {
        self.inner.find(u).map_err(to_py_err)
    }

    fn connected(&self, u: usize, v: usize) -> PyResult<bool> {
        self.inner.connected(u, v).map_err(to_py_err)
    }

    fn component_size(&self, u: usize) -> PyResult<usize> {
        self.inner.component_size(u).map_err(to_py_err)
    }

    fn union(&mut self, u: usize, v: usize) -> PyResult<bool> {
        self.inner.union(u, v).map_err(to_py_err)
    }

    fn union_batch(&mut self, edges: PyReadonlyArray2<'_, i64>) -> PyResult<usize> {
        let shape = edges.shape();
        if shape[1] != 2 {
            return Err(PyValueError::new_err("edges must have shape (m, 2)"));
        }
        let slice = edges.as_slice()?;
        let mut merged = 0usize;
        for &[u, v] in slice.as_chunks::<2>().0 {
            if u < 0 || v < 0 {
                return Err(PyValueError::new_err("vertex indices must be non-negative"));
            }
            if self
                .inner
                .union(u as usize, v as usize)
                .map_err(to_py_err)?
            {
                merged += 1;
            }
        }
        Ok(merged)
    }

    fn connected_batch<'py>(
        &self,
        py: Python<'py>,
        pairs: PyReadonlyArray2<'py, i64>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let shape = pairs.shape();
        if shape[1] != 2 {
            return Err(PyValueError::new_err("pairs must have shape (m, 2)"));
        }
        let slice = pairs.as_slice()?;
        let mut out = Vec::with_capacity(shape[0]);
        for &[u, v] in slice.as_chunks::<2>().0 {
            if u < 0 || v < 0 {
                return Err(PyValueError::new_err("vertex indices must be non-negative"));
            }
            let c = self
                .inner
                .connected(u as usize, v as usize)
                .map_err(to_py_err)?;
            out.push(c);
        }
        Ok(PyArray1::from_vec(py, out))
    }

    fn snapshot(&self) -> usize {
        self.inner.snapshot()
    }

    fn rollback(&mut self, snapshot: usize) -> PyResult<()> {
        self.inner.rollback(snapshot).map_err(to_py_err)
    }

    fn component_labels<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u64>> {
        let labels: Vec<u64> = self
            .inner
            .component_labels()
            .into_iter()
            .map(|x| x as u64)
            .collect();
        PyArray1::from_vec(py, labels)
    }
}

#[pyclass(name = "PyRandomizedCutset")]
struct PyRandomizedCutset {
    inner: connectivity::RandomizedCutset,
}

#[pymethods]
impl PyRandomizedCutset {
    #[new]
    #[pyo3(signature = (n, num_trials=8, seed=42))]
    fn new(n: usize, num_trials: usize, seed: u64) -> PyResult<Self> {
        let inner = connectivity::RandomizedCutset::new(n, num_trials, seed).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn num_vertices(&self) -> usize {
        self.inner.num_vertices()
    }

    fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }

    fn num_levels(&self) -> usize {
        self.inner.num_levels()
    }

    fn num_trials(&self) -> usize {
        self.inner.num_trials()
    }

    fn insert_edge(&mut self, u: usize, v: usize) -> PyResult<bool> {
        self.inner.insert_edge(u, v).map_err(to_py_err)
    }

    fn delete_edge(&mut self, u: usize, v: usize) -> PyResult<bool> {
        self.inner.delete_edge(u, v).map_err(to_py_err)
    }

    fn toggle_edge(&mut self, u: usize, v: usize) -> PyResult<bool> {
        self.inner.toggle_edge(u, v).map_err(to_py_err)
    }

    fn sample_cut_edge(&self, subset: Vec<usize>) -> PyResult<Option<(usize, usize)>> {
        self.inner.sample_cut_edge(&subset).map_err(to_py_err)
    }
}

#[pyclass(name = "PyEulerTourTree")]
struct PyEulerTourTree {
    inner: connectivity::EulerTourTree,
}

#[pymethods]
impl PyEulerTourTree {
    #[new]
    #[pyo3(signature = (n, num_trials=4, seed=42))]
    fn new(n: usize, num_trials: usize, seed: u64) -> Self {
        Self {
            inner: connectivity::EulerTourTree::new(n, num_trials, seed),
        }
    }

    fn num_vertices(&self) -> usize {
        self.inner.num_vertices()
    }

    fn num_components(&self) -> usize {
        self.inner.num_components()
    }

    fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }

    fn has_edge(&self, u: usize, v: usize) -> bool {
        self.inner.has_edge(u, v)
    }

    fn connected(&self, u: usize, v: usize) -> PyResult<bool> {
        self.inner.connected(u, v).map_err(to_py_err)
    }

    fn component_size(&self, u: usize) -> PyResult<usize> {
        self.inner.component_size(u).map_err(to_py_err)
    }

    fn reroot(&mut self, u: usize) -> PyResult<()> {
        self.inner.reroot(u).map(|_| ()).map_err(to_py_err)
    }

    fn link(&mut self, u: usize, v: usize) -> PyResult<bool> {
        self.inner.link(u, v).map_err(to_py_err)
    }

    fn cut(&mut self, u: usize, v: usize) -> PyResult<bool> {
        self.inner.cut(u, v).map_err(to_py_err)
    }

    fn component_vertices<'py>(
        &self,
        py: Python<'py>,
        u: usize,
    ) -> PyResult<Bound<'py, PyArray1<u64>>> {
        let verts = self.inner.component_vertices(u).map_err(to_py_err)?;
        let out: Vec<u64> = verts.into_iter().map(|v| v as u64).collect();
        Ok(PyArray1::from_vec(py, out))
    }
}

#[pyclass(name = "PyDynamicGraph")]
struct PyDynamicGraph {
    inner: connectivity::DynamicGraph,
}

#[pymethods]
impl PyDynamicGraph {
    #[new]
    #[pyo3(signature = (n, mode="las_vegas", num_trials=8, seed=42))]
    fn new(n: usize, mode: &str, num_trials: usize, seed: u64) -> PyResult<Self> {
        let parsed = connectivity::DynamicMode::parse(mode).map_err(to_py_err)?;
        let inner =
            connectivity::DynamicGraph::new(n, parsed, num_trials, seed).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn num_vertices(&self) -> usize {
        self.inner.num_vertices()
    }

    fn num_components(&self) -> usize {
        self.inner.num_components()
    }

    fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }

    fn has_edge(&self, u: usize, v: usize) -> bool {
        self.inner.has_edge(u, v)
    }

    fn is_tree_edge(&self, u: usize, v: usize) -> bool {
        self.inner.is_tree_edge(u, v)
    }

    fn connected(&self, u: usize, v: usize) -> PyResult<bool> {
        self.inner.connected(u, v).map_err(to_py_err)
    }

    fn component_size(&self, u: usize) -> PyResult<usize> {
        self.inner.component_size(u).map_err(to_py_err)
    }

    fn insert_edge(&mut self, u: usize, v: usize) -> PyResult<bool> {
        self.inner.insert_edge(u, v).map_err(to_py_err)
    }

    fn delete_edge(&mut self, u: usize, v: usize) -> PyResult<bool> {
        self.inner.delete_edge(u, v).map_err(to_py_err)
    }

    fn insert_batch(&mut self, edges: PyReadonlyArray2<'_, i64>) -> PyResult<usize> {
        let shape = edges.shape();
        if shape[1] != 2 {
            return Err(PyValueError::new_err("edges must have shape (m, 2)"));
        }
        let slice = edges.as_slice()?;
        let mut added = 0usize;
        for &[u, v] in slice.as_chunks::<2>().0 {
            if u < 0 || v < 0 {
                return Err(PyValueError::new_err("vertex indices must be non-negative"));
            }
            if self
                .inner
                .insert_edge(u as usize, v as usize)
                .map_err(to_py_err)?
            {
                added += 1;
            }
        }
        Ok(added)
    }

    fn delete_batch(&mut self, edges: PyReadonlyArray2<'_, i64>) -> PyResult<usize> {
        let shape = edges.shape();
        if shape[1] != 2 {
            return Err(PyValueError::new_err("edges must have shape (m, 2)"));
        }
        let slice = edges.as_slice()?;
        let mut removed = 0usize;
        for &[u, v] in slice.as_chunks::<2>().0 {
            if u < 0 || v < 0 {
                return Err(PyValueError::new_err("vertex indices must be non-negative"));
            }
            if self
                .inner
                .delete_edge(u as usize, v as usize)
                .map_err(to_py_err)?
            {
                removed += 1;
            }
        }
        Ok(removed)
    }

    fn connected_batch<'py>(
        &self,
        py: Python<'py>,
        pairs: PyReadonlyArray2<'py, i64>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let shape = pairs.shape();
        if shape[1] != 2 {
            return Err(PyValueError::new_err("pairs must have shape (m, 2)"));
        }
        let slice = pairs.as_slice()?;
        let mut out = Vec::with_capacity(shape[0]);
        for &[u, v] in slice.as_chunks::<2>().0 {
            if u < 0 || v < 0 {
                return Err(PyValueError::new_err("vertex indices must be non-negative"));
            }
            let c = self
                .inner
                .connected(u as usize, v as usize)
                .map_err(to_py_err)?;
            out.push(c);
        }
        Ok(PyArray1::from_vec(py, out))
    }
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
    m.add_function(wrap_pyfunction!(comb_rank_lex, m)?)?;
    m.add_function(wrap_pyfunction!(comb_unrank_colex, m)?)?;
    m.add_function(wrap_pyfunction!(comb_unrank_lex, m)?)?;
    m.add_function(wrap_pyfunction!(comb_lex_successor, m)?)?;
    m.add_function(wrap_pyfunction!(comb_boundary_ranks, m)?)?;
    m.add_function(wrap_pyfunction!(multiset_count, m)?)?;
    m.add_function(wrap_pyfunction!(multiset_check, m)?)?;
    m.add_function(wrap_pyfunction!(multiset_rank, m)?)?;
    m.add_function(wrap_pyfunction!(multiset_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(multiset_lex_successor, m)?)?;

    // Gray code
    m.add_function(wrap_pyfunction!(gray_code_check, m)?)?;
    m.add_function(wrap_pyfunction!(gray_code_count, m)?)?;
    m.add_function(wrap_pyfunction!(gray_code_rank, m)?)?;
    m.add_function(wrap_pyfunction!(gray_code_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(gray_code_successor, m)?)?;

    // Permutations & arrangements
    m.add_function(wrap_pyfunction!(perm_check, m)?)?;
    m.add_function(wrap_pyfunction!(perm_count, m)?)?;
    m.add_function(wrap_pyfunction!(perm_inv, m)?)?;
    m.add_function(wrap_pyfunction!(perm_lex_rank, m)?)?;
    m.add_function(wrap_pyfunction!(perm_lex_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(perm_lex_successor, m)?)?;
    m.add_function(wrap_pyfunction!(arrangement_count, m)?)?;
    m.add_function(wrap_pyfunction!(arrangement_check, m)?)?;
    m.add_function(wrap_pyfunction!(arrangement_rank_lex, m)?)?;
    m.add_function(wrap_pyfunction!(arrangement_unrank_lex, m)?)?;
    m.add_function(wrap_pyfunction!(arrangement_lex_successor, m)?)?;

    // Partitions
    m.add_function(wrap_pyfunction!(npart_table, m)?)?;
    m.add_function(wrap_pyfunction!(npart_count, m)?)?;
    m.add_function(wrap_pyfunction!(npart_rsf_check, m)?)?;
    m.add_function(wrap_pyfunction!(npart_rsf_lex_rank, m)?)?;
    m.add_function(wrap_pyfunction!(npart_rsf_lex_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(npart_rsf_lex_successor, m)?)?;

    // Trees & Prüfer
    m.add_function(wrap_pyfunction!(pruefer_check, m)?)?;
    m.add_function(wrap_pyfunction!(pruefer_enum, m)?)?;
    m.add_function(wrap_pyfunction!(pruefer_rank, m)?)?;
    m.add_function(wrap_pyfunction!(pruefer_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(pruefer_successor, m)?)?;
    m.add_function(wrap_pyfunction!(pruefer_to_tree, m)?)?;
    m.add_function(wrap_pyfunction!(tree_to_pruefer, m)?)?;
    m.add_function(wrap_pyfunction!(tree_check, m)?)?;
    m.add_function(wrap_pyfunction!(tree_enum, m)?)?;

    // Balanced sequences
    m.add_function(wrap_pyfunction!(mountain, m)?)?;
    m.add_function(wrap_pyfunction!(bal_seq_check, m)?)?;
    m.add_function(wrap_pyfunction!(bal_seq_enum, m)?)?;
    m.add_function(wrap_pyfunction!(bal_seq_rank, m)?)?;
    m.add_function(wrap_pyfunction!(bal_seq_unrank, m)?)?;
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

    // Cartesian Products
    m.add_function(wrap_pyfunction!(product_count, m)?)?;
    m.add_function(wrap_pyfunction!(product_check, m)?)?;
    m.add_function(wrap_pyfunction!(products, m)?)?;
    m.add_function(wrap_pyfunction!(product_rank_lex, m)?)?;
    m.add_function(wrap_pyfunction!(product_rank_colex, m)?)?;
    m.add_function(wrap_pyfunction!(product_unrank_lex, m)?)?;
    m.add_function(wrap_pyfunction!(product_unrank_colex, m)?)?;
    m.add_function(wrap_pyfunction!(product_successor, m)?)?;

    // Integer Compositions
    m.add_function(wrap_pyfunction!(comp_count, m)?)?;
    m.add_function(wrap_pyfunction!(comp_check, m)?)?;
    m.add_function(wrap_pyfunction!(comps, m)?)?;
    m.add_function(wrap_pyfunction!(comp_rank, m)?)?;
    m.add_function(wrap_pyfunction!(comp_unrank, m)?)?;
    m.add_function(wrap_pyfunction!(comp_lex_successor, m)?)?;

    // Hashing, Primality, LCGs, & Minimal Perfect Hash Functions
    m.add_function(wrap_pyfunction!(is_prime_1d, m)?)?;
    m.add_function(wrap_pyfunction!(next_prime, m)?)?;
    m.add_function(wrap_pyfunction!(primes_above, m)?)?;
    m.add_function(wrap_pyfunction!(int_hash_1d, m)?)?;
    m.add_function(wrap_pyfunction!(int_unhash_1d, m)?)?;
    m.add_function(wrap_pyfunction!(lcg_hash_1d, m)?)?;
    m.add_function(wrap_pyfunction!(hash_tuples_2d, m)?)?;
    m.add_function(wrap_pyfunction!(hash_strings_1d, m)?)?;
    m.add_function(wrap_pyfunction!(hull_dobell_params, m)?)?;
    m.add_function(wrap_pyfunction!(lcg_sequence, m)?)?;
    m.add_function(wrap_pyfunction!(mphf_build, m)?)?;
    m.add_function(wrap_pyfunction!(mphf_eval_1d, m)?)?;

    // Dynamic Connectivity
    m.add_class::<PyDisjointSet>()?;
    m.add_class::<PyRandomizedCutset>()?;
    m.add_class::<PyEulerTourTree>()?;
    m.add_class::<PyDynamicGraph>()?;

    Ok(())
}
