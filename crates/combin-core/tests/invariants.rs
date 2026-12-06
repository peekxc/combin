use std::time::Instant;

use combin_core::balseq::*;
use combin_core::combinations::*;
use combin_core::composition::*;
use combin_core::pairing::*;
use combin_core::partition::*;
use combin_core::permutations::*;
use combin_core::product::*;
use combin_core::special::*;
use combin_core::subsets::*;
use combin_core::tree::*;
use ndarray::Array1;

#[test]
fn test_binom_vs_num_integer_and_bench() {
    for n in -2..=67i64 {
        for k in -2..=69i64 {
            assert_eq!(
                binom_checked(n, k).unwrap(),
                binom_num_integer(n, k).unwrap(),
                "mismatch at ({n}, {k})"
            );
            assert_eq!(binom_u64(n, k), binom_num_integer(n, k).unwrap());
        }
    }

    // Quick micro-benchmark comparing table+u128 vs num_integer::binomial
    let iters = 200;
    let t0 = Instant::now();
    let mut s1 = 0u64;
    for _ in 0..iters {
        for n in 0..=67i64 {
            for k in 0..=n {
                s1 = s1.wrapping_add(binom_u64(n, k));
            }
        }
    }
    let dt_fast = t0.elapsed();

    let t1 = Instant::now();
    let mut s2 = 0u64;
    for _ in 0..iters {
        for n in 0..=67i64 {
            for k in 0..=n {
                s2 = s2.wrapping_add(binom_num_integer(n, k).unwrap());
            }
        }
    }
    let dt_num = t1.elapsed();
    assert_eq!(s1, s2);
    eprintln!(
        "binom benchmark ({iters} full 68x68 grids): combin_core={:?}, num_integer={:?}",
        dt_fast, dt_num
    );
}

#[test]
fn test_combinations_lex_colex_and_gray_bijection() {
    let (n, k) = (10usize, 3usize);
    let total = binom_checked(n as i64, k as i64).unwrap() as usize;
    let all_combs = combs(n, k, false).unwrap();

    // Lex rank & unrank round-trip + successor
    let all_ranks = Array1::from_iter(0..total as u64);
    let lex_ranks = comb_rank_lex(all_combs.view(), n, None, true).unwrap();
    assert_eq!(lex_ranks, all_ranks);
    let unranked_lex = comb_unrank_lex(lex_ranks.view(), n, k).unwrap();
    assert_eq!(unranked_lex, all_combs);

    // Colex rank & unrank round-trip
    let unranked_colex = comb_unrank_colex(all_ranks.view(), k);
    let colex_ranks = comb_rank_colex(unranked_colex.view(), true);
    assert_eq!(colex_ranks, all_ranks);

    // Revolving-door Gray rank & unrank round-trip + single-swap invariant
    let unranked_gray = comb_unrank_gray(all_ranks.view(), k);
    let gray_ranks = comb_rank_gray(unranked_gray.view(), true);
    assert_eq!(gray_ranks, all_ranks);
    for r in 0..(total - 1) {
        let a = unranked_gray.row(r);
        let b = unranked_gray.row(r + 1);
        let shared = a.iter().filter(|x| b.iter().any(|y| y == *x)).count();
        assert_eq!(
            shared,
            k - 1,
            "revolving-door must swap exactly one element"
        );
    }

    // Successor traversal (lex & gray)
    let mut c = Array1::<i64>::zeros(k);
    let mut r = -1i64;
    for expected_r in 0..total {
        let (next_c, next_r) = comb_lex_successor(c.as_slice().unwrap(), n, k, r).unwrap();
        assert_eq!(next_r, expected_r as u64);
        assert_eq!(next_c.view(), all_combs.row(expected_r));
        c = next_c;
        r = next_r as i64;
    }
    let mut cg = Array1::<i64>::zeros(k);
    let mut rg = -1i64;
    for expected_r in 0..total {
        let (next_c, next_r) = comb_gray_successor(cg.as_slice().unwrap(), n, k, rg).unwrap();
        assert_eq!(next_r, expected_r as u64);
        assert_eq!(next_c.view(), unranked_gray.row(expected_r));
        cg = next_c;
        rg = next_r as i64;
    }
}

#[test]
fn test_permutations_zero_based_invariants() {
    let n = 4usize;
    let total = perm_count(n).unwrap() as usize;
    assert_eq!(total, 24);
    let mut p = Array1::<i64>::zeros(n);
    let mut r = -1i64;
    for expected_r in 0..total {
        let (next_p, next_r) = perm_lex_successor(p.as_slice().unwrap(), r).unwrap();
        assert_eq!(next_r, expected_r as u64);
        let s = next_p.as_slice().unwrap();
        assert!(perm_check(s));
        assert_eq!(perm_lex_rank(s).unwrap(), expected_r as u64);
        let unranked = perm_lex_unrank(expected_r as u64, n).unwrap();
        assert_eq!(next_p, unranked);

        let inv = perm_inv(s).unwrap();
        for i in 0..n {
            assert_eq!(next_p[inv[i] as usize], i as i64);
        }
        p = next_p;
        r = next_r as i64;
    }

    // Steinhaus-Johnson-Trotter Gray order: adjacent permutations differ by one adjacent swap
    let ranks = Array1::from_iter(0..total as u64);
    let gray_perms = perm_unrank_batch(ranks.view(), n, true).unwrap();
    assert_eq!(perm_rank_batch(gray_perms.view(), true).unwrap(), ranks);
    for i in 0..total {
        let a = gray_perms.row(i);
        let b = gray_perms.row((i + 1) % total);
        let diffs: Vec<usize> = (0..n).filter(|&j| a[j] != b[j]).collect();
        assert_eq!(diffs.len(), 2);
        assert_eq!(diffs[1] - diffs[0], 1, "SJT must swap adjacent elements");
        assert_eq!(a[diffs[0]], b[diffs[1]]);
        assert_eq!(a[diffs[1]], b[diffs[0]]);
    }
}

#[test]
fn test_partitions_rsf_invariants() {
    let (n, k) = (8usize, 3usize);
    let total = npart_count(n as i64, k as i64) as usize;
    assert_eq!(total, 5);
    let mut a = Array1::<i64>::zeros(k);
    let mut r = -1i64;
    for expected_r in 0..total {
        let (next_a, next_r) = npart_rsf_lex_successor(a.as_slice().unwrap(), n, k, r).unwrap();
        assert_eq!(next_r, expected_r as u64);
        let s = next_a.as_slice().unwrap();
        assert!(npart_rsf_check(s, n, k));
        let unranked = npart_rsf_lex_unrank(expected_r as i64, n as i64, k as i64).unwrap();
        assert_eq!(next_a, unranked);
        assert_eq!(npart_rsf_lex_rank(s, n, k).unwrap(), expected_r as u64);
        a = next_a;
        r = next_r as i64;
    }
}

#[test]
fn test_trees_and_pruefer_zero_based_invariants() {
    let n = 5usize;
    let total = pruefer_enum(n as i64) as usize;
    assert_eq!(total, 125);
    let mut p = Array1::<i64>::zeros(n - 2);
    let mut r = -1i64;
    for expected_r in 0..total {
        let (next_p, next_r) = pruefer_successor(p.as_slice().unwrap(), r).unwrap();
        assert_eq!(next_r, expected_r as u64);
        let s = next_p.as_slice().unwrap();
        assert!(pruefer_check(s));
        assert_eq!(pruefer_rank(s).unwrap(), expected_r as u64);
        let unranked = pruefer_unrank(expected_r as i64, n as i64)
            .unwrap()
            .unwrap();
        assert_eq!(next_p, unranked);

        let edges = pruefer_to_tree(s).unwrap();
        assert!(tree_check(edges.view()));
        let recovered = tree_to_pruefer(edges.view()).unwrap();
        assert_eq!(recovered, next_p);

        p = next_p;
        r = next_r as i64;
    }
}

#[test]
fn test_balanced_sequences_invariants() {
    let n = 4usize;
    let total = bal_seq_enum(n).unwrap() as usize;
    assert_eq!(total, 14);
    let mut t = Array1::<i64>::zeros(2 * n);
    let mut r = -1i64;
    for expected_r in 0..total {
        let (next_t, next_r) = bal_seq_successor(t.as_slice().unwrap(), n, r).unwrap();
        assert_eq!(next_r, expected_r as u64);
        let s = next_t.as_slice().unwrap();
        assert!(bal_seq_check(s, n));
        assert_eq!(bal_seq_rank(s, n).unwrap(), expected_r as u64);
        let unranked = bal_seq_unrank(expected_r as u64, n).unwrap();
        assert_eq!(next_t, unranked);
        t = next_t;
        r = next_r as i64;
    }
}

#[test]
fn test_pairing_functions_and_morton_bijections() {
    let total = 10_000u64;
    let ranks = Array1::from_iter(0..total);

    // Cantor
    let coords = cantor_unrank(ranks.view());
    assert!(pair_check(coords.view(), false));
    assert_eq!(cantor_rank(coords.view()).unwrap(), ranks);

    // Szudzik (exact [0, 100)^2 -> [0, 10_000) bijection)
    let coords = szudzik_unrank(ranks.view());
    assert!(pair_check(coords.view(), false));
    assert!(coords.iter().all(|&c| (0..100).contains(&c)));
    assert_eq!(szudzik_rank(coords.view()).unwrap(), ranks);

    // Rosenberg-Strong (continuous shell)
    let coords = rosenberg_strong_unrank(ranks.view());
    assert!(pair_check(coords.view(), false));
    assert!(coords.iter().all(|&c| (0..100).contains(&c)));
    assert_eq!(rosenberg_strong_rank(coords.view()).unwrap(), ranks);
    for i in 0..(coords.nrows() - 1) {
        let (x0, y0) = (coords[[i, 0]], coords[[i, 1]]);
        let (x1, y1) = (coords[[i + 1, 0]], coords[[i + 1, 1]]);
        if x0.max(y0) == x1.max(y1) {
            assert_eq!((x0 - x1).abs() + (y0 - y1).abs(), 1);
        }
    }

    // 2D Morton / Z-order curve (including boundary u32::MAX)
    let coords = morton_unrank(ranks.view());
    assert!(pair_check(coords.view(), true));
    assert_eq!(morton_rank(coords.view()).unwrap(), ranks);

    let max32 = u32::MAX as i64;
    let z_max = morton_rank_scalar(max32, max32).unwrap();
    assert_eq!(z_max, u64::MAX);
    assert_eq!(morton_unrank_scalar(z_max), (max32, max32));
}

#[test]
fn test_cartesian_product_mixed_radix_invariants() {
    let dims = [3i64, 4, 2];
    let k = dims.len();
    let total = product_count(&dims).unwrap() as usize;
    assert_eq!(total, 24);
    let expected_ranks = Array1::from_iter(0..total as u64);

    for order in [ProductOrder::Lex, ProductOrder::Colex, ProductOrder::Gray] {
        let all_tuples = products(&dims, order).unwrap();
        assert!(product_check(all_tuples.view(), &dims));

        let ranks = product_rank(all_tuples.view(), &dims, order).unwrap();
        assert_eq!(ranks, expected_ranks);

        let unranked = product_unrank(ranks.view(), &dims, order).unwrap();
        assert_eq!(unranked, all_tuples);

        if order == ProductOrder::Gray {
            for i in 0..(total - 1) {
                let l1: i64 = all_tuples
                    .row(i)
                    .iter()
                    .zip(all_tuples.row(i + 1).iter())
                    .map(|(a, b)| (a - b).abs())
                    .sum();
                assert_eq!(l1, 1, "mixed-radix Gray must have L1 step 1");
            }
        }

        let mut curr = Array1::<i64>::zeros(k);
        let mut r = -1i64;
        for expected_r in 0..total {
            let (next_t, next_r) =
                product_successor(curr.as_slice().unwrap(), &dims, r, order).unwrap();
            assert_eq!(next_r, expected_r as u64);
            assert_eq!(next_t.view(), all_tuples.row(expected_r));
            curr = next_t;
            r = next_r as i64;
        }
    }

    // Verify binary product Gray order equals r ^ (r >> 1) (BRGC)
    let bin_dims = [2i64; 5];
    let bin_gray = products(&bin_dims, ProductOrder::Gray).unwrap();
    for r in 0..32u64 {
        let expected_bits = r ^ (r >> 1);
        for bit in 0..5 {
            assert_eq!(
                bin_gray[[r as usize, bit]],
                ((expected_bits >> (4 - bit)) & 1) as i64
            );
        }
    }
}

#[test]
fn test_simplicial_boundary_and_multisets_invariants() {
    let (n, k) = (7usize, 4usize);
    let total = binom_checked(n as i64, k as i64).unwrap() as usize;
    let ranks = Array1::from_iter(0..total as u64);

    // Verify boundary face ranks against explicit vertex deletion + ranking in both lex and colex
    for is_lex in [false, true] {
        let faces_out = comb_boundary_ranks(ranks.view(), n, k, is_lex).unwrap();
        let simplices = if is_lex {
            comb_unrank_lex(ranks.view(), n, k).unwrap()
        } else {
            comb_unrank_colex(ranks.view(), k)
        };
        let face_total = binom_checked(n as i64, (k - 1) as i64).unwrap();
        for (r_idx, simplex) in simplices.rows().into_iter().enumerate() {
            for del_idx in 0..k {
                let face: Vec<i64> = simplex
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &v)| (i != del_idx).then_some(v))
                    .collect();
                let expected_face_rank = if is_lex {
                    comb_rank_lex_scalar(&face, n, face_total, true)
                } else {
                    comb_rank_colex_scalar(&face, true)
                };
                assert_eq!(faces_out[[r_idx, del_idx]], expected_face_rank);
            }
        }
    }

    // Multisets (combinations with replacement)
    let m_total = multiset_count(n, k).unwrap() as usize;
    let m_ranks = Array1::from_iter(0..m_total as u64);
    for is_lex in [false, true] {
        let multisets = multiset_unrank(m_ranks.view(), n, k, is_lex).unwrap();
        for row in multisets.rows() {
            assert!(multiset_check(row.as_slice().unwrap(), n));
        }
        let rec = multiset_rank(multisets.view(), n, is_lex, true).unwrap();
        assert_eq!(rec, m_ranks);
    }
}

#[test]
fn test_arrangements_and_compositions_invariants() {
    // k-Arrangements
    let (n, k) = (5usize, 3usize);
    let total_arr = arrangement_count(n, k).unwrap() as usize;
    assert_eq!(total_arr, 60);
    let arr_ranks = Array1::from_iter(0..total_arr as u64);
    let arrs = arrangement_unrank_lex(arr_ranks.view(), n, k).unwrap();
    let rec_arr = arrangement_rank_lex(arrs.view(), n).unwrap();
    assert_eq!(rec_arr, arr_ranks);

    // Weak compositions of n=6 into k=3 parts
    let (cn, ck) = (6usize, 3usize);
    let total_comp = comp_count(cn, ck).unwrap() as usize;
    assert_eq!(total_comp, 28);
    let comp_ranks = Array1::from_iter(0..total_comp as u64);
    for is_lex in [true, false] {
        let cs = comp_unrank(comp_ranks.view(), cn, ck, is_lex).unwrap();
        for row in cs.rows() {
            assert!(comp_check(row.as_slice().unwrap(), cn, ck));
        }
        let rec_comp = comp_rank(cs.view(), cn, is_lex).unwrap();
        assert_eq!(rec_comp, comp_ranks);
    }
    let mut curr = Array1::<i64>::zeros(ck);
    let mut r = -1i64;
    let lex_comps = comps(cn, ck, true).unwrap();
    for expected_r in 0..total_comp {
        let (next_c, next_r) = comp_lex_successor(curr.as_slice().unwrap(), cn, ck, r).unwrap();
        assert_eq!(next_r, expected_r as u64);
        assert_eq!(next_c.view(), lex_comps.row(expected_r));
        curr = next_c;
        r = next_r as i64;
    }
}

#[test]
fn test_subsets_and_batch_kernels_invariants() {
    let n = 4usize;
    let total = subset_count(n).unwrap() as usize;
    assert_eq!(total, 16);
    let ranks = Array1::from_iter(0..total as u64);

    for order in [
        SubsetOrder::Lex,
        SubsetOrder::Colex,
        SubsetOrder::Gray,
        SubsetOrder::Size,
    ] {
        let mat = subsets(n, order).unwrap();
        assert_eq!(mat.dim(), (total, n));
        assert!(subset_check(mat.view()));
        assert_eq!(subset_rank(mat.view(), order).unwrap(), ranks);
        assert_eq!(subset_unrank(ranks.view(), n, order).unwrap(), mat);

        let mut curr = Array1::<i64>::zeros(n);
        let mut r = -1i64;
        for expected_r in 0..total {
            let (next_s, next_r) = subset_successor(curr.as_slice().unwrap(), r, order).unwrap();
            assert_eq!(next_r, expected_r as u64);
            assert_eq!(next_s.view(), mat.row(expected_r));
            curr = next_s;
            r = next_r as i64;
        }
    }

    // Verify Size order has non-decreasing cardinalities 0..=n
    let size_mat = subsets(n, SubsetOrder::Size).unwrap();
    let cards: Vec<i64> = size_mat.rows().into_iter().map(|row| row.sum()).collect();
    assert!(cards.windows(2).all(|w| w[0] <= w[1]));
    assert_eq!(cards[0], 0);
    assert_eq!(*cards.last().unwrap(), n as i64);

    // Verify batch kernels for partitions, balanced sequences, Prüfer sequences, perm_inv, pairing
    let parts = nparts(8, 3).unwrap();
    let part_ranks = npart_rsf_lex_rank_batch(parts.view(), 8, 3).unwrap();
    assert_eq!(part_ranks, Array1::from_iter(0..parts.nrows() as u64));
    assert_eq!(
        npart_rsf_lex_unrank_batch(part_ranks.view(), 8, 3).unwrap(),
        parts
    );

    let bseqs = bal_seqs(4).unwrap();
    let branks = bal_seq_rank_batch(bseqs.view(), 4).unwrap();
    assert_eq!(branks, Array1::from_iter(0..bseqs.nrows() as u64));
    assert_eq!(bal_seq_unrank_batch(branks.view(), 4).unwrap(), bseqs);

    let pseqs = pruefers(4).unwrap();
    let pranks = pruefer_rank_batch(pseqs.view()).unwrap();
    assert_eq!(pranks, Array1::from_iter(0..pseqs.nrows() as u64));
    assert_eq!(
        pruefer_unrank_batch(pranks.view(), 4).unwrap().unwrap(),
        pseqs
    );

    let all_perms = perms(4, false).unwrap();
    let invs = perm_inv_batch(all_perms.view()).unwrap();
    let inv_invs = perm_inv_batch(invs.view()).unwrap();
    assert_eq!(inv_invs, all_perms);

    for method in [
        PairingMethod::Cantor,
        PairingMethod::Szudzik,
        PairingMethod::RosenbergStrong,
        PairingMethod::Morton,
    ] {
        let mut p = Array1::<i64>::zeros(2);
        let mut r = -1i64;
        for expected_r in 0..20u64 {
            let (next_p, next_r) = pair_successor(p.as_slice().unwrap(), r, method).unwrap();
            assert_eq!(next_r, expected_r);
            p = next_p;
            r = next_r as i64;
        }
    }
}
