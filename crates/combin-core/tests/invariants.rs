use std::time::Instant;

use combin_core::balseq::*;
use combin_core::combinations::*;
use combin_core::composition::*;
use combin_core::graycode::*;
use combin_core::pairing::*;
use combin_core::partition::*;
use combin_core::permutations::*;
use combin_core::product::*;
use combin_core::special::*;
use combin_core::tree::*;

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
fn test_combinations_lex_and_colex_bijection() {
    let n = 10usize;
    let k = 3usize;
    let total = binom_checked(n as i64, k as i64).unwrap() as usize;
    let mut all_combs = vec![0i64; total * k];
    combs_into(n, k, &mut all_combs).unwrap();

    // Lex rank & unrank round-trip + successor
    let mut lex_ranks = vec![0u64; total];
    comb_rank_lex_into(&all_combs, total, n, k, None, true, &mut lex_ranks).unwrap();
    for (i, &r) in lex_ranks.iter().enumerate() {
        assert_eq!(r, i as u64);
    }
    let mut unranked_lex = vec![0i64; total * k];
    comb_unrank_lex_into(&lex_ranks, n, k, &mut unranked_lex).unwrap();
    assert_eq!(unranked_lex, all_combs);

    // Colex rank & unrank round-trip
    let all_ranks: Vec<u64> = (0..total as u64).collect();
    let mut unranked_colex = vec![0i64; total * k];
    comb_unrank_colex_into(&all_ranks, k, &mut unranked_colex).unwrap();
    let mut colex_ranks = vec![0u64; total];
    comb_rank_colex_into(&unranked_colex, total, k, true, &mut colex_ranks).unwrap();
    assert_eq!(colex_ranks, all_ranks);

    // Successor traversal
    let mut c = vec![0i64; k];
    let mut r = -1i64;
    for expected_r in 0..total {
        let (next_c, next_r) = comb_lex_successor(&c, n, k, r).unwrap();
        assert_eq!(next_r, expected_r as u64);
        assert_eq!(
            &next_c[..],
            &all_combs[expected_r * k..(expected_r + 1) * k]
        );
        c = next_c;
        r = next_r as i64;
    }
}

#[test]
fn test_gray_code_invariants() {
    let n = 6usize;
    let total = gray_code_count(n).unwrap() as usize;
    let mut t = vec![0i64; n];
    let mut r = -1i64;
    let mut prev: Option<Vec<i64>> = None;
    for expected_r in 0..total {
        let (next_t, next_r) = gray_code_successor(&t, r).unwrap();
        assert_eq!(next_r, expected_r as u64);
        assert!(gray_code_check(&next_t));
        assert_eq!(gray_code_rank(&next_t).unwrap(), expected_r as u64);

        let mut unranked = vec![0i64; n];
        gray_code_unrank_into(expected_r as u64, n, &mut unranked).unwrap();
        assert_eq!(next_t, unranked);

        if let Some(p) = prev {
            let hamming: i64 = p.iter().zip(next_t.iter()).map(|(a, b)| a ^ b).sum();
            assert_eq!(hamming, 1);
        }
        prev = Some(next_t.clone());
        t = next_t;
        r = next_r as i64;
    }
}

#[test]
fn test_permutations_zero_based_invariants() {
    let n = 4usize;
    let total = perm_count(n).unwrap() as usize;
    assert_eq!(total, 24);
    let mut p = vec![0i64; n];
    let mut r = -1i64;
    for expected_r in 0..total {
        let (next_p, next_r) = perm_lex_successor(&p, r).unwrap();
        assert_eq!(next_r, expected_r as u64);
        assert!(perm_check(&next_p));
        assert_eq!(perm_lex_rank(&next_p).unwrap(), expected_r as u64);
        let unranked = perm_lex_unrank(expected_r as u64, n).unwrap();
        assert_eq!(next_p, unranked);

        let inv = perm_inv(&next_p).unwrap();
        for i in 0..n {
            assert_eq!(next_p[inv[i] as usize], i as i64);
        }
        p = next_p;
        r = next_r as i64;
    }
}

#[test]
fn test_partitions_rsf_invariants() {
    let n = 8usize;
    let k = 3usize;
    let total = npart_count(n as i64, k as i64) as usize;
    assert_eq!(total, 5);
    let mut a = vec![0i64; k];
    let mut r = -1i64;
    for expected_r in 0..total {
        let (next_a, next_r) = npart_rsf_lex_successor(&a, n, k, r).unwrap();
        assert_eq!(next_r, expected_r as u64);
        assert!(npart_rsf_check(&next_a, n, k));
        let unranked = npart_rsf_lex_unrank(expected_r as i64, n as i64, k as i64).unwrap();
        assert_eq!(next_a, unranked);
        assert_eq!(
            npart_rsf_lex_rank(&next_a, n, k).unwrap(),
            expected_r as u64
        );
        a = next_a;
        r = next_r as i64;
    }
}

#[test]
fn test_trees_and_pruefer_zero_based_invariants() {
    let n = 5usize;
    let total = pruefer_enum(n as i64) as usize;
    assert_eq!(total, 125);
    let mut p = vec![0i64; n - 2];
    let mut r = -1i64;
    for expected_r in 0..total {
        let (next_p, next_r) = pruefer_successor(&p, r).unwrap();
        assert_eq!(next_r, expected_r as u64);
        assert!(pruefer_check(&next_p));
        assert_eq!(pruefer_rank(&next_p).unwrap(), expected_r as u64);
        let unranked = pruefer_unrank(expected_r as i64, n as i64)
            .unwrap()
            .unwrap();
        assert_eq!(next_p, unranked);

        let edges = pruefer_to_tree(&next_p).unwrap();
        assert!(tree_check(&edges, n - 1));
        let recovered = tree_to_pruefer(&edges, n - 1).unwrap();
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
    let mut t = vec![0i64; 2 * n];
    let mut r = -1i64;
    for expected_r in 0..total {
        let (next_t, next_r) = bal_seq_successor(&t, n, r).unwrap();
        assert_eq!(next_r, expected_r as u64);
        assert!(bal_seq_check(&next_t, n));
        assert_eq!(bal_seq_rank(&next_t, n).unwrap(), expected_r as u64);
        let unranked = bal_seq_unrank(expected_r as u64, n).unwrap();
        assert_eq!(next_t, unranked);
        t = next_t;
        r = next_r as i64;
    }
}

#[test]
fn test_pairing_functions_and_morton_bijections() {
    let total = 10_000u64;
    let ranks: Vec<u64> = (0..total).collect();
    let mut coords = vec![0i64; (total as usize) * 2];
    let mut recovered = vec![0u64; total as usize];

    // Cantor
    cantor_unrank_into(&ranks, &mut coords).unwrap();
    assert!(pair_check(&coords, total as usize, false));
    cantor_rank_into(&coords, total as usize, &mut recovered).unwrap();
    assert_eq!(recovered, ranks);

    // Szudzik (exact [0, 100)^2 -> [0, 10_000) bijection)
    szudzik_unrank_into(&ranks, &mut coords).unwrap();
    assert!(pair_check(&coords, total as usize, false));
    assert!(coords.iter().all(|&c| (0..100).contains(&c)));
    szudzik_rank_into(&coords, total as usize, &mut recovered).unwrap();
    assert_eq!(recovered, ranks);

    // Rosenberg-Strong (continuous shell)
    rosenberg_strong_unrank_into(&ranks, &mut coords).unwrap();
    assert!(pair_check(&coords, total as usize, false));
    assert!(coords.iter().all(|&c| (0..100).contains(&c)));
    rosenberg_strong_rank_into(&coords, total as usize, &mut recovered).unwrap();
    assert_eq!(recovered, ranks);
    for pair in coords.as_chunks::<2>().0.windows(2) {
        let &[x0, y0] = &pair[0];
        let &[x1, y1] = &pair[1];
        if x0.max(y0) == x1.max(y1) {
            assert_eq!((x0 - x1).abs() + (y0 - y1).abs(), 1);
        }
    }

    // 2D Morton / Z-order curve (including boundary u32::MAX)
    morton_unrank_into(&ranks, &mut coords).unwrap();
    assert!(pair_check(&coords, total as usize, true));
    morton_rank_into(&coords, total as usize, &mut recovered).unwrap();
    assert_eq!(recovered, ranks);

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

    for is_colex in [false, true] {
        let mut all_tuples = vec![0i64; total * k];
        products_into(&dims, is_colex, &mut all_tuples).unwrap();
        assert!(product_check(&all_tuples, total, &dims));

        let mut ranks = vec![0u64; total];
        if is_colex {
            product_rank_colex_into(&all_tuples, total, &dims, &mut ranks).unwrap();
        } else {
            product_rank_lex_into(&all_tuples, total, &dims, &mut ranks).unwrap();
        }
        let expected_ranks: Vec<u64> = (0..total as u64).collect();
        assert_eq!(ranks, expected_ranks);

        let mut unranked = vec![0i64; total * k];
        if is_colex {
            product_unrank_colex_into(&ranks, &dims, &mut unranked).unwrap();
        } else {
            product_unrank_lex_into(&ranks, &dims, &mut unranked).unwrap();
        }
        assert_eq!(unranked, all_tuples);

        let mut curr = vec![0i64; k];
        let mut r = -1i64;
        for expected_r in 0..total {
            let (next_t, next_r) = product_successor(&curr, &dims, r, is_colex).unwrap();
            assert_eq!(next_r, expected_r as u64);
            assert_eq!(
                &next_t[..],
                &all_tuples[expected_r * k..(expected_r + 1) * k]
            );
            curr = next_t;
            r = next_r as i64;
        }
    }
}

#[test]
fn test_simplicial_boundary_and_multisets_invariants() {
    let n = 7usize;
    let k = 4usize;
    let total = binom_checked(n as i64, k as i64).unwrap() as usize;
    let ranks: Vec<u64> = (0..total as u64).collect();

    // Verify boundary face ranks against explicit vertex deletion + ranking in both lex and colex
    for is_lex in [false, true] {
        let mut faces_out = vec![0u64; total * k];
        comb_boundary_ranks_into(&ranks, n, k, is_lex, &mut faces_out).unwrap();
        let mut simplices = vec![0i64; total * k];
        if is_lex {
            comb_unrank_lex_into(&ranks, n, k, &mut simplices).unwrap();
        } else {
            comb_unrank_colex_into(&ranks, k, &mut simplices).unwrap();
        }
        let face_total = binom_checked(n as i64, (k - 1) as i64).unwrap();
        for (r_idx, simplex) in simplices.chunks_exact(k).enumerate() {
            for del_idx in 0..k {
                let face: Vec<i64> = simplex
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &v)| if i != del_idx { Some(v) } else { None })
                    .collect();
                let expected_face_rank = if is_lex {
                    comb_rank_lex_scalar(&face, n, face_total, true)
                } else {
                    comb_rank_colex_scalar(&face, true)
                };
                assert_eq!(faces_out[r_idx * k + del_idx], expected_face_rank);
            }
        }
    }

    // Multisets (combinations with replacement)
    let m_total = multiset_count(n, k).unwrap() as usize;
    let m_ranks: Vec<u64> = (0..m_total as u64).collect();
    for is_lex in [false, true] {
        let mut multisets = vec![0i64; m_total * k];
        multiset_unrank_into(&m_ranks, n, k, is_lex, &mut multisets).unwrap();
        for row in multisets.chunks_exact(k) {
            assert!(multiset_check(row, n));
        }
        let mut rec = vec![0u64; m_total];
        multiset_rank_into(&multisets, m_total, n, k, is_lex, true, &mut rec).unwrap();
        assert_eq!(rec, m_ranks);
    }
}

#[test]
fn test_arrangements_and_compositions_invariants() {
    // k-Arrangements
    let (n, k) = (5usize, 3usize);
    let total_arr = arrangement_count(n, k).unwrap() as usize;
    assert_eq!(total_arr, 60);
    let arr_ranks: Vec<u64> = (0..total_arr as u64).collect();
    let mut arrs = vec![0i64; total_arr * k];
    arrangement_unrank_lex_into(&arr_ranks, n, k, &mut arrs).unwrap();
    let mut rec_arr = vec![0u64; total_arr];
    arrangement_rank_lex_into(&arrs, total_arr, n, k, &mut rec_arr).unwrap();
    assert_eq!(rec_arr, arr_ranks);

    // Weak compositions of n=6 into k=3 parts
    let (cn, ck) = (6usize, 3usize);
    let total_comp = comp_count(cn, ck).unwrap() as usize;
    assert_eq!(total_comp, 28);
    let comp_ranks: Vec<u64> = (0..total_comp as u64).collect();
    for is_lex in [true, false] {
        let mut comps = vec![0i64; total_comp * ck];
        comp_unrank_into(&comp_ranks, cn, ck, is_lex, &mut comps).unwrap();
        for row in comps.chunks_exact(ck) {
            assert!(comp_check(row, cn, ck));
        }
        let mut rec_comp = vec![0u64; total_comp];
        comp_rank_into(&comps, total_comp, cn, ck, is_lex, &mut rec_comp).unwrap();
        assert_eq!(rec_comp, comp_ranks);
    }
    let mut curr = vec![0i64; ck];
    let mut r = -1i64;
    let mut lex_comps = vec![0i64; total_comp * ck];
    comps_into(cn, ck, true, &mut lex_comps).unwrap();
    for expected_r in 0..total_comp {
        let (next_c, next_r) = comp_lex_successor(&curr, cn, ck, r).unwrap();
        assert_eq!(next_r, expected_r as u64);
        assert_eq!(
            &next_c[..],
            &lex_comps[expected_r * ck..(expected_r + 1) * ck]
        );
        curr = next_c;
        r = next_r as i64;
    }
}
