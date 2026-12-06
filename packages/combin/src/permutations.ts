/** Enumeration, ranking, unranking, inversion, and validation for permutations and k-arrangements. */

import { wasm } from "./runtime.js";
import {
  Matrix,
  type IntLike,
  type IntMatrixLike,
  type IntVectorLike,
  type PermOrder,
  type RankInput,
  type SuccessorStep,
} from "./types.js";
import {
  consumeSuccessor,
  ensure,
  enumRanks,
  normalizeMatrix,
  toBigInt64Array,
  toBigUint64Array,
  toI64,
  toUsize,
} from "./utility.js";

/** Checks whether `p` is a valid 0-based permutation of `{0, ..., n - 1}`. */
export function permCheck(p: IntVectorLike): boolean {
  return wasm().perm_check(toBigInt64Array(p));
}

/** Returns the number of permutations of `n` elements (`n!`). */
export function permCount(n: IntLike): bigint {
  return wasm().perm_count(toUsize(n, "n"));
}

/** Computes the group inverse of one or more 0-based permutations. */
export function permInv(p: IntMatrixLike, n?: number): Matrix {
  const { data, rows, cols } = normalizeMatrix(p, n);
  const flat = wasm().perm_inv_batch(data, cols);
  return new Matrix(flat, rows, cols);
}

/** Ranks one or more 0-based permutations in `"lex"` (Lehmer) or `"gray"` (SJT) order. */
export function permRank(
  p: IntMatrixLike,
  options?: { n?: number; order?: PermOrder },
): BigUint64Array {
  const order = options?.order ?? "lex";
  ensure(order === "lex" || order === "gray", `Unknown permutation order: ${String(order)}`);
  const { data, cols } = normalizeMatrix(p, options?.n);
  return wasm().perm_rank(data, cols, order === "gray");
}

/** Unranks one or more 0-based ranks into permutations of `{0, ..., n - 1}`. */
export function permUnrank(
  ranks: RankInput,
  n: IntLike,
  order: PermOrder = "lex",
): Matrix {
  ensure(order === "lex" || order === "gray", `Unknown permutation order: ${String(order)}`);
  const nu = toUsize(n, "n");
  const rArr = toBigUint64Array(ranks);
  const flat = wasm().perm_unrank(rArr, nu, order === "gray");
  return new Matrix(flat, rArr.length, nu);
}

/** Advances a 0-based permutation by one step in `"lex"` or `"gray"` order (`rank = -1n` initializes). */
export function permSuccessor(
  p: IntVectorLike,
  options?: { rank?: IntLike; order?: PermOrder },
): SuccessorStep {
  const order = options?.order ?? "lex";
  ensure(order === "lex" || order === "gray", `Unknown permutation order: ${String(order)}`);
  return consumeSuccessor(
    wasm().perm_successor(
      toBigInt64Array(p),
      toI64(options?.rank ?? 0n, "rank"),
      order === "gray",
    ),
  );
}

/** Generates all `n!` permutations of `{0, ..., n - 1}` in `"lex"` or `"gray"` order. */
export function perms(n: IntLike, order: PermOrder = "lex"): Matrix {
  ensure(order === "lex" || order === "gray", `Unknown permutation order: ${String(order)}`);
  const nu = toUsize(n, "n");
  const flat = wasm().perms(nu, order === "gray");
  const rows = nu === 0 ? 1 : flat.length / nu;
  return new Matrix(flat, rows, nu);
}

/** Lazily enumerates all `n!` permutations of `{0, ..., n - 1}`. */
export function permEnum(
  n: IntLike,
  order: PermOrder = "lex",
): Generator<BigInt64Array, void, unknown> {
  const nu = toUsize(n, "n");
  const total = wasm().perm_count(nu);
  const isGray = order === "gray";
  return enumRanks(total, (r) => wasm().perm_unrank(new BigUint64Array([r]), nu, isGray));
}

// ============================================================================
// k-Arrangements (k-permutations without replacement)
// ============================================================================

/** Returns the number of `k`-arrangements of `n` elements (`P(n, k) = n! / (n - k)!`). */
export function arrangementCount(n: IntLike, k: IntLike): bigint {
  return wasm().arrangement_count(toUsize(n, "n"), toUsize(k, "k"));
}

/** Checks whether `a` is a valid 0-based `k`-arrangement of distinct elements from `{0, ..., n - 1}`. */
export function arrangementCheck(a: IntVectorLike, n: IntLike, k?: IntLike): boolean {
  const arr = toBigInt64Array(a);
  const ku = k !== undefined ? toUsize(k, "k") : arr.length;
  return wasm().arrangement_check(arr, toUsize(n, "n"), ku);
}

/** Ranks one or more 0-based `k`-arrangements of `{0, ..., n - 1}` in lexicographical order. */
export function arrangementRank(
  arrs: IntMatrixLike,
  n: IntLike,
  k?: number,
): BigUint64Array {
  const { data, cols } = normalizeMatrix(arrs, k);
  return wasm().arrangement_rank_lex(data, toUsize(n, "n"), cols);
}

/** Unranks one or more 0-based ranks into `k`-arrangements of `{0, ..., n - 1}` in lex order. */
export function arrangementUnrank(ranks: RankInput, n: IntLike, k: IntLike): Matrix {
  const nu = toUsize(n, "n");
  const ku = toUsize(k, "k");
  const rArr = toBigUint64Array(ranks);
  const flat = wasm().arrangement_unrank_lex(rArr, nu, ku);
  return new Matrix(flat, rArr.length, ku);
}

/** Advances a `k`-arrangement by one step in lexicographical order (`rank = -1n` initializes). */
export function arrangementSuccessor(
  a: IntVectorLike,
  n: IntLike,
  options?: { k?: IntLike; rank?: IntLike },
): SuccessorStep {
  const arr = toBigInt64Array(a);
  const ku = options?.k !== undefined ? toUsize(options.k, "k") : arr.length;
  return consumeSuccessor(
    wasm().arrangement_lex_successor(
      arr,
      toUsize(n, "n"),
      ku,
      toI64(options?.rank ?? 0n, "rank"),
    ),
  );
}

/** Generates all `P(n, k)` `k`-arrangements of `{0, ..., n - 1}` in lexicographical order. */
export function arrangements(n: IntLike, k: IntLike): Matrix {
  const nu = toUsize(n, "n");
  const ku = toUsize(k, "k");
  const flat = wasm().arrangements(nu, ku);
  const rows = ku === 0 ? toUsize(wasm().arrangement_count(nu, ku), "rows") : flat.length / ku;
  return new Matrix(flat, rows, ku);
}

/** Lazily enumerates all `P(n, k)` `k`-arrangements of `{0, ..., n - 1}`. */
export function arrangementEnum(
  n: IntLike,
  k: IntLike,
): Generator<BigInt64Array, void, unknown> {
  const nu = toUsize(n, "n");
  const ku = toUsize(k, "k");
  const total = wasm().arrangement_count(nu, ku);
  return enumRanks(total, (r) => wasm().arrangement_unrank_lex(new BigUint64Array([r]), nu, ku));
}
