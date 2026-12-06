/** Balanced binary bracket sequences (Dyck paths) of length `2n` enumerated by Catalan numbers. */

import { wasm } from "./runtime.js";
import {
  Matrix,
  type IntLike,
  type IntMatrixLike,
  type IntVectorLike,
  type RankInput,
  type SuccessorStep,
} from "./types.js";
import {
  consumeSuccessor,
  enumRanks,
  normalizeMatrix,
  toBigInt64Array,
  toBigUint64Array,
  toI64,
  toUsize,
} from "./utility.js";

/**
 * Evaluates the ballot-reflection count of Dyck path completions from `(x, y)` to `(2n, 0)`.
 *
 * @param n Half-length of the balanced sequence (number of bracket pairs).
 * @param x Horizontal step coordinate in `0 <= x <= 2n`.
 * @param y Vertical height coordinate in `0 <= y <= n`.
 * @returns Number of valid Dyck path completions as a `bigint`.
 */
export function mountain(n: IntLike, x: IntLike, y: IntLike): bigint {
  const yi = toI64(y, "y");
  if (yi < 0n) {
    return 0n;
  }
  return wasm().mountain(toUsize(n, "n"), toUsize(x, "x"), toUsize(yi, "y"));
}

/**
 * Returns the `n`-th Catalan number $C_n = \frac{1}{n + 1}\binom{2n}{n}$.
 *
 * @param n Number of bracket pairs.
 * @returns Catalan count $C_n$ as a `bigint`.
 */
export function balSeqCount(n: IntLike): bigint {
  const ni = toI64(n, "n");
  if (ni < 0n) {
    return 0n;
  }
  return wasm().bal_seq_count(toUsize(ni, "n"));
}

/**
 * Checks whether `t` is a valid balanced binary sequence of length `2n` (`0` = open, `1` = close).
 *
 * @param t Binary sequence of length `2n` with entries in `{0, 1}`.
 * @param n Optional number of bracket pairs (`t.length / 2` if omitted).
 * @returns `true` if `t` is a valid Dyck path, `false` otherwise.
 */
export function balSeqCheck(t: IntVectorLike, n?: IntLike): boolean {
  const arr = toBigInt64Array(t);
  let nu: number;
  if (n === undefined) {
    if (arr.length < 2 || arr.length % 2 !== 0) {
      return false;
    }
    nu = arr.length / 2;
  } else {
    const ni = toI64(n, "n");
    if (ni < 1n) {
      return false;
    }
    nu = toUsize(ni, "n");
  }
  return wasm().bal_seq_check(arr, nu);
}

/**
 * Ranks one or more balanced binary sequences of order `n` in lexicographical order.
 *
 * @param t Single sequence of length `2n`, nested 2D array `(m, 2n)`, or `Matrix`.
 * @param n Optional number of bracket pairs (inferred from row width if omitted).
 * @returns 1D `BigUint64Array` of 0-based ranks in `[0, C_n)`.
 */
export function balSeqRank(t: IntMatrixLike, n?: IntLike): BigUint64Array {
  const expectedCols = n !== undefined ? 2 * toUsize(n, "n") : undefined;
  const { data, cols } = normalizeMatrix(t, expectedCols);
  const nu = n !== undefined ? toUsize(n, "n") : Math.floor(cols / 2);
  return wasm().bal_seq_rank_batch(data, nu);
}

/**
 * Unranks one or more 0-based ranks into balanced binary sequences of length `2n`.
 *
 * @param ranks Scalar rank or 1D sequence of ranks in `[0, C_n)`.
 * @param n Number of bracket pairs.
 * @returns `(m, 2n)` `Matrix` of balanced binary sequences.
 */
export function balSeqUnrank(ranks: RankInput, n: IntLike): Matrix {
  const nu = toUsize(n, "n");
  const rArr = toBigUint64Array(ranks);
  const flat = wasm().bal_seq_unrank_batch(rArr, nu);
  return new Matrix(flat, rArr.length, 2 * nu);
}

/**
 * Advances a balanced binary sequence by one step in lexicographical order.
 *
 * Passing `rank: -1` initializes to `[0, ..., 0, 1, ..., 1]` at rank `0n`.
 *
 * @param t Current balanced binary sequence of length `2n`.
 * @param options Optional current `rank` (default `0n`) and order `n`.
 * @returns Next `{ state, rank }` pair.
 */
export function balSeqSuccessor(
  t: IntVectorLike,
  options?: { rank?: IntLike; n?: IntLike },
): SuccessorStep {
  const arr = toBigInt64Array(t);
  const nu = options?.n !== undefined ? toUsize(options.n, "n") : Math.floor(arr.length / 2);
  return consumeSuccessor(
    wasm().bal_seq_successor(arr, nu, toI64(options?.rank ?? 0n, "rank")),
  );
}

/**
 * Generates all `C_n` balanced binary sequences of order `n` in lexicographical order.
 *
 * @param n Number of bracket pairs.
 * @returns `(C_n, 2n)` `Matrix` of balanced sequences.
 */
export function balSeqs(n: IntLike): Matrix {
  const nu = toUsize(n, "n");
  const flat = wasm().bal_seqs(nu);
  const cols = 2 * nu;
  const rows = cols === 0 ? 0 : flat.length / cols;
  return new Matrix(flat, rows, cols);
}

/**
 * Lazily enumerates all `C_n` balanced binary sequences of order `n`.
 *
 * @param n Number of bracket pairs.
 * @returns Generator yielding 1D `BigInt64Array` sequences of length `2n`.
 */
export function balSeqEnum(n: IntLike): Generator<BigInt64Array, void, unknown> {
  const nu = toUsize(n, "n");
  const total = wasm().bal_seq_count(nu);
  return enumRanks(total, (r) => wasm().bal_seq_unrank_batch(new BigUint64Array([r]), nu));
}
