/** Labeled trees on `{0, ..., n - 1}` and their constructive bijection with 0-based Prüfer sequences. */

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

/** Checks whether `p` is a valid 0-based Prüfer sequence for `n = p.length + 2 >= 3`. */
export function prueferCheck(p: IntVectorLike): boolean {
  return wasm().pruefer_check(toBigInt64Array(p));
}

/** Returns the number of Prüfer sequences on `n` vertices (`n^(n - 2)` for `n >= 3`). */
export function prueferCount(n: IntLike): bigint {
  return wasm().pruefer_count(toI64(n, "n"));
}

/** Ranks one or more 0-based Prüfer sequences in base-`n` lexicographical order. */
export function prueferRank(p: IntMatrixLike, width?: number): BigUint64Array {
  const { data, cols } = normalizeMatrix(p, width);
  return wasm().pruefer_rank_batch(data, cols);
}

/** Unranks one or more 0-based ranks into Prüfer sequences of length `n - 2` (`null` if `1 <= n < 3`). */
export function prueferUnrank(ranks: RankInput, n: IntLike): Matrix | null {
  const ni = toI64(n, "n");
  const rArr = toBigUint64Array(ranks);
  const flat = wasm().pruefer_unrank_batch(rArr, ni);
  if (flat === undefined) {
    return null;
  }
  const cols = toUsize(ni - 2n, "n - 2");
  return new Matrix(flat, rArr.length, cols);
}

/** Advances a 0-based Prüfer sequence by one step (`rank = -1n` initializes to all zeros). */
export function prueferSuccessor(p: IntVectorLike, rank: IntLike = 0n): SuccessorStep {
  return consumeSuccessor(wasm().pruefer_successor(toBigInt64Array(p), toI64(rank, "rank")));
}

/** Generates all `n^(n - 2)` 0-based Prüfer sequences on `n` vertices (`n >= 3`). */
export function pruefers(n: IntLike): Matrix {
  const ni = toI64(n, "n");
  const flat = wasm().pruefers(ni);
  if (ni < 3n) {
    return new Matrix(flat, 0, 0);
  }
  const cols = toUsize(ni - 2n, "n - 2");
  return new Matrix(flat, flat.length / cols, cols);
}

/** Lazily enumerates all `n^(n - 2)` 0-based Prüfer sequences on `n` vertices. */
export function* prueferEnum(n: IntLike): Generator<BigInt64Array, void, unknown> {
  const ni = toI64(n, "n");
  if (ni < 3n) {
    return;
  }
  const total = wasm().pruefer_count(ni);
  yield* enumRanks(total, (r) => wasm().pruefer_unrank_batch(new BigUint64Array([r]), ni)!);
}

/** Decodes a 0-based Prüfer sequence of length `n - 2` into an `(n - 1, 2)` tree edge matrix. */
export function prueferToTree(p: IntVectorLike): Matrix {
  const arr = toBigInt64Array(p);
  const flat = wasm().pruefer_to_tree(arr);
  return new Matrix(flat, flat.length / 2, 2);
}

/** Encodes a valid `(n - 1, 2)` tree edge matrix (`n >= 3`) into its 0-based Prüfer sequence. */
export function treeToPruefer(edges: IntMatrixLike): BigInt64Array {
  const { data, rows } = normalizeMatrix(edges, 2);
  return wasm().tree_to_pruefer(data, rows);
}

/** Checks whether an `(n - 1, 2)` edge matrix represents a valid labeled tree on `{0, ..., n - 1}`. */
export function treeCheck(edges: IntMatrixLike): boolean {
  try {
    const { data, rows, cols } = normalizeMatrix(edges, 2);
    if (cols !== 2) {
      return false;
    }
    return wasm().tree_check(data, rows);
  } catch {
    return false;
  }
}

/** Returns the number of labeled trees on `n` vertices by Cayley's formula (`n^(n - 2)`). */
export function treeCount(n: IntLike): bigint {
  return wasm().tree_count(toI64(n, "n"));
}
