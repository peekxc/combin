/** Restricted integer partitions of `n` into `npart` positive parts in Restricted Standard Form. */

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

/** Builds the `(n + 1) x (npart + 1)` dynamic programming table `P(i, j)` of restricted partition counts. */
export function npartTable(n: IntLike, npart: IntLike): Matrix {
  const nu = toUsize(n, "n");
  const ku = toUsize(npart, "npart");
  const flat = wasm().npart_table(nu, ku);
  return new Matrix(flat, nu + 1, ku + 1);
}

/** Returns the number of partitions of `n` into `npart` positive parts (`P(n, npart)`). */
export function npartCount(n: IntLike, npart: IntLike): bigint {
  return wasm().npart_count(toI64(n, "n"), toI64(npart, "npart"));
}

/** Checks whether `a` is a valid RSF partition (`1 <= a_0 <= ... <= a_{k-1}`, `sum(a) == n`). */
export function npartCheck(a: IntVectorLike, n: IntLike, npart: IntLike): boolean {
  const ni = toI64(n, "n");
  const ki = toI64(npart, "npart");
  if (ni < 1n || ki < 1n) {
    return false;
  }
  return wasm().npart_check(toBigInt64Array(a), toUsize(ni, "n"), toUsize(ki, "npart"));
}

/** Ranks one or more restricted standard-form partitions in lexicographical order. */
export function npartRank(a: IntMatrixLike, n: IntLike, npart: IntLike): BigUint64Array {
  const nu = toUsize(n, "n");
  const ku = toUsize(npart, "npart");
  const { data } = normalizeMatrix(a, ku);
  return wasm().npart_rank_batch(data, nu, ku);
}

/** Unranks one or more 0-based ranks into restricted standard-form partitions. */
export function npartUnrank(ranks: RankInput, n: IntLike, npart: IntLike): Matrix {
  const ni = toI64(n, "n");
  const ki = toI64(npart, "npart");
  const ku = toUsize(ki, "npart");
  const rArr = toBigUint64Array(ranks);
  const flat = wasm().npart_unrank_batch(rArr, ni, ki);
  return new Matrix(flat, rArr.length, ku);
}

/** Advances an RSF partition by one step in lexicographical order (`rank = -1n` initializes). */
export function npartSuccessor(
  a: IntVectorLike,
  n: IntLike,
  npart: IntLike,
  rank: IntLike = 0n,
): SuccessorStep {
  return consumeSuccessor(
    wasm().npart_successor(
      toBigInt64Array(a),
      toUsize(n, "n"),
      toUsize(npart, "npart"),
      toI64(rank, "rank"),
    ),
  );
}

/** Generates all `P(n, npart)` restricted standard-form partitions in lexicographical order. */
export function nparts(n: IntLike, npart: IntLike): Matrix {
  const ni = toI64(n, "n");
  const ki = toI64(npart, "npart");
  const flat = wasm().nparts(ni, ki);
  const cols = ki > 0n ? toUsize(ki, "npart") : 0;
  const rows = cols === 0 ? 0 : flat.length / cols;
  return new Matrix(flat, rows, cols);
}

/** Lazily enumerates all `P(n, npart)` restricted standard-form partitions. */
export function npartEnum(n: IntLike, npart: IntLike): Generator<BigInt64Array, void, unknown> {
  const ni = toI64(n, "n");
  const ki = toI64(npart, "npart");
  const total = wasm().npart_count(ni, ki);
  return enumRanks(total, (r) => wasm().npart_unrank_batch(new BigUint64Array([r]), ni, ki));
}
