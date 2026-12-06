/** Weak integer compositions `a_0 + ... + a_{k-1} = n` via the stars-and-bars bijection. */

import { wasm } from "./runtime.js";
import {
  Matrix,
  type CompOrder,
  type IntLike,
  type IntMatrixLike,
  type IntVectorLike,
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

/** Returns the number of weak compositions of `n` into `k` non-negative parts (`C(n + k - 1, k - 1)`). */
export function compCount(n: IntLike, k: IntLike): bigint {
  const ni = toI64(n, "n");
  const ki = toI64(k, "k");
  if (ni < 0n || ki < 0n) {
    return 0n;
  }
  return wasm().comp_count(toUsize(ni, "n"), toUsize(ki, "k"));
}

/** Checks whether `a` is a valid weak composition of `n` into `k` non-negative parts. */
export function compCheck(a: IntVectorLike, n: IntLike, k?: IntLike): boolean {
  const ni = toI64(n, "n");
  const arr = toBigInt64Array(a);
  const ki = k !== undefined ? toI64(k, "k") : BigInt(arr.length);
  if (ni < 0n || ki < 1n) {
    return false;
  }
  return wasm().comp_check(arr, toUsize(ni, "n"), toUsize(ki, "k"));
}

/** Generates all `C(n + k - 1, k - 1)` weak compositions of `n` into `k` parts. */
export function comps(n: IntLike, k: IntLike, order: CompOrder = "lex"): Matrix {
  ensure(order === "lex" || order === "colex", `Unknown composition order: ${String(order)}`);
  const nu = toUsize(n, "n");
  const ku = toUsize(k, "k");
  const flat = wasm().comps(nu, ku, order === "lex");
  const rows = ku === 0 ? 0 : flat.length / ku;
  return new Matrix(flat, rows, ku);
}

/** Ranks one or more weak compositions of `n` into `k` parts under `"lex"` or `"colex"` order. */
export function compRank(
  items: IntMatrixLike,
  n: IntLike,
  options?: { k?: number; order?: CompOrder },
): BigUint64Array {
  const order = options?.order ?? "lex";
  ensure(order === "lex" || order === "colex", `Unknown composition order: ${String(order)}`);
  const { data, cols } = normalizeMatrix(items, options?.k);
  return wasm().comp_rank(data, toUsize(n, "n"), cols, order === "lex");
}

/** Unranks one or more 0-based ranks into weak compositions of `n` into `k` non-negative parts. */
export function compUnrank(
  ranks: RankInput,
  n: IntLike,
  k: IntLike,
  order: CompOrder = "lex",
): Matrix {
  ensure(order === "lex" || order === "colex", `Unknown composition order: ${String(order)}`);
  const nu = toUsize(n, "n");
  const ku = toUsize(k, "k");
  const rArr = toBigUint64Array(ranks);
  const flat = wasm().comp_unrank(rArr, nu, ku, order === "lex");
  return new Matrix(flat, rArr.length, ku);
}

/** Advances a weak composition by one step in lexicographical order (`rank = -1n` initializes). */
export function compSuccessor(
  a: IntVectorLike,
  n: IntLike,
  options?: { k?: IntLike; rank?: IntLike },
): SuccessorStep {
  const arr = toBigInt64Array(a);
  const ku = options?.k !== undefined ? toUsize(options.k, "k") : arr.length;
  return consumeSuccessor(
    wasm().comp_lex_successor(arr, toUsize(n, "n"), ku, toI64(options?.rank ?? 0n, "rank")),
  );
}

/** Lazily enumerates all weak compositions of `n` into `k` parts. */
export function compEnum(
  n: IntLike,
  k: IntLike,
  order: CompOrder = "lex",
): Generator<BigInt64Array, void, unknown> {
  const nu = toUsize(n, "n");
  const ku = toUsize(k, "k");
  const total = wasm().comp_count(nu, ku);
  const isLex = order === "lex";
  return enumRanks(total, (r) => wasm().comp_unrank(new BigUint64Array([r]), nu, ku, isLex));
}
