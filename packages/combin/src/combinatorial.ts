/** Combinations, simplicial boundary operators, multisets, and lazy `Combinations` views. */

import { wasm } from "./runtime.js";
import {
  Matrix,
  UIntMatrix,
  type CombOrder,
  type IntLike,
  type IntMatrixLike,
  type IntVectorLike,
  type MultisetOrder,
  type RankInput,
  type SuccessorStep,
} from "./types.js";
import {
  consumeSuccessor,
  ensure,
  enumRanks,
  normalizeMatrix,
  rankRange,
  toBigInt64Array,
  toBigUint64Array,
  toI64,
  toU64,
  toUsize,
} from "./utility.js";

/** Returns the number of `k`-combinations of an `n`-element set (`C(n, k)`). */
export function combCount(n: IntLike, k: IntLike): bigint {
  return wasm().comb_count(toI64(n, "n"), toI64(k, "k"));
}

/** Checks whether `c` is a valid strictly increasing 0-based `k`-combination from `{0, ..., n - 1}`. */
export function combCheck(c: IntVectorLike, n: IntLike): boolean {
  return wasm().comb_check(toBigInt64Array(c), toUsize(n, "n"));
}

/** Generates all `C(n, k)` combinations in `"lex"`, `"colex"`, or `"gray"` order. */
export function combs(n: IntLike, k: IntLike, order: CombOrder = "lex"): Matrix {
  const nu = toUsize(n, "n");
  const ku = toUsize(k, "k");
  const flat = wasm().combs(nu, ku, order);
  if (ku > nu) {
    return new Matrix(flat, 0, 0);
  }
  const rows = ku === 0 ? 1 : flat.length / ku;
  return new Matrix(flat, rows, ku);
}

/** Ranks one or more `k`-combinations under `"colex"`, `"lex"`, or `"gray"` (revolving-door) order. */
export function combRank(
  items: IntMatrixLike,
  options?: {
    n?: IntLike;
    k?: number;
    order?: CombOrder;
    isSorted?: boolean;
    total?: IntLike;
  },
): BigUint64Array {
  const order = options?.order ?? "colex";
  const isSorted = options?.isSorted ?? false;
  const { data, cols } = normalizeMatrix(items, options?.k);
  if (order === "colex") {
    return wasm().comb_rank_colex(data, cols, isSorted);
  }
  if (order === "gray") {
    return wasm().comb_rank_gray(data, cols, isSorted);
  }
  if (order === "lex") {
    ensure(options?.n !== undefined, "n is required for lexicographical combination ranking");
    const total = options.total !== undefined ? toU64(options.total, "total") : undefined;
    return wasm().comb_rank_lex(data, cols, toUsize(options.n, "n"), total, isSorted);
  }
  throw new RangeError(`Unknown combination order: ${String(order)}`);
}

/** Unranks one or more 0-based ranks into strictly increasing `k`-combinations. */
export function combUnrank(
  ranks: RankInput,
  k: IntLike,
  options?: { n?: IntLike; order?: CombOrder },
): Matrix {
  const ku = toUsize(k, "k");
  const order = options?.order ?? "colex";
  const rArr = toBigUint64Array(ranks);
  let flat: BigInt64Array;
  if (order === "colex") {
    flat = wasm().comb_unrank_colex(rArr, ku);
  } else if (order === "gray") {
    flat = wasm().comb_unrank_gray(rArr, ku);
  } else if (order === "lex") {
    ensure(options?.n !== undefined, "n is required for lexicographical combination unranking");
    flat = wasm().comb_unrank_lex(rArr, toUsize(options.n, "n"), ku);
  } else {
    throw new RangeError(`Unknown combination order: ${String(order)}`);
  }
  return new Matrix(flat, rArr.length, ku);
}

/** Advances a `k`-combination by one step in `"lex"` or `"gray"` order (`rank = -1n` initializes). */
export function combSuccessor(
  c: IntVectorLike,
  n: IntLike,
  k: IntLike,
  options?: { rank?: IntLike; order?: "lex" | "gray" },
): SuccessorStep {
  const order = options?.order ?? "lex";
  ensure(order === "lex" || order === "gray", `Unknown order: ${String(order)}`);
  return consumeSuccessor(
    wasm().comb_successor(
      toBigInt64Array(c),
      toUsize(n, "n"),
      toUsize(k, "k"),
      toI64(options?.rank ?? 0n, "rank"),
      order === "gray",
    ),
  );
}

/** Lazily enumerates all `C(n, k)` combinations in `"lex"`, `"colex"`, or `"gray"` order. */
export function combEnum(
  n: IntLike,
  k: IntLike,
  order: CombOrder = "lex",
): Generator<BigInt64Array, void, unknown> {
  const nu = toUsize(n, "n");
  const ku = toUsize(k, "k");
  const total = wasm().comb_count(BigInt(nu), BigInt(ku));
  return enumRanks(total, (r) => {
    const rArr = new BigUint64Array([r]);
    if (order === "colex") {
      return wasm().comb_unrank_colex(rArr, ku);
    }
    if (order === "gray") {
      return wasm().comb_unrank_gray(rArr, ku);
    }
    return wasm().comb_unrank_lex(rArr, nu, ku);
  });
}

/**
 * Computes the `k` codimension-1 boundary face ranks for each `k`-combination rank in `O(k)` time.
 */
export function combBoundaryRanks(
  ranks: RankInput,
  k: IntLike,
  options?: { n?: IntLike; order?: "lex" | "colex" },
): UIntMatrix {
  const order = options?.order ?? "colex";
  ensure(order === "lex" || order === "colex", `Unknown order: ${String(order)}`);
  const isLex = order === "lex";
  if (isLex) {
    ensure(options?.n !== undefined, "n is required for lexicographical boundary ranks");
  }
  const nVal = options?.n !== undefined ? toUsize(options.n, "n") : 0;
  const ku = toUsize(k, "k");
  const rArr = toBigUint64Array(ranks);
  const flat = wasm().comb_boundary_ranks(rArr, nVal, ku, isLex);
  return new UIntMatrix(flat, rArr.length, ku);
}

/**
 * Lazy indexed view over all `C(n, k)` combinations of an `n`-element ground set or sequence.
 */
export class Combinations<T = number> implements Iterable<T[][]> {
  readonly seq: readonly T[];
  readonly n: number;
  readonly k: number;
  readonly order: CombOrder;
  readonly batchSize: number;
  readonly length: bigint;

  constructor(
    seq: number | readonly T[],
    k: IntLike,
    options?: { batchSize?: number; order?: CombOrder },
  ) {
    if (typeof seq === "number") {
      const n = toUsize(seq, "n");
      const arr = new Array<number>(n);
      for (let i = 0; i < n; i++) {
        arr[i] = i;
      }
      this.seq = arr as unknown as readonly T[];
    } else {
      this.seq = seq;
    }
    this.n = this.seq.length;
    this.k = toUsize(k, "k");
    this.order = options?.order ?? "colex";
    this.batchSize = options?.batchSize ?? 1024;
    this.length = wasm().comb_count(BigInt(this.n), BigInt(this.k));
  }

  private unrankBatch(ranks: BigUint64Array): Matrix {
    return combUnrank(ranks, this.k, { n: this.n, order: this.order });
  }

  private gatherMatrix(idx: Matrix): T[][] {
    const out: T[][] = new Array(idx.rows);
    for (let r = 0; r < idx.rows; r++) {
      const row: T[] = new Array(this.k);
      const offset = r * this.k;
      for (let j = 0; j < this.k; j++) {
        row[j] = this.seq[Number(idx.data[offset + j]!)]!;
      }
      out[r] = row;
    }
    return out;
  }

  /** Returns the combination at `index` (supports negative indices). */
  at(index: IntLike): T[] {
    const idx = toI64(index, "index");
    const r = idx < 0n ? this.length + idx : idx;
    ensure(r >= 0n && r < this.length, "combination index out of range");
    return this.gather(r)[0]!;
  }

  /** Gathers combinations at arbitrary 64-bit ranks in one vectorized WASM call. */
  gather(ranks: RankInput): T[][] {
    return this.gatherMatrix(this.unrankBatch(toBigUint64Array(ranks)));
  }

  /** Returns a slice of combinations `[start, stop)` stepping by `step`. */
  slice(start: IntLike = 0n, stop: IntLike = this.length, step: IntLike = 1n): T[][] {
    const s = toI64(start, "start");
    const e = toI64(stop, "stop");
    const st = toI64(step, "step");
    const startNorm = s < 0n ? (this.length + s < 0n ? 0n : this.length + s) : s > this.length ? this.length : s;
    const stopNorm = e < 0n ? (this.length + e < 0n ? 0n : this.length + e) : e > this.length ? this.length : e;
    return this.gather(rankRange(startNorm, stopNorm, st));
  }

  /** Yields fixed-size batches of combinations across all `C(n, k)` elements. */
  *batched(batchSize = this.batchSize): Generator<T[][], void, unknown> {
    const bs = BigInt(toUsize(batchSize, "batchSize"));
    ensure(bs > 0n, "batchSize must be >= 1");
    for (let start = 0n; start < this.length; start += bs) {
      const stop = start + bs < this.length ? start + bs : this.length;
      yield this.gather(rankRange(start, stop, 1n));
    }
  }

  [Symbol.iterator](): Generator<T[][], void, unknown> {
    return this.batched(this.batchSize);
  }
}

// ============================================================================
// Combinations with Replacement (Multisets)
// ============================================================================

/** Returns the number of `k`-multisets from an `n`-element set (`C(n + k - 1, k)`). */
export function multisetCount(n: IntLike, k: IntLike): bigint {
  return wasm().multiset_count(toUsize(n, "n"), toUsize(k, "k"));
}

/** Checks whether `m` is a valid non-decreasing 0-based `k`-multiset from `{0, ..., n - 1}`. */
export function multisetCheck(m: IntVectorLike, n: IntLike): boolean {
  return wasm().multiset_check(toBigInt64Array(m), toUsize(n, "n"));
}

/** Ranks one or more `k`-multisets in `"colex"` or `"lex"` order. */
export function multisetRank(
  items: IntMatrixLike,
  options?: { n?: IntLike; k?: number; order?: MultisetOrder; isSorted?: boolean },
): BigUint64Array {
  const order = options?.order ?? "colex";
  ensure(order === "lex" || order === "colex", `Unknown multiset order: ${String(order)}`);
  const isLex = order === "lex";
  if (isLex) {
    ensure(options?.n !== undefined, "n is required for lexicographical multiset ranking");
  }
  const nVal = options?.n !== undefined ? toUsize(options.n, "n") : 0;
  const { data, cols } = normalizeMatrix(items, options?.k);
  return wasm().multiset_rank(data, cols, nVal, isLex, options?.isSorted ?? false);
}

/** Unranks one or more 0-based ranks into `k`-multisets in `"colex"` or `"lex"` order. */
export function multisetUnrank(
  ranks: RankInput,
  k: IntLike,
  options?: { n?: IntLike; order?: MultisetOrder },
): Matrix {
  const order = options?.order ?? "colex";
  ensure(order === "lex" || order === "colex", `Unknown multiset order: ${String(order)}`);
  const isLex = order === "lex";
  if (isLex) {
    ensure(options?.n !== undefined, "n is required for lexicographical multiset unranking");
  }
  const nVal = options?.n !== undefined ? toUsize(options.n, "n") : 0;
  const ku = toUsize(k, "k");
  const rArr = toBigUint64Array(ranks);
  const flat = wasm().multiset_unrank(rArr, nVal, ku, isLex);
  return new Matrix(flat, rArr.length, ku);
}

/** Advances a `k`-multiset by one step in lexicographical order (`rank = -1n` initializes). */
export function multisetSuccessor(
  m: IntVectorLike,
  n: IntLike,
  k: IntLike,
  rank: IntLike = 0n,
): SuccessorStep {
  return consumeSuccessor(
    wasm().multiset_lex_successor(
      toBigInt64Array(m),
      toUsize(n, "n"),
      toUsize(k, "k"),
      toI64(rank, "rank"),
    ),
  );
}

/** Generates all `C(n + k - 1, k)` `k`-multisets from `{0, ..., n - 1}`. */
export function multisets(n: IntLike, k: IntLike, order: MultisetOrder = "lex"): Matrix {
  ensure(order === "lex" || order === "colex", `Unknown multiset order: ${String(order)}`);
  const nu = toUsize(n, "n");
  const ku = toUsize(k, "k");
  const flat = wasm().multisets(nu, ku, order === "lex");
  const rows = ku === 0 ? toUsize(wasm().multiset_count(nu, ku), "rows") : flat.length / ku;
  return new Matrix(flat, rows, ku);
}

/** Lazily enumerates all `k`-multisets from `{0, ..., n - 1}`. */
export function multisetEnum(
  n: IntLike,
  k: IntLike,
  order: MultisetOrder = "lex",
): Generator<BigInt64Array, void, unknown> {
  const nu = toUsize(n, "n");
  const ku = toUsize(k, "k");
  const total = wasm().multiset_count(nu, ku);
  const isLex = order === "lex";
  return enumRanks(total, (r) => wasm().multiset_unrank(new BigUint64Array([r]), nu, ku, isLex));
}
