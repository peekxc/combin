/** Mixed-radix Cartesian product enumeration, ranking, unranking, validation, and lazy views. */

import { wasm } from "./runtime.js";
import {
  Matrix,
  type IntLike,
  type IntMatrixLike,
  type IntVectorLike,
  type ProductOrder,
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
  toUsize,
} from "./utility.js";

function normalizeDims(dims: IntLike | IntVectorLike, repeat?: number): BigInt64Array {
  if (typeof dims === "number" || typeof dims === "bigint") {
    const r = repeat ?? 1;
    ensure(Number.isInteger(r) && r >= 0, "repeat must be a non-negative integer");
    return new BigInt64Array(r).fill(toI64(dims, "dims"));
  }
  const base = toBigInt64Array(dims);
  if (repeat === undefined) {
    return base;
  }
  ensure(Number.isInteger(repeat) && repeat >= 0, "repeat must be a non-negative integer");
  const out = new BigInt64Array(base.length * repeat);
  for (let i = 0; i < repeat; i++) {
    out.set(base, i * base.length);
  }
  return out;
}

/** Returns the mixed-radix Cartesian product cardinality `prod(dims)` as an exact `bigint`. */
export function productCount(dims: IntLike | IntVectorLike, repeat?: number): bigint {
  return wasm().product_count(normalizeDims(dims, repeat));
}

/** Checks whether one or more tuples lie within `[0, dims[0]) x ... x [0, dims[k - 1])`. */
export function productCheck(
  tuples: IntMatrixLike,
  dims: IntLike | IntVectorLike,
  repeat?: number,
): boolean {
  const d = normalizeDims(dims, repeat);
  if (d.length === 0) {
    return false;
  }
  try {
    const { data, rows, cols } = normalizeMatrix(tuples, d.length);
    if (rows === 0 || cols !== d.length) {
      return false;
    }
    return wasm().product_check(data, rows, d);
  } catch {
    return false;
  }
}

/** Generates all `prod(dims)` Cartesian product tuples in `"lex"`, `"colex"`, or `"gray"` order. */
export function products(
  dims: IntLike | IntVectorLike,
  options?: { repeat?: number; order?: ProductOrder },
): Matrix {
  const d = normalizeDims(dims, options?.repeat);
  const order = options?.order ?? "lex";
  const flat = wasm().products(d, order);
  const cols = d.length;
  const rows = cols === 0 ? toUsize(wasm().product_count(d), "rows") : flat.length / cols;
  return new Matrix(flat, rows, cols);
}

/** Ranks one or more mixed-radix tuples under `"lex"`, `"colex"`, or `"gray"` order. */
export function productRank(
  tuples: IntMatrixLike,
  dims: IntLike | IntVectorLike,
  options?: { repeat?: number; order?: ProductOrder },
): BigUint64Array {
  const d = normalizeDims(dims, options?.repeat);
  const order = options?.order ?? "lex";
  const { data } = normalizeMatrix(tuples, d.length);
  return wasm().product_rank(data, d, order);
}

/** Unranks one or more 0-based ranks into mixed-radix tuples under `"lex"`, `"colex"`, or `"gray"` order. */
export function productUnrank(
  ranks: RankInput,
  dims: IntLike | IntVectorLike,
  options?: { repeat?: number; order?: ProductOrder },
): Matrix {
  const d = normalizeDims(dims, options?.repeat);
  const order = options?.order ?? "lex";
  const rArr = toBigUint64Array(ranks);
  const flat = wasm().product_unrank(rArr, d, order);
  return new Matrix(flat, rArr.length, d.length);
}

/** Advances a mixed-radix tuple by one step in rank order (`rank = -1n` initializes to `[0, ..., 0]`). */
export function productSuccessor(
  t: IntVectorLike,
  dims: IntLike | IntVectorLike,
  options?: { rank?: IntLike; repeat?: number; order?: ProductOrder },
): SuccessorStep {
  const d = normalizeDims(dims, options?.repeat);
  const rank = toI64(options?.rank ?? 0n, "rank");
  const order = options?.order ?? "lex";
  return consumeSuccessor(wasm().product_successor(toBigInt64Array(t), d, rank, order));
}

/** Lazily enumerates all mixed-radix product tuples in rank order. */
export function productEnum(
  dims: IntLike | IntVectorLike,
  options?: { repeat?: number; order?: ProductOrder },
): Generator<BigInt64Array, void, unknown> {
  const d = normalizeDims(dims, options?.repeat);
  const order = options?.order ?? "lex";
  const total = wasm().product_count(d);
  return enumRanks(total, (r) => wasm().product_unrank(new BigUint64Array([r]), d, order));
}

/**
 * Lazy indexed view over the Cartesian product `S_0 x ... x S_{k - 1}` of arbitrary JS sequences.
 */
export class CartesianProduct<T> implements Iterable<T[][]> {
  readonly seqs: readonly (readonly T[])[];
  readonly dims: BigInt64Array;
  readonly k: number;
  readonly order: ProductOrder;
  readonly batchSize: number;
  readonly length: bigint;

  constructor(
    seqs: readonly (readonly T[])[],
    options?: { repeat?: number; batchSize?: number; order?: ProductOrder },
  ) {
    const repeat = options?.repeat ?? 1;
    ensure(seqs.length >= 1 && repeat >= 1, "at least one sequence and repeat >= 1 required");
    const expanded: (readonly T[])[] = [];
    for (let r = 0; r < repeat; r++) {
      for (const s of seqs) {
        expanded.push(s);
      }
    }
    this.seqs = expanded;
    this.k = expanded.length;
    this.dims = new BigInt64Array(expanded.map((s) => BigInt(s.length)));
    this.order = options?.order ?? "lex";
    this.batchSize = options?.batchSize ?? 1024;
    this.length = wasm().product_count(this.dims);
  }

  private gatherMatrix(idx: Matrix): T[][] {
    const out: T[][] = new Array(idx.rows);
    for (let r = 0; r < idx.rows; r++) {
      const tuple: T[] = new Array(this.k);
      const offset = r * this.k;
      for (let j = 0; j < this.k; j++) {
        tuple[j] = this.seqs[j]![Number(idx.data[offset + j]!)]!;
      }
      out[r] = tuple;
    }
    return out;
  }

  /** Returns the product tuple at `index` (supports negative indices). */
  at(index: IntLike): T[] {
    const idx = toI64(index, "index");
    const r = idx < 0n ? this.length + idx : idx;
    ensure(r >= 0n && r < this.length, "Cartesian product index out of range");
    const flat = wasm().product_unrank(new BigUint64Array([r]), this.dims, this.order);
    const tuple: T[] = new Array(this.k);
    for (let j = 0; j < this.k; j++) {
      tuple[j] = this.seqs[j]![Number(flat[j]!)]!;
    }
    return tuple;
  }

  /** Gathers product tuples at arbitrary 64-bit ranks in one vectorized WASM call. */
  gather(ranks: RankInput): T[][] {
    const rArr = toBigUint64Array(ranks);
    const flat = wasm().product_unrank(rArr, this.dims, this.order);
    return this.gatherMatrix(new Matrix(flat, rArr.length, this.k));
  }

  /** Returns a slice of product tuples `[start, stop)` stepping by `step`. */
  slice(start: IntLike = 0n, stop: IntLike = this.length, step: IntLike = 1n): T[][] {
    const s = toI64(start, "start");
    const e = toI64(stop, "stop");
    const st = toI64(step, "step");
    const startNorm = s < 0n ? (this.length + s < 0n ? 0n : this.length + s) : s > this.length ? this.length : s;
    const stopNorm = e < 0n ? (this.length + e < 0n ? 0n : this.length + e) : e > this.length ? this.length : e;
    return this.gather(rankRange(startNorm, stopNorm, st));
  }

  /** Yields fixed-size batches of product tuples across the full Cartesian product. */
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
