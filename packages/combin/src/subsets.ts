/** Power-set subset enumeration, ranking, unranking, validation, and lazy `Subsets` views. */

import { wasm } from "./runtime.js";
import {
  Matrix,
  type IntLike,
  type IntMatrixLike,
  type IntVectorLike,
  type RankInput,
  type SubsetOrder,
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

/** Returns the power-set cardinality `2^n` for `0 <= n < 64`. */
export function subsetCount(n: IntLike): bigint {
  return wasm().subset_count(toUsize(n, "n"));
}

/** Checks whether one or more binary indicator rows lie in `{0, 1}^n` (`n >= 1`). */
export function subsetCheck(indicators: IntMatrixLike, n?: number): boolean {
  try {
    const { data, rows, cols } = normalizeMatrix(indicators, n);
    if (rows === 0 || cols === 0) {
      return false;
    }
    return wasm().subset_check(data, rows, cols);
  } catch {
    return false;
  }
}

/** Ranks one or more binary subset indicator rows under `"lex"`, `"colex"`, `"gray"`, or `"size"` order. */
export function subsetRank(
  indicators: IntMatrixLike,
  options?: { n?: number; order?: SubsetOrder },
): BigUint64Array {
  const { data, cols } = normalizeMatrix(indicators, options?.n);
  return wasm().subset_rank(data, cols, options?.order ?? "lex");
}

/** Unranks one or more 0-based ranks into binary indicator vectors in `{0, 1}^n`. */
export function subsetUnrank(
  ranks: RankInput,
  n: IntLike,
  order: SubsetOrder = "lex",
): Matrix {
  const nu = toUsize(n, "n");
  const rArr = toBigUint64Array(ranks);
  const flat = wasm().subset_unrank(rArr, nu, order);
  return new Matrix(flat, rArr.length, nu);
}

/** Generates all `2^n` subsets of `{0, ..., n - 1}` as a `(2^n, n)` binary indicator matrix. */
export function subsets(n: IntLike, order: SubsetOrder = "lex"): Matrix {
  const nu = toUsize(n, "n");
  const flat = wasm().subsets(nu, order);
  const rows = nu === 0 ? 1 : flat.length / nu;
  return new Matrix(flat, rows, nu);
}

/** Advances a binary subset indicator vector by one step in `order` (`rank = -1n` initializes). */
export function subsetSuccessor(
  indicator: IntVectorLike,
  options?: { rank?: IntLike; order?: SubsetOrder },
): SuccessorStep {
  return consumeSuccessor(
    wasm().subset_successor(
      toBigInt64Array(indicator),
      toI64(options?.rank ?? 0n, "rank"),
      options?.order ?? "lex",
    ),
  );
}

/** Lazily enumerates all `2^n` subset indicator vectors in rank order. */
export function subsetEnum(
  n: IntLike,
  order: SubsetOrder = "lex",
): Generator<BigInt64Array, void, unknown> {
  const nu = toUsize(n, "n");
  const total = wasm().subset_count(nu);
  return enumRanks(total, (r) => wasm().subset_unrank(new BigUint64Array([r]), nu, order));
}

/**
 * Lazy indexed view over the power set `P(X)` represented as binary indicator vectors.
 */
export class Subsets<T = number> implements Iterable<Matrix> {
  readonly seq: readonly T[];
  readonly n: number;
  readonly order: SubsetOrder;
  readonly batchSize: number;
  readonly length: bigint;

  constructor(
    seq: number | readonly T[],
    options?: { batchSize?: number; order?: SubsetOrder },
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
    this.order = options?.order ?? "lex";
    this.batchSize = options?.batchSize ?? 1024;
    this.length = wasm().subset_count(this.n);
  }

  /** Returns the binary indicator vector at `index` (supports negative indices). */
  at(index: IntLike): BigInt64Array {
    const idx = toI64(index, "index");
    const r = idx < 0n ? this.length + idx : idx;
    ensure(r >= 0n && r < this.length, "subset index out of range");
    return wasm().subset_unrank(new BigUint64Array([r]), this.n, this.order);
  }

  /** Returns the elements of `seq` selected by the subset at `rank`. */
  select(rank: IntLike): T[] {
    const mask = this.at(rank);
    const out: T[] = [];
    for (let i = 0; i < this.n; i++) {
      if (mask[i] === 1n) {
        out.push(this.seq[i]!);
      }
    }
    return out;
  }

  /** Gathers binary indicator rows at arbitrary 64-bit ranks. */
  gather(ranks: RankInput): Matrix {
    return subsetUnrank(ranks, this.n, this.order);
  }

  /** Returns a `(m, n)` binary indicator matrix for ranks `[start, stop)` stepping by `step`. */
  slice(start: IntLike = 0n, stop: IntLike = this.length, step: IntLike = 1n): Matrix {
    const s = toI64(start, "start");
    const e = toI64(stop, "stop");
    const st = toI64(step, "step");
    const startNorm = s < 0n ? (this.length + s < 0n ? 0n : this.length + s) : s > this.length ? this.length : s;
    const stopNorm = e < 0n ? (this.length + e < 0n ? 0n : this.length + e) : e > this.length ? this.length : e;
    return this.gather(rankRange(startNorm, stopNorm, st));
  }

  /** Yields fixed-size `(batch, n)` binary indicator matrices across all `2^n` subsets. */
  *batched(batchSize = this.batchSize): Generator<Matrix, void, unknown> {
    const bs = BigInt(toUsize(batchSize, "batchSize"));
    ensure(bs > 0n, "batchSize must be >= 1");
    for (let start = 0n; start < this.length; start += bs) {
      const stop = start + bs < this.length ? start + bs : this.length;
      yield this.gather(rankRange(start, stop, 1n));
    }
  }

  [Symbol.iterator](): Generator<Matrix, void, unknown> {
    return this.batched(this.batchSize);
  }
}
