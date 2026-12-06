/** Shared conversion, validation, and rank-iteration utilities for the TypeScript wrapper. */

import type { SuccessorResult } from "../wasm/combin_wasm.js";
import {
  Matrix,
  type IntLike,
  type IntMatrixLike,
  type IntVectorLike,
  type RankInput,
  type SuccessorStep,
} from "./types.js";

const MAX_U64 = (1n << 64n) - 1n;
const MIN_I64 = -(1n << 63n);
const MAX_I64 = (1n << 63n) - 1n;

export function ensure(condition: boolean, msg: string): asserts condition {
  if (!condition) {
    throw new RangeError(msg);
  }
}

export function toUsize(value: IntLike, name = "value"): number {
  const n = typeof value === "bigint" ? Number(value) : value;
  ensure(
    Number.isInteger(n) && n >= 0 && n <= 0xffff_ffff,
    `${name} must be a non-negative 32-bit integer`,
  );
  return n;
}

export function toI64(value: IntLike, name = "value"): bigint {
  if (typeof value === "bigint") {
    ensure(value >= MIN_I64 && value <= MAX_I64, `${name} exceeds signed 64-bit range`);
    return value;
  }
  ensure(Number.isSafeInteger(value), `${name} must be a safe integer or bigint`);
  return BigInt(value);
}

export function toU64(value: IntLike, name = "rank"): bigint {
  if (typeof value === "bigint") {
    ensure(value >= 0n && value <= MAX_U64, `${name} exceeds unsigned 64-bit range`);
    return value;
  }
  ensure(
    Number.isSafeInteger(value) && value >= 0,
    `${name} must be a non-negative safe integer or bigint`,
  );
  return BigInt(value);
}

export function toBigInt64Array(input: IntVectorLike): BigInt64Array {
  if (input instanceof BigInt64Array) {
    return input;
  }
  const len = input.length;
  const out = new BigInt64Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = toI64(input[i]!, "element");
  }
  return out;
}

export function toBigUint64Array(input: RankInput): BigUint64Array {
  if (typeof input === "number" || typeof input === "bigint") {
    const out = new BigUint64Array(1);
    out[0] = toU64(input, "rank");
    return out;
  }
  if (input instanceof BigUint64Array) {
    return input;
  }
  const len = input.length;
  const out = new BigUint64Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = toU64(input[i]!, "rank");
  }
  return out;
}

function isVectorLike(x: unknown): x is IntVectorLike {
  return (
    ArrayBuffer.isView(x) ||
    (Array.isArray(x) && (x.length === 0 || typeof x[0] === "number" || typeof x[0] === "bigint"))
  );
}

/**
 * Normalizes a 1D vector, nested 2D array, or `Matrix` into a flat `BigInt64Array` plus `(rows, cols)`.
 */
export function normalizeMatrix(
  input: IntMatrixLike,
  expectedCols?: number,
): { data: BigInt64Array; rows: number; cols: number } {
  if (input instanceof Matrix) {
    if (expectedCols !== undefined) {
      ensure(input.cols === expectedCols, `expected ${expectedCols} columns, got ${input.cols}`);
    }
    return { data: input.data, rows: input.rows, cols: input.cols };
  }
  if (isVectorLike(input)) {
    const flat = toBigInt64Array(input);
    if (expectedCols !== undefined) {
      if (expectedCols === 0) {
        ensure(flat.length === 0, "expected 0 columns");
        return { data: flat, rows: 0, cols: 0 };
      }
      ensure(
        flat.length % expectedCols === 0,
        `flat input length ${flat.length} must be divisible by ${expectedCols}`,
      );
      return { data: flat, rows: flat.length / expectedCols, cols: expectedCols };
    }
    return { data: flat, rows: 1, cols: flat.length };
  }
  const rowsArr = input as readonly IntVectorLike[];
  const rows = rowsArr.length;
  if (rows === 0) {
    return { data: new BigInt64Array(0), rows: 0, cols: expectedCols ?? 0 };
  }
  const cols = expectedCols ?? rowsArr[0]!.length;
  const data = new BigInt64Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    const row = rowsArr[r]!;
    ensure(row.length === cols, `inconsistent row width at row ${r} (expected ${cols})`);
    const offset = r * cols;
    for (let c = 0; c < cols; c++) {
      data[offset + c] = toI64(row[c]!, "element");
    }
  }
  return { data, rows, cols };
}

/** Extracts `(state, rank)` from a WASM `SuccessorResult` handle and immediately frees it. */
export function consumeSuccessor(handle: SuccessorResult): SuccessorStep {
  try {
    const rank = handle.rank;
    const state = handle.take_state();
    return { state, rank };
  } finally {
    handle.free();
  }
}

/** Generates consecutive 64-bit unsigned ranks `[start, stop)` stepping by `step`. */
export function rankRange(start: bigint, stop: bigint, step = 1n): BigUint64Array {
  ensure(step !== 0n, "slice step cannot be zero");
  const count =
    step > 0n
      ? stop > start
        ? (stop - start + step - 1n) / step
        : 0n
      : start > stop
        ? (start - stop - step - 1n) / -step
        : 0n;
  const len = toUsize(count, "range length");
  const out = new BigUint64Array(len);
  let cur = start;
  for (let i = 0; i < len; i++) {
    out[i] = cur;
    cur += step;
  }
  return out;
}

/** Lazily yields each unranked element for `r = 0n .. total - 1n`. */
export function* enumRanks(
  total: bigint,
  unrankOne: (r: bigint) => BigInt64Array,
): Generator<BigInt64Array, void, unknown> {
  for (let r = 0n; r < total; r++) {
    yield unrankOne(r);
  }
}
