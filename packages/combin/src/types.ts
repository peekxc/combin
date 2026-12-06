/** Canonical integer scalar, vector, matrix, and ordering types for `combin`. */

export type IntLike = number | bigint;

export type IntVectorLike =
  | BigInt64Array
  | BigUint64Array
  | Int32Array
  | Uint32Array
  | Int16Array
  | Uint16Array
  | Int8Array
  | Uint8Array
  | readonly IntLike[];

export type IntMatrixLike = Matrix | IntVectorLike | readonly IntVectorLike[];

export type RankInput = IntLike | IntVectorLike;

export type CombOrder = "lex" | "colex" | "gray";
export type MultisetOrder = "lex" | "colex";
export type ProductOrder = "lex" | "colex" | "gray";
export type SubsetOrder = "lex" | "colex" | "gray" | "size";
export type PermOrder = "lex" | "gray";
export type CompOrder = "lex" | "colex";
export type PairingMethod = "cantor" | "szudzik" | "rosenberg_strong" | "morton";

export interface SuccessorStep {
  readonly state: BigInt64Array;
  readonly rank: bigint;
}

/**
 * Row-major 2D signed 64-bit integer matrix backed by a flat `BigInt64Array`.
 *
 * This class provides zero-copy row slicing (`row(i)` and iteration), random access (`at(r, c)`),
 * and ergonomic conversions to nested `bigint[][]` or `number[][]` arrays.
 */
export class Matrix implements Iterable<BigInt64Array> {
  readonly data: BigInt64Array;
  readonly rows: number;
  readonly cols: number;

  constructor(data: BigInt64Array, rows: number, cols: number) {
    if (rows < 0 || cols < 0 || rows * cols !== data.length) {
      throw new RangeError(
        `Matrix shape (${rows}, ${cols}) does not match buffer length ${data.length}`,
      );
    }
    this.data = data;
    this.rows = rows;
    this.cols = cols;
  }

  get shape(): readonly [number, number] {
    return [this.rows, this.cols];
  }

  /** Returns a zero-copy `BigInt64Array` view of row `i` (supports negative indices). */
  row(i: number): BigInt64Array {
    const idx = i < 0 ? this.rows + i : i;
    if (idx < 0 || idx >= this.rows) {
      throw new RangeError(`Row index ${i} out of bounds for ${this.rows} rows`);
    }
    const start = idx * this.cols;
    return this.data.subarray(start, start + this.cols);
  }

  /** Returns the signed 64-bit element at `(r, c)`. */
  at(r: number, c: number): bigint {
    const ri = r < 0 ? this.rows + r : r;
    const ci = c < 0 ? this.cols + c : c;
    if (ri < 0 || ri >= this.rows || ci < 0 || ci >= this.cols) {
      throw new RangeError(
        `Index (${r}, ${c}) out of bounds for shape (${this.rows}, ${this.cols})`,
      );
    }
    return this.data[ri * this.cols + ci]!;
  }

  /** Materializes the matrix as nested `bigint[][]` rows. */
  toArray(): bigint[][] {
    const out: bigint[][] = new Array(this.rows);
    for (let r = 0; r < this.rows; r++) {
      const start = r * this.cols;
      const row: bigint[] = new Array(this.cols);
      for (let c = 0; c < this.cols; c++) {
        row[c] = this.data[start + c]!;
      }
      out[r] = row;
    }
    return out;
  }

  /** Materializes the matrix as nested `number[][]` rows (checked for safe integer range). */
  toNumberArray(): number[][] {
    const out: number[][] = new Array(this.rows);
    for (let r = 0; r < this.rows; r++) {
      const start = r * this.cols;
      const row: number[] = new Array(this.cols);
      for (let c = 0; c < this.cols; c++) {
        const v = this.data[start + c]!;
        if (v < BigInt(Number.MIN_SAFE_INTEGER) || v > BigInt(Number.MAX_SAFE_INTEGER)) {
          throw new RangeError(`Value ${v} exceeds JavaScript safe integer range`);
        }
        row[c] = Number(v);
      }
      out[r] = row;
    }
    return out;
  }

  *[Symbol.iterator](): Iterator<BigInt64Array> {
    for (let r = 0; r < this.rows; r++) {
      const start = r * this.cols;
      yield this.data.subarray(start, start + this.cols);
    }
  }
}

/**
 * Row-major 2D unsigned 64-bit integer matrix backed by a flat `BigUint64Array`.
 *
 * Used for rank-valued matrices such as simplicial boundary face ranks.
 */
export class UIntMatrix implements Iterable<BigUint64Array> {
  readonly data: BigUint64Array;
  readonly rows: number;
  readonly cols: number;

  constructor(data: BigUint64Array, rows: number, cols: number) {
    if (rows < 0 || cols < 0 || rows * cols !== data.length) {
      throw new RangeError(
        `UIntMatrix shape (${rows}, ${cols}) does not match buffer length ${data.length}`,
      );
    }
    this.data = data;
    this.rows = rows;
    this.cols = cols;
  }

  get shape(): readonly [number, number] {
    return [this.rows, this.cols];
  }

  /** Returns a zero-copy `BigUint64Array` view of row `i` (supports negative indices). */
  row(i: number): BigUint64Array {
    const idx = i < 0 ? this.rows + i : i;
    if (idx < 0 || idx >= this.rows) {
      throw new RangeError(`Row index ${i} out of bounds for ${this.rows} rows`);
    }
    const start = idx * this.cols;
    return this.data.subarray(start, start + this.cols);
  }

  /** Returns the unsigned 64-bit element at `(r, c)`. */
  at(r: number, c: number): bigint {
    const ri = r < 0 ? this.rows + r : r;
    const ci = c < 0 ? this.cols + c : c;
    if (ri < 0 || ri >= this.rows || ci < 0 || ci >= this.cols) {
      throw new RangeError(
        `Index (${r}, ${c}) out of bounds for shape (${this.rows}, ${this.cols})`,
      );
    }
    return this.data[ri * this.cols + ci]!;
  }

  /** Materializes the matrix as nested `bigint[][]` rows. */
  toArray(): bigint[][] {
    const out: bigint[][] = new Array(this.rows);
    for (let r = 0; r < this.rows; r++) {
      const start = r * this.cols;
      const row: bigint[] = new Array(this.cols);
      for (let c = 0; c < this.cols; c++) {
        row[c] = this.data[start + c]!;
      }
      out[r] = row;
    }
    return out;
  }

  *[Symbol.iterator](): Iterator<BigUint64Array> {
    for (let r = 0; r < this.rows; r++) {
      const start = r * this.cols;
      yield this.data.subarray(start, start + this.cols);
    }
  }
}
