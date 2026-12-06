/** Exact 64-bit binomial coefficients, analytical lower bounds, and binomial inversion. */

import { wasm } from "./runtime.js";
import type { IntLike, IntVectorLike } from "./types.js";
import { ensure, toBigInt64Array, toI64, toU64, toUsize } from "./utility.js";

function broadcast1D(
  n: IntLike | IntVectorLike,
  k: IntLike | IntVectorLike,
): { ns: BigInt64Array; ks: BigInt64Array; isScalar: boolean } {
  const nScalar = typeof n === "number" || typeof n === "bigint";
  const kScalar = typeof k === "number" || typeof k === "bigint";
  if (nScalar && kScalar) {
    return {
      ns: new BigInt64Array([toI64(n, "n")]),
      ks: new BigInt64Array([toI64(k, "k")]),
      isScalar: true,
    };
  }
  const nArr = nScalar ? null : toBigInt64Array(n);
  const kArr = kScalar ? null : toBigInt64Array(k);
  if (nArr !== null && kArr !== null) {
    ensure(
      nArr.length === kArr.length || nArr.length === 1 || kArr.length === 1,
      "n and k arrays must have equal length or length 1 for broadcasting",
    );
    const len = Math.max(nArr.length, kArr.length);
    const ns = nArr.length === len ? nArr : new BigInt64Array(len).fill(nArr[0]!);
    const ks = kArr.length === len ? kArr : new BigInt64Array(len).fill(kArr[0]!);
    return { ns, ks, isScalar: false };
  }
  if (nArr !== null) {
    const ks = new BigInt64Array(nArr.length).fill(toI64(k as IntLike, "k"));
    return { ns: nArr, ks, isScalar: false };
  }
  const ns = new BigInt64Array(kArr!.length).fill(toI64(n as IntLike, "n"));
  return { ns, ks: kArr!, isScalar: false };
}

/**
 * Computes the scalar binomial coefficient $\binom{n}{k}$ with wrapping `u64` semantics.
 *
 * @param n Numerator integer.
 * @param k Denominator integer.
 * @returns Exact value for $n \le 67$ or any result fitting in `u64`.
 */
export function binomScalar(n: IntLike, k: IntLike): bigint {
  return wasm().binom_scalar(toI64(n, "n"), toI64(k, "k"));
}

/**
 * Computes the exact scalar binomial coefficient $\binom{n}{k}$ with explicit 64-bit overflow detection.
 *
 * @param n Numerator integer.
 * @param k Denominator integer.
 * @returns Exact `u64` binomial coefficient as a `bigint` (throws on overflow).
 */
export function binomExactScalar(n: IntLike, k: IntLike): bigint {
  return wasm().binom_exact_scalar(toI64(n, "n"), toI64(k, "k"));
}

/**
 * Computes broadcasted 1D binomial coefficients $\binom{n}{k}$ in 64-bit unsigned arithmetic.
 *
 * @param n Scalar or 1D sequence of numerators.
 * @param k Scalar or 1D sequence of denominators.
 * @returns Broadcasted `BigUint64Array` of binomial coefficients.
 */
export function binom(n: IntLike | IntVectorLike, k: IntLike | IntVectorLike): BigUint64Array {
  const { ns, ks } = broadcast1D(n, k);
  return wasm().binom_1d(ns, ks);
}

/**
 * Computes broadcasted 1D exact binomial coefficients $\binom{n}{k}$, throwing on `u64` overflow.
 *
 * @param n Scalar or 1D sequence of numerators.
 * @param k Scalar or 1D sequence of denominators.
 * @returns Broadcasted `BigUint64Array` of exact binomial coefficients.
 */
export function binomIntExact(
  n: IntLike | IntVectorLike,
  k: IntLike | IntVectorLike,
): BigUint64Array {
  const { ns, ks } = broadcast1D(n, k);
  return wasm().binom_exact_1d(ns, ks);
}

/**
 * Computes an analytical $O(1)$ lower bound $n$ satisfying $\binom{n - 1}{k} \le r < \binom{n}{k}$.
 *
 * @param r Target binomial threshold or rank.
 * @param k Subset cardinality.
 * @returns Lower bound $n$ as a `bigint`.
 */
export function findN(r: IntLike, k: IntLike): bigint {
  return wasm().find_n(toU64(r, "r"), toUsize(k, "k"));
}

/**
 * Finds the smallest vertex index $w$ satisfying $\binom{w}{m} > r$.
 *
 * @param r Target rank threshold.
 * @param m Subset cardinality.
 * @param n Upper vertex bound.
 * @param options Optional analytical lower-bound flag (`useLb`) and linear probe count (`cVal`).
 * @returns Smallest vertex index $w$ as a `bigint`.
 */
export function getMaxVertex(
  r: IntLike,
  m: IntLike,
  n: IntLike,
  options?: { useLb?: boolean; cVal?: IntLike },
): bigint {
  return wasm().get_max_vertex(
    toU64(r, "r"),
    toUsize(m, "m"),
    toU64(n, "n"),
    options?.useLb ?? true,
    toU64(options?.cVal ?? 0n, "cVal"),
  );
}

/**
 * Inverts $\binom{n}{k} = x$ (or finds the smallest $n$ with $\binom{n}{k} \ge x$ when `exact` is `false`).
 *
 * @param x Non-negative target binomial value.
 * @param k Subset cardinality (`k >= 1`).
 * @param exact When `true`, throw if `x` is not an exact binomial coefficient.
 * @returns Ground-set size $n$ as a `bigint`.
 */
export function inverseChoose(x: IntLike, k: IntLike, exact = true): bigint {
  return wasm().inverse_choose(toU64(x, "x"), toUsize(k, "k"), exact);
}
