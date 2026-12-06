/** Bijective pairing functions (`N^2 <-> N`) and 2D 64-bit Morton (Z-order) space-filling curves. */

import { wasm } from "./runtime.js";
import {
  Matrix,
  type IntLike,
  type IntMatrixLike,
  type IntVectorLike,
  type PairingMethod,
  type RankInput,
  type SuccessorStep,
} from "./types.js";
import {
  consumeSuccessor,
  normalizeMatrix,
  toBigInt64Array,
  toBigUint64Array,
  toI64,
  toU64,
} from "./utility.js";

/** Checks whether one or more 2D coordinate pairs `(x, y)` lie in the valid domain of `method`. */
export function pairCheck(pairs: IntMatrixLike, method: PairingMethod = "cantor"): boolean {
  try {
    const { data, rows, cols } = normalizeMatrix(pairs, 2);
    if (rows === 0 || cols !== 2) {
      return false;
    }
    return wasm().pair_check(data, rows, method === "morton");
  } catch {
    return false;
  }
}

/** Ranks one or more 2D non-negative pairs `(x, y)` under the chosen pairing `method`. */
export function pairRank(pairs: IntMatrixLike, method: PairingMethod = "cantor"): BigUint64Array {
  const { data } = normalizeMatrix(pairs, 2);
  return wasm().pair_rank(data, method);
}

/** Unranks one or more 64-bit unsigned ranks into `(m, 2)` coordinate pairs under `method`. */
export function pairUnrank(ranks: RankInput, method: PairingMethod = "cantor"): Matrix {
  const rArr = toBigUint64Array(ranks);
  const flat = wasm().pair_unrank(rArr, method);
  return new Matrix(flat, rArr.length, 2);
}

/** Advances a 2D pair `(x, y)` along a pairing curve (`rank = -1n` initializes to `[0, 0]`). */
export function pairSuccessor(
  pair: IntVectorLike,
  options?: { rank?: IntLike; method?: PairingMethod },
): SuccessorStep {
  return consumeSuccessor(
    wasm().pair_successor(
      toBigInt64Array(pair),
      toI64(options?.rank ?? 0n, "rank"),
      options?.method ?? "cantor",
    ),
  );
}

/** Lazily enumerates 2D lattice pairs `(x, y)` along the chosen pairing curve. */
export function* pairEnum(
  options?: { method?: PairingMethod; stop?: IntLike },
): Generator<BigInt64Array, void, unknown> {
  const method = options?.method ?? "cantor";
  const stop = options?.stop !== undefined ? toU64(options.stop, "stop") : undefined;
  for (let r = 0n; stop === undefined || r < stop; r++) {
    yield wasm().pair_unrank(new BigUint64Array([r]), method);
  }
}

/** Ranks 2D pairs using Cantor's triangular diagonal pairing function. */
export function cantorRank(pairs: IntMatrixLike): BigUint64Array {
  return pairRank(pairs, "cantor");
}

/** Unranks 64-bit ranks using Cantor's inverse pairing function. */
export function cantorUnrank(ranks: RankInput): Matrix {
  return pairUnrank(ranks, "cantor");
}

/** Ranks 2D pairs using Szudzik's square-shell pairing function. */
export function szudzikRank(pairs: IntMatrixLike): BigUint64Array {
  return pairRank(pairs, "szudzik");
}

/** Unranks 64-bit ranks using Szudzik's inverse pairing function. */
export function szudzikUnrank(ranks: RankInput): Matrix {
  return pairUnrank(ranks, "szudzik");
}

/** Ranks 2D pairs using the continuous Rosenberg-Strong square-shell pairing function. */
export function rosenbergStrongRank(pairs: IntMatrixLike): BigUint64Array {
  return pairRank(pairs, "rosenberg_strong");
}

/** Unranks 64-bit ranks using the inverse Rosenberg-Strong pairing function. */
export function rosenbergStrongUnrank(ranks: RankInput): Matrix {
  return pairUnrank(ranks, "rosenberg_strong");
}

/** Encodes 2D 32-bit unsigned coordinates `(x, y)` into 64-bit Morton (Z-order) codes. */
export function mortonRank(pairs: IntMatrixLike): BigUint64Array {
  return pairRank(pairs, "morton");
}

/** Decodes 64-bit Morton (Z-order) codes back into 2D coordinate pairs `(x, y)`. */
export function mortonUnrank(ranks: RankInput): Matrix {
  return pairUnrank(ranks, "morton");
}
