import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import {
  CartesianProduct,
  Combinations,
  Subsets,
  arrangementCheck,
  arrangementCount,
  arrangementEnum,
  arrangementRank,
  arrangementSuccessor,
  arrangementUnrank,
  arrangements,
  balSeqCheck,
  balSeqCount,
  balSeqEnum,
  balSeqRank,
  balSeqSuccessor,
  balSeqUnrank,
  balSeqs,
  binom,
  binomExactScalar,
  binomIntExact,
  binomScalar,
  cantorRank,
  cantorUnrank,
  combBoundaryRanks,
  combCheck,
  combCount,
  combEnum,
  combRank,
  combSuccessor,
  combUnrank,
  combs,
  compCheck,
  compCount,
  compEnum,
  compRank,
  compSuccessor,
  compUnrank,
  comps,
  findN,
  getMaxVertex,
  inverseChoose,
  isInitialized,
  mortonRank,
  mortonUnrank,
  mountain,
  multisetCheck,
  multisetCount,
  multisetEnum,
  multisetRank,
  multisetSuccessor,
  multisetUnrank,
  multisets,
  npartCheck,
  npartCount,
  npartEnum,
  npartRank,
  npartSuccessor,
  npartTable,
  npartUnrank,
  nparts,
  pairCheck,
  pairEnum,
  pairSuccessor,
  permCheck,
  permCount,
  permEnum,
  permInv,
  permRank,
  permSuccessor,
  permUnrank,
  perms,
  productCheck,
  productCount,
  productEnum,
  productRank,
  productSuccessor,
  productUnrank,
  products,
  prueferCheck,
  prueferCount,
  prueferEnum,
  prueferRank,
  prueferSuccessor,
  prueferToTree,
  prueferUnrank,
  pruefers,
  rosenbergStrongRank,
  rosenbergStrongUnrank,
  subsetCheck,
  subsetCount,
  subsetEnum,
  subsetRank,
  subsetSuccessor,
  subsetUnrank,
  subsets,
  szudzikRank,
  szudzikUnrank,
  treeCheck,
  treeCount,
  treeToPruefer,
} from "../dist/node.js";
import * as browserEntry from "../dist/browser.js";

function seqRanks(total) {
  const arr = new BigUint64Array(Number(total));
  for (let i = 0; i < arr.length; i++) {
    arr[i] = BigInt(i);
  }
  return arr;
}

test("universal runtime: Node auto-init and browser initSync share the same WASM binary", () => {
  assert.equal(isInitialized(), true);
  const wasmBytes = readFileSync(new URL("../wasm/combin_wasm_bg.wasm", import.meta.url));
  browserEntry.initSync(wasmBytes);
  assert.equal(browserEntry.isInitialized(), true);
  assert.equal(browserEntry.combCount(10, 3), 120n);
});

test("special: binomials, 64-bit BigInt regime, wasm32 usize truncation regression, and inversion", () => {
  assert.equal(binomScalar(10, 3), 120n);
  assert.equal(binomExactScalar(67, 33), 14226520737620288370n);
  assert.throws(() => binomExactScalar(68, 34), /overflow|exceeds u64/i);

  // Critical wasm32 regression test: (2^32 + 5) mod 2^32 === 5 <= 67
  const nBig = (1n << 32n) + 5n;
  const expectedC2 = (nBig * (nBig - 1n)) / 2n;
  assert.equal(binomExactScalar(nBig, 1n), nBig);
  assert.equal(binomExactScalar(nBig, 2n), expectedC2);
  assert.equal(binomScalar(nBig, 2n), expectedC2);
  assert.throws(() => binomExactScalar(nBig, 3n), /exceeds u64/i);

  // Broadcasting
  assert.deepEqual(Array.from(binom([5, 6, 7], 2)), [10n, 15n, 21n]);
  assert.deepEqual(Array.from(binomIntExact(6, [0, 1, 2, 3])), [1n, 6n, 15n, 20n]);

  // findN, getMaxVertex, inverseChoose
  assert.equal(inverseChoose(120n, 3, true), 10n);
  assert.equal(inverseChoose(121n, 3, false), 11n);
  assert.throws(() => inverseChoose(121n, 3, true));
  const lb = findN(120n, 3);
  assert.ok(binomScalar(lb - 1n, 3n) <= 120n);
  assert.equal(getMaxVertex(120n, 3, 20n), 11n);
});

test("cartesian products: lex, colex, gray bijections, successors, and lazy view", () => {
  const dims = [3, 4, 2];
  const total = productCount(dims);
  assert.equal(total, 24n);
  const ranks = seqRanks(total);

  for (const order of ["lex", "colex", "gray"]) {
    const mat = products(dims, { order });
    assert.deepEqual(mat.shape, [24, 3]);
    assert.equal(productCheck(mat, dims), true);
    assert.deepEqual(productRank(mat, dims, { order }), ranks);
    assert.deepEqual(productUnrank(ranks, dims, { order }).data, mat.data);

    const enumRows = Array.from(productEnum(dims, { order })).map((r) => Array.from(r));
    assert.deepEqual(enumRows, mat.toArray());

    let state = new BigInt64Array(dims.length);
    let r = -1n;
    for (let i = 0n; i < total; i++) {
      ({ state, rank: r } = productSuccessor(state, dims, { rank: r, order }));
      assert.equal(r, i);
      assert.deepEqual(Array.from(state), Array.from(mat.row(Number(i))));
    }
  }

  // Gray L1 distance 1 invariant
  const grayMat = products(dims, { order: "gray" });
  for (let i = 0; i < grayMat.rows - 1; i++) {
    const a = grayMat.row(i);
    const b = grayMat.row(i + 1);
    let l1 = 0n;
    for (let j = 0; j < 3; j++) {
      const d = a[j] - b[j];
      l1 += d < 0n ? -d : d;
    }
    assert.equal(l1, 1n);
  }

  // Lazy CartesianProduct view
  const view = new CartesianProduct(
    [
      ["a", "b"],
      [10, 20, 30],
    ],
    { batchSize: 2, order: "lex" },
  );
  assert.equal(view.length, 6n);
  assert.deepEqual(view.at(0), ["a", 10]);
  assert.deepEqual(view.at(-1), ["b", 30]);
  assert.deepEqual(view.slice(1, 4), [
    ["a", 20],
    ["a", 30],
    ["b", 10],
  ]);
  const allBatched = Array.from(view).flat();
  assert.equal(allBatched.length, 6);
});

test("combinations, simplicial boundary, multisets, and large BigInt ranks (> 2^53)", () => {
  const n = 7;
  const k = 3;
  const total = combCount(n, k);
  assert.equal(total, 35n);
  const ranks = seqRanks(total);

  for (const order of ["lex", "colex", "gray"]) {
    const mat = combs(n, k, order);
    assert.deepEqual(mat.shape, [35, 3]);
    for (const row of mat) {
      assert.equal(combCheck(row, n), true);
    }
    assert.deepEqual(combRank(mat, { n, order, isSorted: true }), ranks);
    assert.deepEqual(combUnrank(ranks, k, { n, order }).data, mat.data);
    const enumRows = Array.from(combEnum(n, k, order)).map((r) => Array.from(r));
    assert.deepEqual(enumRows, mat.toArray());
  }

  // Revolving-door Gray single-swap invariant & successors
  const grayCombs = combs(n, k, "gray");
  for (let i = 0; i < grayCombs.rows - 1; i++) {
    const a = new Set(grayCombs.row(i));
    const shared = Array.from(grayCombs.row(i + 1)).filter((v) => a.has(v)).length;
    assert.equal(shared, k - 1);
  }
  for (const order of ["lex", "gray"]) {
    const expected = combs(n, k, order);
    let state = new BigInt64Array(k);
    let r = -1n;
    for (let i = 0n; i < total; i++) {
      ({ state, rank: r } = combSuccessor(state, n, k, { rank: r, order }));
      assert.equal(r, i);
      assert.deepEqual(Array.from(state), Array.from(expected.row(Number(i))));
    }
  }

  // Simplicial boundary operator in lex & colex
  for (const order of ["colex", "lex"]) {
    const faces = combBoundaryRanks(ranks, k, { n, order });
    assert.deepEqual(faces.shape, [35, 3]);
    const simplices = combUnrank(ranks, k, { n, order });
    for (let i = 0; i < simplices.rows; i++) {
      const s = Array.from(simplices.row(i));
      for (let del = 0; del < k; del++) {
        const face = s.filter((_, idx) => idx !== del);
        const expectedRank = combRank(face, { n, order, isSorted: true })[0];
        assert.equal(faces.at(i, del), expectedRank);
      }
    }
  }

  // Large-scale 64-bit BigInt regime > Number.MAX_SAFE_INTEGER (2^53 - 1)
  const bigTotal = combCount(60, 20); // 4_191_844_505_805_495n > 2^51, use C(65, 30) > 2^61
  assert.ok(bigTotal > 0n);
  const hugeTotal = combCount(65, 30);
  assert.ok(hugeTotal > BigInt(Number.MAX_SAFE_INTEGER));
  const probeRank = hugeTotal - 12345678901234567n;
  const unranked = combUnrank(probeRank, 30, { n: 65, order: "lex" });
  assert.equal(combCheck(unranked.row(0), 65), true);
  assert.equal(combRank(unranked, { n: 65, order: "lex", isSorted: true })[0], probeRank);

  // Lazy Combinations view
  const cview = new Combinations(["a", "b", "c", "d", "e"], 3, { batchSize: 4, order: "colex" });
  assert.equal(cview.length, 10n);
  assert.deepEqual(cview.at(0), ["a", "b", "c"]);
  assert.deepEqual(cview.at(-1), ["c", "d", "e"]);
  assert.equal(Array.from(cview).flat().length, 10);

  // Multisets
  const mTotal = multisetCount(5, 3);
  assert.equal(mTotal, 35n);
  const mRanks = seqRanks(mTotal);
  for (const order of ["lex", "colex"]) {
    const mMat = multisets(5, 3, order);
    for (const row of mMat) {
      assert.equal(multisetCheck(row, 5), true);
    }
    assert.deepEqual(multisetRank(mMat, { n: 5, order, isSorted: true }), mRanks);
    assert.deepEqual(multisetUnrank(mRanks, 3, { n: 5, order }).data, mMat.data);
    assert.equal(Array.from(multisetEnum(5, 3, order)).length, 35);
  }
  let ms = new BigInt64Array(3);
  let mr = -1n;
  const mLex = multisets(5, 3, "lex");
  for (let i = 0n; i < mTotal; i++) {
    ({ state: ms, rank: mr } = multisetSuccessor(ms, 5, 3, mr));
    assert.equal(mr, i);
    assert.deepEqual(Array.from(ms), Array.from(mLex.row(Number(i))));
  }
});

test("subsets: lex, colex, gray, size orders, 63-bit BigInt regime, and lazy view", () => {
  const n = 4;
  const total = subsetCount(n);
  assert.equal(total, 16n);
  const ranks = seqRanks(total);

  for (const order of ["lex", "colex", "gray", "size"]) {
    const mat = subsets(n, order);
    assert.deepEqual(mat.shape, [16, 4]);
    assert.equal(subsetCheck(mat), true);
    assert.deepEqual(subsetRank(mat, { order }), ranks);
    assert.deepEqual(subsetUnrank(ranks, n, order).data, mat.data);
    assert.deepEqual(
      Array.from(subsetEnum(n, order)).map((r) => Array.from(r)),
      mat.toArray(),
    );

    let state = new BigInt64Array(n);
    let r = -1n;
    for (let i = 0n; i < total; i++) {
      ({ state, rank: r } = subsetSuccessor(state, { rank: r, order }));
      assert.equal(r, i);
      assert.deepEqual(Array.from(state), Array.from(mat.row(Number(i))));
    }
  }

  // Size order non-decreasing cardinalities
  const sizeMat = subsets(n, "size");
  const cards = sizeMat.toArray().map((row) => row.reduce((a, b) => a + b, 0n));
  for (let i = 0; i < cards.length - 1; i++) {
    assert.ok(cards[i] <= cards[i + 1]);
  }
  assert.equal(cards[0], 0n);
  assert.equal(cards[cards.length - 1], BigInt(n));

  // Large 63-bit subset rank round-trip (> 2^53)
  assert.equal(subsetCount(63), 1n << 63n);
  const bigSubsetRank = (1n << 60n) + 987654321012345n;
  for (const order of ["lex", "colex", "gray", "size"]) {
    const row = subsetUnrank(bigSubsetRank, 63, order);
    assert.equal(subsetRank(row, { order })[0], bigSubsetRank);
  }

  // Lazy Subsets view
  const sview = new Subsets(["a", "b", "c"], { batchSize: 3, order: "gray" });
  assert.equal(sview.length, 8n);
  assert.deepEqual(Array.from(sview.at(0)), [0n, 0n, 0n]);
  assert.deepEqual(sview.select(1), ["c"]);
  assert.deepEqual(sview.slice(1, 4).shape, [3, 3]);
});

test("permutations & k-arrangements: bijections, SJT Gray, 20! BigInt regime, and inverses", () => {
  const n = 4;
  const total = permCount(n);
  assert.equal(total, 24n);
  const ranks = seqRanks(total);

  for (const order of ["lex", "gray"]) {
    const mat = perms(n, order);
    assert.deepEqual(mat.shape, [24, 4]);
    for (const row of mat) {
      assert.equal(permCheck(row), true);
    }
    assert.deepEqual(permRank(mat, { order }), ranks);
    assert.deepEqual(permUnrank(ranks, n, order).data, mat.data);
    assert.equal(Array.from(permEnum(n, order)).length, 24);

    let state = new BigInt64Array(n);
    let r = -1n;
    for (let i = 0n; i < total; i++) {
      ({ state, rank: r } = permSuccessor(state, { rank: r, order }));
      assert.equal(r, i);
      assert.deepEqual(Array.from(state), Array.from(mat.row(Number(i))));
    }
  }

  // Inverse involution
  const lexPerms = perms(n, "lex");
  const invs = permInv(lexPerms);
  assert.deepEqual(permInv(invs).data, lexPerms.data);

  // 20! > 2^61 exact BigInt round-trip
  assert.equal(permCount(20), 2432902008176640000n);
  const bigPermRank = 2000000000000000000n;
  for (const order of ["lex", "gray"]) {
    const p20 = permUnrank(bigPermRank, 20, order);
    assert.equal(permCheck(p20.row(0)), true);
    assert.equal(permRank(p20, { order })[0], bigPermRank);
  }

  // k-Arrangements
  const aTotal = arrangementCount(5, 3);
  assert.equal(aTotal, 60n);
  const aRanks = seqRanks(aTotal);
  const aMat = arrangements(5, 3);
  for (const row of aMat) {
    assert.equal(arrangementCheck(row, 5, 3), true);
  }
  assert.deepEqual(arrangementRank(aMat, 5), aRanks);
  assert.deepEqual(arrangementUnrank(aRanks, 5, 3).data, aMat.data);
  assert.equal(Array.from(arrangementEnum(5, 3)).length, 60);

  let aState = new BigInt64Array(3);
  let ar = -1n;
  for (let i = 0n; i < aTotal; i++) {
    ({ state: aState, rank: ar } = arrangementSuccessor(aState, 5, { k: 3, rank: ar }));
    assert.equal(ar, i);
    assert.deepEqual(Array.from(aState), Array.from(aMat.row(Number(i))));
  }
});

test("partitions, balanced sequences, compositions, trees/Prüfer, and pairing/Morton", () => {
  // Partitions
  const T = npartTable(6, 3);
  assert.deepEqual(T.shape, [7, 4]);
  assert.equal(T.at(6, 3), 3n);
  assert.equal(npartCount(8, 3), 5n);
  const parts = nparts(8, 3);
  assert.deepEqual(npartRank(parts, 8, 3), seqRanks(5n));
  assert.deepEqual(npartUnrank(seqRanks(5n), 8, 3).data, parts.data);
  assert.equal(Array.from(npartEnum(8, 3)).length, 5);
  let pa = new BigInt64Array(3);
  let pr = -1n;
  for (let i = 0n; i < 5n; i++) {
    ({ state: pa, rank: pr } = npartSuccessor(pa, 8, 3, pr));
    assert.equal(pr, i);
    assert.equal(npartCheck(pa, 8, 3), true);
  }

  // Balanced sequences (Catalan)
  assert.equal(mountain(3, 6, 0), 1n);
  assert.equal(balSeqCount(4), 14n);
  const bseqs = balSeqs(4);
  assert.deepEqual(balSeqRank(bseqs, 4), seqRanks(14n));
  assert.deepEqual(balSeqUnrank(seqRanks(14n), 4).data, bseqs.data);
  assert.equal(Array.from(balSeqEnum(4)).length, 14);
  let bs = new BigInt64Array(8);
  let br = -1n;
  for (let i = 0n; i < 14n; i++) {
    ({ state: bs, rank: br } = balSeqSuccessor(bs, { rank: br, n: 4 }));
    assert.equal(br, i);
    assert.equal(balSeqCheck(bs, 4), true);
  }

  // Compositions
  assert.equal(compCount(6, 3), 28n);
  for (const order of ["lex", "colex"]) {
    const cs = comps(6, 3, order);
    assert.deepEqual(compRank(cs, 6, { order }), seqRanks(28n));
    assert.deepEqual(compUnrank(seqRanks(28n), 6, 3, order).data, cs.data);
    assert.equal(Array.from(compEnum(6, 3, order)).length, 28);
  }
  let cState = new BigInt64Array(3);
  let cr = -1n;
  for (let i = 0n; i < 28n; i++) {
    ({ state: cState, rank: cr } = compSuccessor(cState, 6, { k: 3, rank: cr }));
    assert.equal(cr, i);
    assert.equal(compCheck(cState, 6, 3), true);
  }

  // Trees & Prüfer sequences
  assert.equal(treeCount(4), 16n);
  assert.equal(prueferCount(4), 16n);
  assert.equal(prueferUnrank(0, 2), null);
  const pMat = pruefers(4);
  assert.deepEqual(prueferRank(pMat), seqRanks(16n));
  assert.deepEqual(prueferUnrank(seqRanks(16n), 4).data, pMat.data);
  assert.equal(Array.from(prueferEnum(4)).length, 16);
  for (const p of pMat) {
    assert.equal(prueferCheck(p), true);
    const edges = prueferToTree(p);
    assert.equal(treeCheck(edges), true);
    assert.deepEqual(Array.from(treeToPruefer(edges)), Array.from(p));
  }
  let pState = new BigInt64Array(2);
  let pRank = -1n;
  for (let i = 0n; i < 16n; i++) {
    ({ state: pState, rank: pRank } = prueferSuccessor(pState, pRank));
    assert.equal(pRank, i);
  }

  // Pairing functions & 64-bit Morton codes
  const pRanks = seqRanks(200n);
  for (const [rankFn, unrankFn, method] of [
    [cantorRank, cantorUnrank, "cantor"],
    [szudzikRank, szudzikUnrank, "szudzik"],
    [rosenbergStrongRank, rosenbergStrongUnrank, "rosenberg_strong"],
    [mortonRank, mortonUnrank, "morton"],
  ]) {
    const coords = unrankFn(pRanks);
    assert.equal(pairCheck(coords, method), true);
    assert.deepEqual(rankFn(coords), pRanks);
    let pair = new BigInt64Array(2);
    let r = -1n;
    for (let i = 0n; i < 10n; i++) {
      ({ state: pair, rank: r } = pairSuccessor(pair, { rank: r, method }));
      assert.equal(r, i);
    }
    assert.equal(Array.from(pairEnum({ method, stop: 10 })).length, 10);
  }

  // Full 64-bit Morton boundary (u32::MAX, u32::MAX) <-> u64::MAX
  const max32 = 0xffff_ffffn;
  const max64 = 0xffff_ffff_ffff_ffffn;
  assert.equal(mortonRank([max32, max32])[0], max64);
  assert.deepEqual(Array.from(mortonUnrank(max64).row(0)), [max32, max32]);
});
