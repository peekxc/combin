/** Interactive WASM + lazily loaded Pyodide playground mirroring the 7 Quickstart examples. */

import {
  init,
  CartesianProduct,
  Combinations,
  Subsets,
  productCount,
  productRank,
  productUnrank,
  combCount,
  combRank,
  combUnrank,
  subsetCount,
  subsetRank,
  subsetUnrank,
  permCount,
  permRank,
  permUnrank,
  npartCount,
  npartRank,
  npartUnrank,
  balSeqCount,
  balSeqRank,
  balSeqUnrank,
  compCount,
  compRank,
  compUnrank,
} from "../assets/combin/dist/browser.js";

const PYODIDE_INDEX = "https://cdn.jsdelivr.net/pyodide/v0.27.4/full/";

let wasmReady = null;
let pyodideReady = null;

function ensureWasm() {
  if (!wasmReady) wasmReady = init();
  return wasmReady;
}

const PY_SHIM = `
import sys, types
import numpy as np
import _combin_wasm as _w

def _u64_list(ranks):
    arr = np.atleast_1d(np.asarray(ranks))
    return [str(int(v)) for v in arr.ravel()]

def _to_u64(res, scalar):
    vals = [int(x) for x in res.to_py()]
    return vals[0] if scalar else np.array(vals, dtype=np.uint64)

def _to_i64(res, scalar):
    arr = np.asarray(res.to_py(), dtype=np.int64)
    return arr[0] if scalar else arr

def _norm_2d(items):
    arr = np.asarray(items, dtype=np.int64)
    return np.atleast_2d(arr).tolist(), arr.ndim <= 1

class _View:
    def __init__(self, total, unrank_fn):
        self._total = int(total)
        self._unrank = unrank_fn
    def __len__(self):
        return self._total
    def __getitem__(self, key):
        if isinstance(key, slice):
            idx = list(range(*key.indices(self._total)))
            return self._unrank(idx)
        r = key + self._total if key < 0 else key
        return self._unrank(int(r))

def product_count(dims):
    return int(_w.productCount([int(d) for d in dims]))

def product_unrank(ranks, dims, order="lex"):
    scalar = np.ndim(ranks) == 0
    return _to_i64(_w.productUnrank(_u64_list(ranks), [int(d) for d in dims], order), scalar)

def product_rank(tuples, dims, order="lex"):
    rows, scalar = _norm_2d(tuples)
    return _to_u64(_w.productRank(rows, [int(d) for d in dims], order), scalar)

class CartesianProduct(_View):
    def __init__(self, *seqs, order="lex"):
        dims = [len(s) for s in seqs]
        super().__init__(product_count(dims), lambda r: product_unrank(r, dims, order))

def comb_count(n, k):
    return int(_w.combCount(int(n), int(k)))

def comb_unrank(ranks, k, n=None, order="colex"):
    scalar = np.ndim(ranks) == 0
    return _to_i64(_w.combUnrank(_u64_list(ranks), int(k), -1 if n is None else int(n), order), scalar)

def comb_rank(items, n=None, order="colex"):
    rows, scalar = _norm_2d(items)
    return _to_u64(_w.combRank(rows, -1 if n is None else int(n), order), scalar)

class Combinations(_View):
    def __init__(self, n, k, order="colex"):
        super().__init__(comb_count(n, k), lambda r: comb_unrank(r, k=k, n=n, order=order))

def subset_count(n):
    return int(_w.subsetCount(int(n)))

def subset_unrank(ranks, n, order="lex"):
    scalar = np.ndim(ranks) == 0
    return _to_i64(_w.subsetUnrank(_u64_list(ranks), int(n), order), scalar)

def subset_rank(items, order="lex"):
    rows, scalar = _norm_2d(items)
    return _to_u64(_w.subsetRank(rows, order), scalar)

class Subsets(_View):
    def __init__(self, n, order="lex"):
        super().__init__(subset_count(n), lambda r: subset_unrank(r, n=n, order=order))

def perm_count(n):
    return int(_w.permCount(int(n)))

def perm_unrank(ranks, n, order="lex"):
    scalar = np.ndim(ranks) == 0
    return _to_i64(_w.permUnrank(_u64_list(ranks), int(n), order), scalar)

def perm_rank(items, order="lex"):
    rows, scalar = _norm_2d(items)
    return _to_u64(_w.permRank(rows, order), scalar)

class Permutations(_View):
    def __init__(self, n, order="lex"):
        super().__init__(perm_count(n), lambda r: perm_unrank(r, n=n, order=order))

def npart_count(n, npart):
    return int(_w.npartCount(int(n), int(npart)))

def npart_unrank(ranks, n, npart):
    scalar = np.ndim(ranks) == 0
    return _to_i64(_w.npartUnrank(_u64_list(ranks), int(n), int(npart)), scalar)

def npart_rank(items, n, npart):
    rows, scalar = _norm_2d(items)
    return _to_u64(_w.npartRank(rows, int(n), int(npart)), scalar)

class Partitions(_View):
    def __init__(self, n, k):
        super().__init__(npart_count(n, k), lambda r: npart_unrank(r, n, k))

def bal_seq_count(n):
    return int(_w.balSeqCount(int(n)))

def bal_seq_unrank(ranks, n):
    scalar = np.ndim(ranks) == 0
    return _to_i64(_w.balSeqUnrank(_u64_list(ranks), int(n)), scalar)

def bal_seq_rank(items, n):
    rows, scalar = _norm_2d(items)
    return _to_u64(_w.balSeqRank(rows, int(n)), scalar)

class BalancedSequences(_View):
    def __init__(self, n):
        super().__init__(bal_seq_count(n), lambda r: bal_seq_unrank(r, n=n))

def comp_count(n, k):
    return int(_w.compCount(int(n), int(k)))

def comp_unrank(ranks, n, k, order="lex"):
    scalar = np.ndim(ranks) == 0
    return _to_i64(_w.compUnrank(_u64_list(ranks), int(n), int(k), order), scalar)

def comp_rank(items, n, order="lex"):
    rows, scalar = _norm_2d(items)
    return _to_u64(_w.compRank(rows, int(n), order), scalar)

class Compositions(_View):
    def __init__(self, n, k, order="lex"):
        super().__init__(comp_count(n, k), lambda r: comp_unrank(r, n=n, k=k, order=order))

_mod = types.ModuleType("combin")
for _name in (
    "CartesianProduct", "Combinations", "Subsets", "Permutations",
    "Partitions", "BalancedSequences", "Compositions",
    "product_count", "product_rank", "product_unrank",
    "comb_count", "comb_rank", "comb_unrank",
    "subset_count", "subset_rank", "subset_unrank",
    "perm_count", "perm_rank", "perm_unrank",
    "npart_count", "npart_rank", "npart_unrank",
    "bal_seq_count", "bal_seq_rank", "bal_seq_unrank",
    "comp_count", "comp_rank", "comp_unrank",
):
    setattr(_mod, _name, globals()[_name])
sys.modules["combin"] = _mod
`;

function createWasmBridge() {
  const toRanks = (pyList) => Array.from(pyList.toJs(), (s) => BigInt(s));
  const toRows = (pyList) => pyList.toJs({ create_proxies: false });
  const toStrs = (u64) => Array.from(u64, (v) => v.toString());
  return {
    productCount: (dims) => productCount(toRows(dims)).toString(),
    productUnrank: (ranks, dims, order) =>
      productUnrank(toRanks(ranks), toRows(dims), { order }).toNumberArray(),
    productRank: (rows, dims, order) =>
      toStrs(productRank(toRows(rows), toRows(dims), { order })),
    combCount: (n, k) => combCount(n, k).toString(),
    combUnrank: (ranks, k, n, order) =>
      combUnrank(toRanks(ranks), k, n < 0 ? { order } : { n, order }).toNumberArray(),
    combRank: (rows, n, order) =>
      toStrs(combRank(toRows(rows), n < 0 ? { order } : { n, order })),
    subsetCount: (n) => subsetCount(n).toString(),
    subsetUnrank: (ranks, n, order) => subsetUnrank(toRanks(ranks), n, order).toNumberArray(),
    subsetRank: (rows, order) => toStrs(subsetRank(toRows(rows), { order })),
    permCount: (n) => permCount(n).toString(),
    permUnrank: (ranks, n, order) => permUnrank(toRanks(ranks), n, order).toNumberArray(),
    permRank: (rows, order) => toStrs(permRank(toRows(rows), { order })),
    npartCount: (n, k) => npartCount(n, k).toString(),
    npartUnrank: (ranks, n, k) => npartUnrank(toRanks(ranks), n, k).toNumberArray(),
    npartRank: (rows, n, k) => toStrs(npartRank(toRows(rows), n, k)),
    balSeqCount: (n) => balSeqCount(n).toString(),
    balSeqUnrank: (ranks, n) => balSeqUnrank(toRanks(ranks), n).toNumberArray(),
    balSeqRank: (rows, n) => toStrs(balSeqRank(toRows(rows), n)),
    compCount: (n, k) => compCount(n, k).toString(),
    compUnrank: (ranks, n, k, order) => compUnrank(toRanks(ranks), n, k, order).toNumberArray(),
    compRank: (rows, n, order) => toStrs(compRank(toRows(rows), n, { order })),
  };
}

function ensurePyodide(onStatus) {
  if (!pyodideReady) {
    pyodideReady = (async () => {
      onStatus("Loading Pyodide + NumPy...");
      await ensureWasm();
      const { loadPyodide } = await import(`${PYODIDE_INDEX}pyodide.mjs`);
      const py = await loadPyodide({ indexURL: PYODIDE_INDEX });
      await py.loadPackage("numpy");
      py.registerJsModule("_combin_wasm", createWasmBridge());
      await py.runPythonAsync(PY_SHIM);
      return py;
    })().catch((err) => {
      pyodideReady = null;
      throw err;
    });
  }
  return pyodideReady;
}

/* Lightweight zero-dependency syntax highlighter (TS/JS and Python). */
const KW_JS = new Set([
  "import", "from", "export", "const", "let", "var", "await", "async",
  "new", "return", "for", "of", "in", "if", "else", "true", "false",
]);
const KW_PY = new Set([
  "import", "from", "as", "def", "return", "for", "in", "if", "else",
  "print", "len", "range", "True", "False", "None",
]);

function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function highlightCode(src, lang) {
  const kwSet = lang === "py" ? KW_PY : KW_JS;
  const re =
    lang === "py"
      ? /(#[^\n]*)|([furbFURB]?(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'))|(\b\d+(?:_\d+)*\b)|(\b[A-Z][A-Za-z0-9_]*\b)|(\b[a-z_][a-zA-Z0-9_]*\b)/g
      : /(\/\/[^\n]*)|(`(?:\\.|[^`\\])*`|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(\b\d+n?\b)|(\b[A-Z][A-Za-z0-9_]*\b)|(\b[a-z_$][a-zA-Z0-9_$]*\b)/g;

  let out = "";
  let last = 0;
  for (const m of src.matchAll(re)) {
    const idx = m.index;
    if (idx > last) out += escapeHtml(src.slice(last, idx));
    const [full, cm, str, num, ty, id] = m;
    if (cm) {
      out += `<span class="pg-tok-cm">${escapeHtml(full)}</span>`;
    } else if (str) {
      out += `<span class="pg-tok-str">${escapeHtml(full)}</span>`;
    } else if (num) {
      out += `<span class="pg-tok-num">${escapeHtml(full)}</span>`;
    } else if (ty) {
      out += `<span class="pg-tok-ty">${escapeHtml(full)}</span>`;
    } else if (id) {
      out += kwSet.has(id)
        ? `<span class="pg-tok-kw">${escapeHtml(full)}</span>`
        : escapeHtml(full);
    }
    last = idx + full.length;
  }
  if (last < src.length) out += escapeHtml(src.slice(last));
  return out;
}

function parseIntList(str, label) {
  const tokens = String(str).split(/[,\s]+/).map((s) => s.trim()).filter(Boolean);
  if (!tokens.length) throw new RangeError(`${label} cannot be empty`);
  return tokens.map((t) => {
    if (!/^-?\d+$/.test(t)) throw new RangeError(`Invalid integer "${t}" in ${label}`);
    return Number(t);
  });
}

function parseBigIntList(str, label) {
  const tokens = String(str).split(/[,\s]+/).map((s) => s.trim()).filter(Boolean);
  if (!tokens.length) throw new RangeError(`${label} cannot be empty`);
  return tokens.map((t) => {
    if (!/^\d+$/.test(t)) throw new RangeError(`Invalid rank "${t}" in ${label}`);
    return BigInt(t);
  });
}

function parseSlice(str, total) {
  const m = String(str).trim().match(/^(\d*)\s*:\s*(\d*)$/);
  if (!m) throw new RangeError('Slice must be "start:stop"');
  const start = m[1] === "" ? 0n : BigInt(m[1]);
  const stop = m[2] === "" ? total : BigInt(m[2]);
  const a = start < 0n ? 0n : start > total ? total : start;
  const b = stop < a ? a : stop > total ? total : stop;
  if (b - a > 64n) throw new RangeError("Slice capped at 64 rows");
  return [a, b];
}

function rangeBigInt(a, b) {
  const out = [];
  for (let r = a; r < b; r += 1n) out.push(r);
  return out;
}

function formatMatrix(rows) {
  if (!rows.length) return "[]";
  return "[\n" + rows.map((row) => "  [" + row.join(", ") + "]").join(",\n") + "\n]";
}

function formatRanks(arr) {
  return "[" + Array.from(arr, (v) => v.toString()).join(", ") + "]";
}

function sampleDistinctRanks(total, count = 4) {
  if (total <= 0n) return [];
  const k = BigInt(count) < total ? count : Number(total);
  const picked = new Set();
  let guard = 0;
  while (picked.size < k && guard++ < 1000) {
    let r;
    if (total <= 0x1_0000_0000n) {
      r = BigInt(Math.floor(Math.random() * Number(total)));
    } else {
      const buf = new Uint32Array(2);
      crypto.getRandomValues(buf);
      r = ((BigInt(buf[0]) << 32n) | BigInt(buf[1])) % total;
    }
    picked.add(r);
  }
  return Array.from(picked).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
}

function splitSliceTokens(sliceStr) {
  const [a, b] = sliceStr.split(":").map((x) => x.trim() || "0");
  return [a, b];
}

function formatRankTokens(ranksStr, suffix = "") {
  return ranksStr
    .split(/[,\s]+/)
    .filter(Boolean)
    .map((x) => `${x}${suffix}`)
    .join(", ");
}

const FAMILIES = [
  {
    id: "products",
    label: "Products",
    defaults: { dims: "3, 4", order: "lex", slice: "3:6", ranks: "0, 5, 11" },
    fields: [
      { key: "dims", label: "dims", type: "text", width: "6.5rem" },
      { key: "order", label: "order", type: "select", options: ["lex", "colex", "gray"] },
      { key: "slice", label: "slice", type: "text", width: "4.6rem" },
      { key: "ranks", label: "ranks", type: "text", width: "10rem" },
    ],
    total: (s) => productCount(parseIntList(s.dims, "dims")),
    codeJs(s) {
      const dims = parseIntList(s.dims, "dims");
      const [a, b] = splitSliceTokens(s.slice);
      const seqs = dims.map((d) => `Array.from({ length: ${d} }, (_, i) => i)`).join(", ");
      return [
        `import { init, CartesianProduct, productRank, productUnrank } from "combin";`,
        `await init();`,
        ``,
        `const dims = [${dims.join(", ")}];`,
        `const G = new CartesianProduct([${seqs}], { order: "${s.order}" });`,
        `console.log(\`Total: \${G.length}, G[${a}:${b}]:\`, G.slice(${a}n, ${b}n));`,
        ``,
        `const ranks = [${formatRankTokens(s.ranks, "n")}];`,
        `const pts = productUnrank(ranks, dims, { order: "${s.order}" });`,
        `console.log("Unranked:", pts.toNumberArray());`,
        `console.log("Recovered:", productRank(pts, dims, { order: "${s.order}" }));`,
      ].join("\n");
    },
    codePy(s) {
      const dims = parseIntList(s.dims, "dims");
      const [a, b] = splitSliceTokens(s.slice);
      const ranges = dims.map((d) => `range(${d})`).join(", ");
      return [
        `import numpy as np`,
        `from combin import CartesianProduct, product_rank, product_unrank`,
        ``,
        `dims = [${dims.join(", ")}]`,
        `G = CartesianProduct(${ranges}, order="${s.order}")`,
        `print(f"Total: {len(G)}, G[${a}:${b}]:\\n{G[${a}:${b}]}")`,
        ``,
        `ranks = np.array([${formatRankTokens(s.ranks)}], dtype=np.uint64)`,
        `pts = product_unrank(ranks, dims=dims, order="${s.order}")`,
        `print("Unranked:\\n", pts)`,
        `print("Recovered:", product_rank(pts, dims=dims, order="${s.order}"))`,
      ].join("\n");
    },
    runJs(s) {
      const dims = parseIntList(s.dims, "dims");
      const ranks = parseBigIntList(s.ranks, "ranks");
      const seqs = dims.map((d) => Array.from({ length: d }, (_, i) => i));
      const G = new CartesianProduct(seqs, { order: s.order });
      const [a, b] = parseSlice(s.slice, G.length);
      const pts = productUnrank(ranks, dims, { order: s.order });
      const rec = productRank(pts, dims, { order: s.order });
      return [
        `Total: ${G.length}, G[${a}:${b}]:`,
        formatMatrix(G.slice(a, b)),
        `Unranked:`,
        formatMatrix(pts.toNumberArray()),
        `Recovered: ${formatRanks(rec)}`,
      ].join("\n");
    },
  },
  {
    id: "combinations",
    label: "Combinations",
    defaults: { n: "10", k: "3", order: "lex", slice: "10:13", ranks: "0, 15, 60, 119" },
    fields: [
      { key: "n", label: "n", type: "number", min: 1, max: 10000, width: "4.2rem" },
      { key: "k", label: "k", type: "number", min: 1, max: 12, width: "3.8rem" },
      { key: "order", label: "order", type: "select", options: ["lex", "colex", "gray"] },
      { key: "slice", label: "slice", type: "text", width: "4.6rem" },
      { key: "ranks", label: "ranks", type: "text", width: "10.5rem" },
    ],
    total: (s) => combCount(Number(s.n), Number(s.k)),
    codeJs(s) {
      const [a, b] = splitSliceTokens(s.slice);
      return [
        `import { init, Combinations, combRank, combUnrank } from "combin";`,
        `await init();`,
        ``,
        `const C = new Combinations(${s.n}, ${s.k}, { order: "${s.order}" });`,
        `console.log(\`Total: \${C.length}, C[${a}:${b}]:\`, C.slice(${a}n, ${b}n));`,
        ``,
        `const ranks = [${formatRankTokens(s.ranks, "n")}];`,
        `const rows = combUnrank(ranks, ${s.k}, { n: ${s.n}, order: "${s.order}" });`,
        `console.log("Unranked:", rows.toNumberArray());`,
        `console.log("Recovered:", combRank(rows, { n: ${s.n}, order: "${s.order}" }));`,
      ].join("\n");
    },
    codePy(s) {
      const [a, b] = splitSliceTokens(s.slice);
      return [
        `import numpy as np`,
        `from combin import Combinations, comb_rank, comb_unrank`,
        ``,
        `C = Combinations(${s.n}, k=${s.k}, order="${s.order}")`,
        `print(f"Total: {len(C)}, C[${a}:${b}]:\\n{C[${a}:${b}]}")`,
        ``,
        `ranks = np.array([${formatRankTokens(s.ranks)}], dtype=np.uint64)`,
        `rows = comb_unrank(ranks, k=${s.k}, n=${s.n}, order="${s.order}")`,
        `print("Unranked:\\n", rows)`,
        `print("Recovered:", comb_rank(rows, n=${s.n}, order="${s.order}"))`,
      ].join("\n");
    },
    runJs(s) {
      const n = Number(s.n);
      const k = Number(s.k);
      const ranks = parseBigIntList(s.ranks, "ranks");
      const C = new Combinations(n, k, { order: s.order });
      const [a, b] = parseSlice(s.slice, C.length);
      const rows = combUnrank(ranks, k, { n, order: s.order });
      const rec = combRank(rows, { n, order: s.order });
      return [
        `Total: ${C.length}, C[${a}:${b}]:`,
        formatMatrix(C.slice(a, b)),
        `Unranked:`,
        formatMatrix(rows.toNumberArray()),
        `Recovered: ${formatRanks(rec)}`,
      ].join("\n");
    },
  },
  {
    id: "subsets",
    label: "Subsets",
    defaults: { n: "4", order: "gray", slice: "2:5", ranks: "0, 5, 10, 15" },
    fields: [
      { key: "n", label: "n", type: "number", min: 1, max: 60, width: "4.2rem" },
      { key: "order", label: "order", type: "select", options: ["gray", "lex", "colex", "size"] },
      { key: "slice", label: "slice", type: "text", width: "4.6rem" },
      { key: "ranks", label: "ranks", type: "text", width: "10.5rem" },
    ],
    total: (s) => subsetCount(Number(s.n)),
    codeJs(s) {
      const [a, b] = splitSliceTokens(s.slice);
      return [
        `import { init, Subsets, subsetRank, subsetUnrank } from "combin";`,
        `await init();`,
        ``,
        `const S = new Subsets(${s.n}, { order: "${s.order}" });`,
        `console.log(\`Total: \${S.length}, S[${a}:${b}]:\`, S.slice(${a}n, ${b}n).toNumberArray());`,
        ``,
        `const ranks = [${formatRankTokens(s.ranks, "n")}];`,
        `const masks = subsetUnrank(ranks, ${s.n}, "${s.order}");`,
        `console.log("Unranked:", masks.toNumberArray());`,
        `console.log("Recovered:", subsetRank(masks, { order: "${s.order}" }));`,
      ].join("\n");
    },
    codePy(s) {
      const [a, b] = splitSliceTokens(s.slice);
      return [
        `import numpy as np`,
        `from combin import Subsets, subset_rank, subset_unrank`,
        ``,
        `S = Subsets(${s.n}, order="${s.order}")`,
        `print(f"Total: {len(S)}, S[${a}:${b}]:\\n{S[${a}:${b}]}")`,
        ``,
        `ranks = np.array([${formatRankTokens(s.ranks)}], dtype=np.uint64)`,
        `masks = subset_unrank(ranks, n=${s.n}, order="${s.order}")`,
        `print("Unranked:\\n", masks)`,
        `print("Recovered:", subset_rank(masks, order="${s.order}"))`,
      ].join("\n");
    },
    runJs(s) {
      const n = Number(s.n);
      const ranks = parseBigIntList(s.ranks, "ranks");
      const S = new Subsets(n, { order: s.order });
      const [a, b] = parseSlice(s.slice, S.length);
      const masks = subsetUnrank(ranks, n, s.order);
      const rec = subsetRank(masks, { order: s.order });
      return [
        `Total: ${S.length}, S[${a}:${b}]:`,
        formatMatrix(S.slice(a, b).toNumberArray()),
        `Unranked:`,
        formatMatrix(masks.toNumberArray()),
        `Recovered: ${formatRanks(rec)}`,
      ].join("\n");
    },
  },
  {
    id: "permutations",
    label: "Permutations",
    defaults: { n: "4", order: "lex", slice: "4:7", ranks: "0, 7, 15, 23" },
    fields: [
      { key: "n", label: "n", type: "number", min: 1, max: 20, width: "4.2rem" },
      { key: "order", label: "order", type: "select", options: ["lex", "gray"] },
      { key: "slice", label: "slice", type: "text", width: "4.6rem" },
      { key: "ranks", label: "ranks", type: "text", width: "10.5rem" },
    ],
    total: (s) => permCount(Number(s.n)),
    codeJs(s) {
      const [a, b] = splitSliceTokens(s.slice);
      const sl = rangeBigInt(BigInt(a), BigInt(b)).map((x) => `${x}n`).join(", ");
      return [
        `import { init, permCount, permRank, permUnrank } from "combin";`,
        `await init();`,
        ``,
        `const total = permCount(${s.n});`,
        `const sl = permUnrank([${sl}], ${s.n}, "${s.order}");`,
        `console.log(\`Total: \${total}, [${a}:${b}]:\`, sl.toNumberArray());`,
        ``,
        `const ranks = [${formatRankTokens(s.ranks, "n")}];`,
        `const rows = permUnrank(ranks, ${s.n}, "${s.order}");`,
        `console.log("Unranked:", rows.toNumberArray());`,
        `console.log("Recovered:", permRank(rows, { order: "${s.order}" }));`,
      ].join("\n");
    },
    codePy(s) {
      const [a, b] = splitSliceTokens(s.slice);
      return [
        `import numpy as np`,
        `from combin import Permutations, perm_rank, perm_unrank`,
        ``,
        `P = Permutations(${s.n}, order="${s.order}")`,
        `print(f"Total: {len(P)}, P[${a}:${b}]:\\n{P[${a}:${b}]}")`,
        ``,
        `ranks = np.array([${formatRankTokens(s.ranks)}], dtype=np.uint64)`,
        `rows = perm_unrank(ranks, n=${s.n}, order="${s.order}")`,
        `print("Unranked:\\n", rows)`,
        `print("Recovered:", perm_rank(rows, order="${s.order}"))`,
      ].join("\n");
    },
    runJs(s) {
      const n = Number(s.n);
      const ranks = parseBigIntList(s.ranks, "ranks");
      const total = permCount(n);
      const [a, b] = parseSlice(s.slice, total);
      const sl = a < b ? permUnrank(rangeBigInt(a, b), n, s.order).toNumberArray() : [];
      const rows = permUnrank(ranks, n, s.order);
      const rec = permRank(rows, { order: s.order });
      return [
        `Total: ${total}, [${a}:${b}]:`,
        formatMatrix(sl),
        `Unranked:`,
        formatMatrix(rows.toNumberArray()),
        `Recovered: ${formatRanks(rec)}`,
      ].join("\n");
    },
  },
  {
    id: "partitions",
    label: "Partitions",
    defaults: { n: "10", k: "3", slice: "2:5", ranks: "0, 3, 7" },
    fields: [
      { key: "n", label: "n", type: "number", min: 1, max: 120, width: "4.2rem" },
      { key: "k", label: "k", type: "number", min: 1, max: 30, width: "3.8rem" },
      { key: "slice", label: "slice", type: "text", width: "4.6rem" },
      { key: "ranks", label: "ranks", type: "text", width: "10.5rem" },
    ],
    total: (s) => npartCount(Number(s.n), Number(s.k)),
    codeJs(s) {
      const [a, b] = splitSliceTokens(s.slice);
      const sl = rangeBigInt(BigInt(a), BigInt(b)).map((x) => `${x}n`).join(", ");
      return [
        `import { init, npartCount, npartRank, npartUnrank } from "combin";`,
        `await init();`,
        ``,
        `const total = npartCount(${s.n}, ${s.k});`,
        `const sl = npartUnrank([${sl}], ${s.n}, ${s.k});`,
        `console.log(\`P(${s.n}, ${s.k}) = \${total}, [${a}:${b}]:\`, sl.toNumberArray());`,
        ``,
        `const ranks = [${formatRankTokens(s.ranks, "n")}];`,
        `const rows = npartUnrank(ranks, ${s.n}, ${s.k});`,
        `console.log("Unranked:", rows.toNumberArray());`,
        `console.log("Recovered:", npartRank(rows, ${s.n}, ${s.k}));`,
      ].join("\n");
    },
    codePy(s) {
      const [a, b] = splitSliceTokens(s.slice);
      return [
        `import numpy as np`,
        `from combin import Partitions, npart_rank, npart_unrank`,
        ``,
        `parts = Partitions(${s.n}, k=${s.k})`,
        `print(f"P(${s.n}, ${s.k}) = {len(parts)}, [${a}:${b}]:\\n{parts[${a}:${b}]}")`,
        ``,
        `ranks = np.array([${formatRankTokens(s.ranks)}], dtype=np.uint64)`,
        `rows = npart_unrank(ranks, ${s.n}, ${s.k})`,
        `print("Unranked:\\n", rows)`,
        `print("Recovered:", npart_rank(rows, ${s.n}, ${s.k}))`,
      ].join("\n");
    },
    runJs(s) {
      const n = Number(s.n);
      const k = Number(s.k);
      const ranks = parseBigIntList(s.ranks, "ranks");
      const total = npartCount(n, k);
      const [a, b] = parseSlice(s.slice, total);
      const sl = a < b ? npartUnrank(rangeBigInt(a, b), n, k).toNumberArray() : [];
      const rows = npartUnrank(ranks, n, k);
      const rec = npartRank(rows, n, k);
      return [
        `P(${n}, ${k}) = ${total}, [${a}:${b}]:`,
        formatMatrix(sl),
        `Unranked:`,
        formatMatrix(rows.toNumberArray()),
        `Recovered: ${formatRanks(rec)}`,
      ].join("\n");
    },
  },
  {
    id: "balseq",
    label: "Balanced Seq.",
    defaults: { n: "4", slice: "4:7", ranks: "0, 5, 13" },
    fields: [
      { key: "n", label: "n", type: "number", min: 1, max: 30, width: "4.2rem" },
      { key: "slice", label: "slice", type: "text", width: "4.6rem" },
      { key: "ranks", label: "ranks", type: "text", width: "10.5rem" },
    ],
    total: (s) => balSeqCount(Number(s.n)),
    codeJs(s) {
      const [a, b] = splitSliceTokens(s.slice);
      const sl = rangeBigInt(BigInt(a), BigInt(b)).map((x) => `${x}n`).join(", ");
      return [
        `import { init, balSeqCount, balSeqRank, balSeqUnrank } from "combin";`,
        `await init();`,
        ``,
        `const total = balSeqCount(${s.n});`,
        `const sl = balSeqUnrank([${sl}], ${s.n});`,
        `console.log(\`C_${s.n} = \${total}, [${a}:${b}]:\`, sl.toNumberArray());`,
        ``,
        `const ranks = [${formatRankTokens(s.ranks, "n")}];`,
        `const seqs = balSeqUnrank(ranks, ${s.n});`,
        `console.log("Unranked:", seqs.toNumberArray());`,
        `console.log("Recovered:", balSeqRank(seqs, ${s.n}));`,
      ].join("\n");
    },
    codePy(s) {
      const [a, b] = splitSliceTokens(s.slice);
      return [
        `import numpy as np`,
        `from combin import BalancedSequences, bal_seq_rank, bal_seq_unrank`,
        ``,
        `D = BalancedSequences(${s.n})`,
        `print(f"C_${s.n} = {len(D)}, [${a}:${b}]:\\n{D[${a}:${b}]}")`,
        ``,
        `ranks = np.array([${formatRankTokens(s.ranks)}], dtype=np.uint64)`,
        `seqs = bal_seq_unrank(ranks, n=${s.n})`,
        `print("Unranked:\\n", seqs)`,
        `print("Recovered:", bal_seq_rank(seqs, n=${s.n}))`,
      ].join("\n");
    },
    runJs(s) {
      const n = Number(s.n);
      const ranks = parseBigIntList(s.ranks, "ranks");
      const total = balSeqCount(n);
      const [a, b] = parseSlice(s.slice, total);
      const sl = a < b ? balSeqUnrank(rangeBigInt(a, b), n).toNumberArray() : [];
      const seqs = balSeqUnrank(ranks, n);
      const rec = balSeqRank(seqs, n);
      return [
        `C_${n} = ${total}, [${a}:${b}]:`,
        formatMatrix(sl),
        `Unranked:`,
        formatMatrix(seqs.toNumberArray()),
        `Recovered: ${formatRanks(rec)}`,
      ].join("\n");
    },
  },
  {
    id: "compositions",
    label: "Compositions",
    defaults: { n: "5", k: "3", order: "lex", slice: "4:7", ranks: "0, 10, 20" },
    fields: [
      { key: "n", label: "n", type: "number", min: 0, max: 500, width: "4.2rem" },
      { key: "k", label: "k", type: "number", min: 1, max: 12, width: "3.8rem" },
      { key: "order", label: "order", type: "select", options: ["lex", "colex"] },
      { key: "slice", label: "slice", type: "text", width: "4.6rem" },
      { key: "ranks", label: "ranks", type: "text", width: "10.5rem" },
    ],
    total: (s) => compCount(Number(s.n), Number(s.k)),
    codeJs(s) {
      const [a, b] = splitSliceTokens(s.slice);
      const sl = rangeBigInt(BigInt(a), BigInt(b)).map((x) => `${x}n`).join(", ");
      return [
        `import { init, compCount, compRank, compUnrank } from "combin";`,
        `await init();`,
        ``,
        `const total = compCount(${s.n}, ${s.k});`,
        `const sl = compUnrank([${sl}], ${s.n}, ${s.k}, "${s.order}");`,
        `console.log(\`W(${s.n}, ${s.k}) = \${total}, [${a}:${b}]:\`, sl.toNumberArray());`,
        ``,
        `const ranks = [${formatRankTokens(s.ranks, "n")}];`,
        `const rows = compUnrank(ranks, ${s.n}, ${s.k}, "${s.order}");`,
        `console.log("Unranked:", rows.toNumberArray());`,
        `console.log("Recovered:", compRank(rows, ${s.n}, { order: "${s.order}" }));`,
      ].join("\n");
    },
    codePy(s) {
      const [a, b] = splitSliceTokens(s.slice);
      return [
        `import numpy as np`,
        `from combin import Compositions, comp_rank, comp_unrank`,
        ``,
        `W = Compositions(${s.n}, k=${s.k}, order="${s.order}")`,
        `print(f"W(${s.n}, ${s.k}) = {len(W)}, [${a}:${b}]:\\n{W[${a}:${b}]}")`,
        ``,
        `ranks = np.array([${formatRankTokens(s.ranks)}], dtype=np.uint64)`,
        `rows = comp_unrank(ranks, n=${s.n}, k=${s.k}, order="${s.order}")`,
        `print("Unranked:\\n", rows)`,
        `print("Recovered:", comp_rank(rows, n=${s.n}, order="${s.order}"))`,
      ].join("\n");
    },
    runJs(s) {
      const n = Number(s.n);
      const k = Number(s.k);
      const ranks = parseBigIntList(s.ranks, "ranks");
      const total = compCount(n, k);
      const [a, b] = parseSlice(s.slice, total);
      const sl = a < b ? compUnrank(rangeBigInt(a, b), n, k, s.order).toNumberArray() : [];
      const rows = compUnrank(ranks, n, k, s.order);
      const rec = compRank(rows, n, { order: s.order });
      return [
        `W(${n}, ${k}) = ${total}, [${a}:${b}]:`,
        formatMatrix(sl),
        `Unranked:`,
        formatMatrix(rows.toNumberArray()),
        `Recovered: ${formatRanks(rec)}`,
      ].join("\n");
    },
  },
];

function mountPlayground(root) {
  root.dataset.mounted = "1";
  const states = Object.fromEntries(FAMILIES.map((f) => [f.id, { ...f.defaults }]));
  let activeId = "combinations";
  let runtime = "js";

  root.innerHTML = `
    <div class="combin-pg">
      <div class="combin-pg-bar">
        <div class="combin-pg-tabs" role="tablist" aria-label="Family"></div>
        <div class="combin-pg-runtime" role="tablist" aria-label="Runtime">
          <button type="button" class="combin-pg-rt" data-rt="js" aria-pressed="true">WASM</button>
          <button type="button" class="combin-pg-rt" data-rt="py" aria-pressed="false">Python</button>
        </div>
      </div>
      <div class="combin-pg-controls">
        <div class="combin-pg-fields"></div>
        <div class="combin-pg-actions">
          <button type="button" class="combin-pg-btn combin-pg-btn--primary" data-role="run">Run</button>
          <button type="button" class="combin-pg-btn" data-role="sample">Sample</button>
          <button type="button" class="combin-pg-btn" data-role="reset">Reset</button>
        </div>
      </div>
      <div class="combin-pg-split">
        <div class="combin-pg-pane">
          <div class="combin-pg-pane-head">
            <span data-role="code-lang">TS</span>
            <button type="button" class="combin-pg-btn combin-pg-btn--sm" data-role="copy">Copy</button>
          </div>
          <pre class="combin-pg-code"><code data-role="code"></code></pre>
        </div>
        <div class="combin-pg-pane">
          <div class="combin-pg-pane-head">
            <span>Output</span>
            <span class="combin-pg-timing" data-role="timing"></span>
          </div>
          <pre class="combin-pg-console"><code data-role="output">...</code></pre>
        </div>
      </div>
    </div>
  `;

  const tabsEl = root.querySelector(".combin-pg-tabs");
  const rtBtns = root.querySelectorAll(".combin-pg-rt");
  const fieldsEl = root.querySelector(".combin-pg-fields");
  const codeEl = root.querySelector('[data-role="code"]');
  const codeLangEl = root.querySelector('[data-role="code-lang"]');
  const outEl = root.querySelector('[data-role="output"]');
  const timingEl = root.querySelector('[data-role="timing"]');
  const runBtn = root.querySelector('[data-role="run"]');
  const sampleBtn = root.querySelector('[data-role="sample"]');
  const resetBtn = root.querySelector('[data-role="reset"]');
  const copyBtn = root.querySelector('[data-role="copy"]');

  const currentFamily = () => FAMILIES.find((f) => f.id === activeId);
  let lastSource = "";

  function renderCode() {
    const fam = currentFamily();
    const st = states[fam.id];
    codeLangEl.textContent = runtime === "py" ? "Python" : "TypeScript";
    try {
      lastSource = runtime === "py" ? fam.codePy(st) : fam.codeJs(st);
      codeEl.innerHTML = highlightCode(lastSource, runtime);
    } catch {
      lastSource = "";
      codeEl.textContent = "// Invalid parameter";
    }
  }

  function renderTabs() {
    tabsEl.innerHTML = "";
    for (const fam of FAMILIES) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.role = "tab";
      btn.className = "combin-pg-tab";
      btn.setAttribute("aria-pressed", String(fam.id === activeId));
      btn.textContent = fam.label;
      btn.onclick = () => {
        activeId = fam.id;
        renderTabs();
        renderFields();
        onStateChange();
      };
      tabsEl.appendChild(btn);
    }
  }

  function renderFields() {
    const fam = currentFamily();
    const st = states[fam.id];
    fieldsEl.innerHTML = "";
    for (const field of fam.fields) {
      const wrap = document.createElement("label");
      wrap.className = "combin-pg-field";
      const span = document.createElement("span");
      span.textContent = field.label;
      wrap.appendChild(span);

      let input;
      if (field.type === "select") {
        input = document.createElement("select");
        for (const opt of field.options) {
          const o = document.createElement("option");
          o.value = opt;
          o.textContent = opt;
          if (opt === st[field.key]) o.selected = true;
          input.appendChild(o);
        }
      } else {
        input = document.createElement("input");
        input.type = field.type;
        input.value = st[field.key];
        if (field.min !== undefined) input.min = String(field.min);
        if (field.max !== undefined) input.max = String(field.max);
        if (field.width) input.style.width = field.width;
      }
      input.onchange = () => {
        st[field.key] = input.value;
        onStateChange();
      };
      wrap.appendChild(input);
      fieldsEl.appendChild(wrap);
    }
  }

  function onStateChange() {
    renderCode();
    if (runtime === "js") {
      executeJs();
    } else if (pyodideReady) {
      executePy();
    } else {
      outEl.classList.remove("is-error");
      outEl.textContent = "Click Run to load Pyodide (lazy).";
      timingEl.textContent = "";
    }
  }

  async function executeJs() {
    const fam = currentFamily();
    const st = states[fam.id];
    try {
      await ensureWasm();
      const t0 = performance.now();
      const text = fam.runJs(st);
      const elapsed = performance.now() - t0;
      outEl.classList.remove("is-error");
      outEl.textContent = text;
      timingEl.textContent = `${elapsed.toFixed(2)} ms`;
    } catch (err) {
      outEl.classList.add("is-error");
      outEl.textContent = `Error: ${err.message}`;
      timingEl.textContent = "";
    }
  }

  async function executePy() {
    renderCode();
    if (!lastSource) return;
    runBtn.disabled = true;
    try {
      const py = await ensurePyodide((msg) => {
        outEl.classList.remove("is-error");
        outEl.textContent = msg;
        timingEl.textContent = "";
      });
      py.globals.set("_pg_src", lastSource);
      const t0 = performance.now();
      const text = await py.runPythonAsync(
        `import io, contextlib\n_b = io.StringIO()\nwith contextlib.redirect_stdout(_b):\n    exec(_pg_src, {})\n_b.getvalue().rstrip()`,
      );
      const elapsed = performance.now() - t0;
      outEl.classList.remove("is-error");
      outEl.textContent = text;
      timingEl.textContent = `${elapsed.toFixed(2)} ms`;
    } catch (err) {
      outEl.classList.add("is-error");
      outEl.textContent = `Error: ${err.message}`;
      timingEl.textContent = "";
    } finally {
      runBtn.disabled = false;
    }
  }

  for (const btn of rtBtns) {
    btn.onclick = () => {
      runtime = btn.dataset.rt;
      for (const b of rtBtns) b.setAttribute("aria-pressed", String(b.dataset.rt === runtime));
      onStateChange();
    };
  }

  runBtn.onclick = () => (runtime === "py" ? executePy() : executeJs());

  sampleBtn.onclick = async () => {
    const fam = currentFamily();
    const st = states[fam.id];
    try {
      await ensureWasm();
      const picks = sampleDistinctRanks(fam.total(st), 4);
      st.ranks = picks.map((r) => r.toString()).join(", ");
      renderFields();
      onStateChange();
    } catch (err) {
      outEl.classList.add("is-error");
      outEl.textContent = `Error: ${err.message}`;
    }
  };

  resetBtn.onclick = () => {
    const fam = currentFamily();
    states[fam.id] = { ...fam.defaults };
    renderFields();
    onStateChange();
  };

  copyBtn.onclick = async () => {
    try {
      await navigator.clipboard.writeText(lastSource);
      copyBtn.textContent = "Copied";
      setTimeout(() => {
        copyBtn.textContent = "Copy";
      }, 1000);
    } catch {
      copyBtn.textContent = "Copy";
    }
  };

  renderTabs();
  renderFields();
  onStateChange();
}

function mountAll() {
  for (const el of document.querySelectorAll("[data-wasm-playground]")) {
    if (el.dataset.mounted !== "1") mountPlayground(el);
  }
}

if (typeof document !== "undefined") {
  mountAll();
  document.addEventListener("DOMContentLoaded", mountAll);
  if (window.document$ && typeof window.document$.subscribe === "function") {
    window.document$.subscribe(mountAll);
  }
}
