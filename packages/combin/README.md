# `combin` (JavaScript / TypeScript + WebAssembly)

Universal Node.js and browser combinatorics library backed by the same `combin-core` Rust runtime as the Python `combin` package.

## Usage

### Node.js / Bun / Deno (automatic synchronous initialization)

```ts
import { combRank, combUnrank, combBoundaryRanks, Combinations } from "combin";

// Exact 64-bit BigInt ranking and unranking
const ranks = combRank([[0, 1, 2], [2, 3, 4]], { n: 5, order: "lex" });
const triples = combUnrank(ranks, 3, { n: 5, order: "lex" });
console.log(triples.toNumberArray()); // [[0, 1, 2], [2, 3, 4]]

// O(k) simplicial boundary face ranks
const faces = combBoundaryRanks(ranks, 3, { n: 5, order: "lex" });

// Lazy indexed view without materializing C(n, k) rows
const view = new Combinations(["a", "b", "c", "d", "e"], 3, { order: "colex" });
console.log(view.length); // 10n
console.log(view.at(4));  // ["a", "c", "e"]
```

### Browser / Edge / Bundlers

```ts
import { init, subsets, mortonRank } from "combin";

await init();

const graySubsets = subsets(4, "gray");
const z = mortonRank([[1024, 2048]]);
```
