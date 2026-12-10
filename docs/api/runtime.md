# WASM Runtime

--8<-- "docs/_includes/attribution.html"

The `combin` TypeScript/JavaScript package shares the same `combin-core` Rust runtime compiled to WebAssembly (`wasm32-unknown-unknown`). Install it with `npm install combin` (or `pnpm add combin`). Node.js imports initialize synchronously on load; browser and edge runtimes initialize via `await init()` or `initSync(bytes)`. See [RPG 1: Characters](../applications/character_creator.md) and [RPG 2: Encounters](../applications/encounter_builder.md) for live browser demos.

```ts
// Node.js / Bun / Deno (automatic synchronous initialization)
import { combRank, combUnrank } from "combin";

// Browser / Edge / Bundlers
import { init, subsets } from "combin";
await init();
```

--8<-- "packages/combin/docs/runtime.md"
