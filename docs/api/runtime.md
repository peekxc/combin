# WASM Runtime

The `combin` TypeScript/JavaScript package shares the same `combin-core` Rust runtime compiled to WebAssembly (`wasm32-unknown-unknown`). Node.js imports initialize synchronously on load; browser and edge runtimes initialize via `await init()` or `initSync(bytes)`.

```ts
// Node.js / Bun / Deno (automatic synchronous initialization)
import { combRank, combUnrank } from "combin";

// Browser / Edge / Bundlers
import { init, subsets } from "combin";
await init();
```

--8<-- "packages/combin/docs/runtime.md"
