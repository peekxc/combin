/** Node.js / Bun / Deno entrypoint with automatic synchronous WASM initialization. */

import { readFileSync } from "node:fs";
import { initSync, isInitialized } from "./runtime.js";

if (!isInitialized()) {
  const wasmUrl = new URL("../wasm/combin_wasm_bg.wasm", import.meta.url);
  initSync(readFileSync(wasmUrl));
}

export * from "./index.js";
