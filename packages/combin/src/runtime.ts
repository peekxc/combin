/** Shared WebAssembly initialization lifecycle for Node.js, browsers, and bundlers. */

import initWasm, {
  initSync as initWasmSync,
  type InitInput,
  type InitOutput,
  type SyncInitInput,
} from "../wasm/combin_wasm.js";
import * as rawWasm from "../wasm/combin_wasm.js";

/** Accepted input for asynchronous browser/Edge initialization (`URL`, `Response`, bytes, or `WebAssembly.Module`). */
export type WasmInitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

/** Accepted input for synchronous initialization (raw `.wasm` bytes or a compiled `WebAssembly.Module`). */
export type WasmSyncInitInput = BufferSource | WebAssembly.Module;

let initialized = false;
let initPromise: Promise<void> | null = null;

/**
 * Returns whether the `combin-wasm` WebAssembly module has been initialized.
 *
 * @returns `true` after `init()` or `initSync()` has completed.
 */
export function isInitialized(): boolean {
  return initialized;
}

/**
 * Asynchronously initializes the `combin-wasm` WebAssembly runtime.
 *
 * Calling `init()` multiple times is idempotent and returns the same promise.
 * Node.js imports (`import ... from "combin"`) initialize automatically on module load.
 *
 * @param moduleOrPath Optional URL, `Response`, raw `.wasm` bytes, or `WebAssembly.Module`.
 */
export function init(moduleOrPath?: WasmInitInput | Promise<WasmInitInput>): Promise<void> {
  if (initialized && initPromise !== null) {
    return initPromise;
  }
  if (initPromise === null) {
    const input =
      moduleOrPath !== undefined
        ? { module_or_path: moduleOrPath as InitInput | Promise<InitInput> }
        : undefined;
    initPromise = initWasm(input).then((_exports: InitOutput) => {
      initialized = true;
    });
  }
  return initPromise;
}

/**
 * Synchronously initializes the `combin-wasm` WebAssembly runtime from raw bytes or a compiled `WebAssembly.Module`.
 *
 * @param module Raw `.wasm` bytes (`Uint8Array` / `ArrayBuffer`) or a precompiled `WebAssembly.Module`.
 */
export function initSync(module: WasmSyncInitInput): void {
  initWasmSync({ module: module as SyncInitInput });
  initialized = true;
  initPromise = Promise.resolve();
}

/**
 * Returns the initialized raw `wasm-bindgen` bindings, throwing a clear error if not yet initialized.
 *
 * @internal
 */
export function wasm(): typeof rawWasm {
  if (!initialized) {
    throw new Error(
      "combin WebAssembly runtime is not initialized. Call `await init()` (browser) or import from `combin` in Node.js.",
    );
  }
  return rawWasm;
}
