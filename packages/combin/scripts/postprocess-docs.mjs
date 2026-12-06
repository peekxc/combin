import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const docsDir = new URL("../docs", import.meta.url).pathname;

// Escape empty Markdown reference brackets `[][]` emitted by typedoc-plugin-markdown
// for 2D array return types (e.g. `T`[][]) so MkDocs/Zensical autorefs does not warn.
for (const file of readdirSync(docsDir)) {
  if (!file.endsWith(".md")) continue;
  const fullPath = join(docsDir, file);
  const src = readFileSync(fullPath, "utf8");
  const patched = src.replaceAll("`[][]", "`\\[\\]\\[\\]");
  if (patched !== src) {
    writeFileSync(fullPath, patched, "utf8");
  }
}
