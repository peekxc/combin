/** Single entrypoint mounting all progressive RPG WASM widgets with instant-navigation support. */

import { createRpgEngine } from "./combin-spaces.js";
import { mountEncounterWidget } from "./widget-encounter.js";
import { mountForgeWidget } from "./widget-forge.js";
import { mountMatchupsWidget } from "./widget-matchups.js";
import {
  mountMiniAppearance,
  mountMiniPalette,
  mountMiniRelics,
  mountMiniSkills,
} from "./widget-mini.js";
import { mountPartyWidget } from "./widget-party.js";
import { mountStrataWidget } from "./widget-strata.js";

async function mountAll() {
  const roots = document.querySelectorAll("[data-rpg-widget]");
  if (!roots.length) return;
  const unmounted = Array.from(roots).filter((el) => el.dataset.mounted !== "1");
  if (!unmounted.length) return;

  try {
    const engine = await createRpgEngine();
    for (const el of unmounted) {
      const kind = el.dataset.rpgWidget;
      if (kind === "mini-appearance") {
        mountMiniAppearance(el, engine);
      } else if (kind === "mini-palette") {
        mountMiniPalette(el, engine);
      } else if (kind === "mini-skills") {
        mountMiniSkills(el, engine);
      } else if (kind === "mini-relics") {
        mountMiniRelics(el, engine);
      } else if (kind === "forge") {
        const initAttr = el.dataset.initialRank;
        const initRank = initAttr && /^\d+$/.test(initAttr) ? Number(initAttr) : 19420;
        mountForgeWidget(el, engine, { initialRank: initRank });
      } else if (kind === "strata") {
        mountStrataWidget(el, engine);
      } else if (kind === "matchups") {
        mountMatchupsWidget(el, engine);
      } else if (kind === "party") {
        mountPartyWidget(el, engine);
      } else if (kind === "encounter") {
        mountEncounterWidget(el, engine);
      }
    }
  } catch (err) {
    for (const el of unmounted) {
      el.innerHTML = `<p class="combin-rpg-status">Could not load combin-wasm (${err.message}). Serve docs over HTTP (e.g. <code>just serve</code>).</p>`;
    }
  }
}

if (typeof document !== "undefined") {
  mountAll();
  document.addEventListener("DOMContentLoaded", mountAll);
  if (typeof window !== "undefined" && window.document$ && typeof window.document$.subscribe === "function") {
    window.document$.subscribe(mountAll);
  }
}
