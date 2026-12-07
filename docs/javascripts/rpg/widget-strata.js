/** Visual #2 — Level 2: Interactive Stratified Roster Mosaic. */

import { renderHeroSvg } from "./avatar.js";

export function mountStrataWidget(container, engine) {
  if (!container || container.dataset.mounted === "1") return;
  container.dataset.mounted = "1";

  const { schema } = engine;
  const gridEl = container.dataset.mosaicId
    ? document.getElementById(container.dataset.mosaicId)
    : container.querySelector('[data-role="mosaic"]');
  const clsInput = container.querySelector('[data-role="strat-class"]');
  const relInput = container.querySelector('[data-role="strat-relics"]');
  const palInput = container.querySelector('[data-role="strat-primary"]');
  const sampleBtn = container.querySelector('[data-role="sample-btn"]');
  const summaryEl = container.querySelector('[data-role="summary"]');
  if (!gridEl || !clsInput || !relInput || !palInput || !sampleBtn) return;

  function pickLayout(byClass, byRelicCount, byPrimary) {
    if (!byClass && !byRelicCount && !byPrimary) {
      return { total: 24, cols: 6, rowLabels: null, colHeaders: null };
    }
    if (byClass && !byRelicCount && !byPrimary) {
      return {
        total: 24,
        cols: 6,
        rowLabels: schema.classes.map((c) => c.label),
        colHeaders: null,
      };
    }
    if (!byClass && byRelicCount && !byPrimary) {
      return {
        total: 30,
        cols: 6,
        rowLabels: ["k=0", "k=1", "k=2", "k=3", "k=4"],
        colHeaders: null,
      };
    }
    if (!byClass && !byRelicCount && byPrimary) {
      return {
        total: 18,
        cols: 6,
        rowLabels: schema.pigments.map((p) => p.label),
        colHeaders: null,
      };
    }
    if (byClass && byRelicCount && !byPrimary) {
      return {
        total: 20,
        cols: 5,
        rowLabels: schema.classes.map((c) => c.label),
        colHeaders: ["k=0", "k=1", "k=2", "k=3", "k=4"],
      };
    }
    if (byClass && !byRelicCount && byPrimary) {
      return {
        total: 24,
        cols: 6,
        rowLabels: schema.classes.map((c) => c.label),
        colHeaders: schema.pigments.flatMap((p) => [p.label, p.label]),
      };
    }
    if (!byClass && byRelicCount && byPrimary) {
      return {
        total: 30,
        cols: 6,
        rowLabels: ["k=0", "k=1", "k=2", "k=3", "k=4"],
        colHeaders: schema.pigments.flatMap((p) => [p.label, p.label]),
      };
    }
    // All 3 axes: 4 × 5 × 3 = 60 strata → show 1 per (class, k, pigment) in 4×5×... wait: keep crisp 60 -> 15 cols? No, 10 cols × 6 rows too wide; pick 1 per stratum across 4 rows of 15? Better: 5 cols × 4 classes with cycling pigment, or 30 draws
    return {
      total: 60,
      cols: 6,
      rowLabels: null,
      colHeaders: null,
    };
  }

  function renderSample() {
    const byClass = clsInput.checked;
    const byRelicCount = relInput.checked;
    const byPrimary = palInput.checked;
    const layout = pickLayout(byClass, byRelicCount, byPrimary);
    const { ranks, strata } = engine.sampleStratifiedCharacters(layout.total, {
      byClass,
      byRelicCount,
      byPrimary,
    });

    const hasRows = layout.rowLabels !== null;
    gridEl.className = hasRows
      ? "combin-char-grid combin-char-grid--labeled"
      : "combin-char-grid";
    gridEl.style.setProperty("--char-cols", String(layout.cols));

    const clsHist = [0, 0, 0, 0];
    const relHist = [0, 0, 0, 0, 0];
    const palHist = [0, 0, 0];

    const html = [];
    if (layout.colHeaders) {
      if (hasRows) html.push('<div class="combin-char-colhead"></div>');
      for (const h of layout.colHeaders) {
        html.push(`<div class="combin-char-colhead">${h}</div>`);
      }
    }

    for (let i = 0; i < ranks.length; i++) {
      if (hasRows && i % layout.cols === 0) {
        const lbl = layout.rowLabels[Math.floor(i / layout.cols)] ?? "";
        html.push(`<div class="combin-char-rowhead">${lbl}</div>`);
      }
      const rk = ranks[i];
      const hero = engine.decodeCharacter(rk);
      const kRel = hero.build.relicIds.length;
      clsHist[hero.build.classIdx] += 1;
      relHist[kRel] += 1;
      palHist[hero.cosmetics.paletteIndices[0]] += 1;

      const relTxt = hero.build.relicIds.length ? hero.build.relicIds.join(", ") : "none";
      const tip =
        `Hero #${rk.toLocaleString("en-US")} (Build #${hero.build.rank}) · ${hero.build.classLabel} | ` +
        `skills: ${hero.build.skillIds.join(", ")} | relics (${kRel}): ${relTxt} — click to load in Forge`;
      html.push(
        `<button type="button" class="combin-char-tile combin-char-tile--btn" data-char-rank="${rk}" title="${tip}">` +
          renderHeroSvg(schema, hero.build, hero.cosmetics, { compact: true }) +
          `<span class="combin-char-id">#${rk.toLocaleString("en-US")}</span>` +
          `</button>`,
      );
    }

    gridEl.innerHTML = html.join("");
    gridEl.querySelectorAll("[data-char-rank]").forEach((tile) => {
      tile.onclick = () => {
        const r = Number(tile.dataset.charRank);
        window.dispatchEvent(new CustomEvent("combin-rpg:select-hero", { detail: { charRank: r } }));
      };
    });

    if (summaryEl) {
      const strataTxt = strata.length === 1 ? "uniform (no strata)" : `${strata.length} strata`;
      summaryEl.textContent =
        `${ranks.length} heroes · ${strataTxt} · classes [${clsHist.join(", ")}] · relics k=[${relHist.join(", ")}] · primary [${palHist.join(", ")}]`;
    }
  }

  sampleBtn.onclick = renderSample;
  clsInput.onchange = renderSample;
  relInput.onchange = renderSample;
  palInput.onchange = renderSample;

  // Bind click-to-load on initial server-rendered tiles too
  gridEl.querySelectorAll("[data-char-rank]").forEach((tile) => {
    tile.onclick = () => {
      const r = Number(tile.dataset.charRank);
      window.dispatchEvent(new CustomEvent("combin-rpg:select-hero", { detail: { charRank: r } }));
    };
  });
}
