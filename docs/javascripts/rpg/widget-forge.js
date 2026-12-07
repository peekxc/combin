/** Visual #1 — Level 1: Interactive Character Forge (Cosmetics × Combat Build). */

import { renderHeroSvg } from "./avatar.js";

export function mountForgeWidget(container, engine, { initialRank = 19420 } = {}) {
  if (!container || container.dataset.mounted === "1") return;
  container.dataset.mounted = "1";

  const { schema } = engine;
  let charRank = Number(initialRank);
  let skillOrder = [];

  function syncFromRank(r) {
    charRank = Math.max(0, Math.min(engine.charCount - 1, Number(r)));
    const hero = engine.decodeCharacter(charRank);
    skillOrder = hero.build.skillIndices.slice();
    render(hero);
  }

  function updateFromParts(classIdx, skillIndices, relicMask, skinIdx, hairIdx, paletteIndices) {
    const buildRank = engine.encodeBuild(classIdx, skillIndices, relicMask);
    const cosRank = engine.encodeCosmetics(skinIdx, hairIdx, paletteIndices);
    charRank = engine.encodeCharacter(buildRank, cosRank);
    const hero = engine.decodeCharacter(charRank);
    render(hero);
  }

  // Class segment widths on the global rank bar
  const totalChars = engine.charCount;
  const classBands = schema.classes.map((cls, i) => {
    const count = engine.classBuildSizes[i] * engine.cosmeticCount;
    const start = engine.classOffsets[i] * engine.cosmeticCount;
    return {
      cls,
      start,
      end: start + count - 1,
      pct: (count / totalChars) * 100,
    };
  });

  container.innerHTML = `
    <div class="combin-rpg-card combin-rpg-forge">
      <div class="combin-rpg-head">
        <div>
          <h3 class="combin-rpg-title">Character Forge</h3>
        </div>
        <div class="combin-rpg-head-actions">
          <span class="combin-rpg-pill" data-role="build-pill"></span>
          <button type="button" class="combin-rpg-btn combin-rpg-btn--primary" data-action="random">Random Hero</button>
        </div>
      </div>

      <div class="combin-rpg-forge-grid">
        <div class="combin-rpg-stage-col">
          <div class="combin-rpg-portrait" data-role="portrait"></div>

          <div class="combin-rpg-stats" data-role="stats"></div>

          <div class="combin-rpg-rankbox">
            <div class="combin-rpg-rankbox-top">
              <label>Character Rank <code>0–${(totalChars - 1).toLocaleString("en-US")}</code></label>
              <span class="combin-rpg-mono-muted" data-role="split-formula"></span>
            </div>
            <div class="combin-rpg-input-row">
              <input type="text" data-role="rank-input" spellcheck="false" autocomplete="off" aria-label="Character rank" />
              <button type="button" class="combin-rpg-btn" data-action="load">Load</button>
              <button type="button" class="combin-rpg-btn" data-action="copy">Copy</button>
            </div>
            <div class="combin-rpg-bands" aria-hidden="true">
              ${classBands
                .map(
                  (b) =>
                    `<span class="combin-rpg-band" style="width:${b.pct.toFixed(2)}%;background:${b.cls.color}" title="${b.cls.label}: ${b.start.toLocaleString("en-US")}–${b.end.toLocaleString("en-US")}"></span>`,
                )
                .join("")}
            </div>
            <input type="range" class="combin-rpg-slider" data-role="rank-slider" min="0" max="${totalChars - 1}" value="${charRank}" aria-label="Character rank slider" />
            <div class="combin-rpg-band-legend">
              ${classBands
                .map(
                  (b) =>
                    `<span><i style="background:${b.cls.color}"></i>${b.cls.label}</span>`,
                )
                .join("")}
            </div>
            <p class="combin-rpg-status" data-role="notice" role="status"></p>
          </div>
        </div>

        <div class="combin-rpg-controls-col">
          <section class="combin-rpg-panel">
            <div class="combin-rpg-panel-head">
              <div>
                <strong>Class &amp; Skills</strong>
                <span class="combin-rpg-math" data-role="skill-math"></span>
              </div>
              <span class="combin-rpg-ranktag" data-role="skill-rank"></span>
            </div>
            <div class="combin-rpg-chips combin-rpg-class-tabs" data-role="class-tabs"></div>
            <div class="combin-rpg-chips" data-role="skill-chips"></div>
            <p class="combin-rpg-hint" data-role="skill-hint"></p>
          </section>

          <section class="combin-rpg-panel">
            <div class="combin-rpg-panel-head">
              <div>
                <strong>Relics</strong>
                <span class="combin-rpg-math">Subsets · 2⁴ = 16 (Combat Build)</span>
              </div>
              <span class="combin-rpg-ranktag" data-role="relic-rank"></span>
            </div>
            <div class="combin-rpg-chips" data-role="relic-chips"></div>
            <p class="combin-rpg-hint">Toggle any subset on or off. Each relic boosts combat stats at a −1 SPD weight cost.</p>
          </section>

          <section class="combin-rpg-panel">
            <div class="combin-rpg-panel-head">
              <div>
                <strong>Color Roles</strong>
                <span class="combin-rpg-math">Permutations · 3! = 6 (Cosmetic)</span>
              </div>
              <span class="combin-rpg-ranktag" data-role="pal-rank"></span>
            </div>
            <div class="combin-rpg-perm-row" data-role="pal-row"></div>
            <p class="combin-rpg-hint">Swap adjacent roles to flip Primary tunic, Secondary trim, and Accent crest colors.</p>
          </section>

          <section class="combin-rpg-panel">
            <div class="combin-rpg-panel-head">
              <div>
                <strong>Appearance</strong>
                <span class="combin-rpg-math">Product · 3 × 3 = 9 (Cosmetic)</span>
              </div>
              <span class="combin-rpg-ranktag" data-role="app-rank"></span>
            </div>
            <div class="combin-rpg-select-grid">
              <label>Skin<select data-role="skin-select">${schema.skins
                .map((s, i) => `<option value="${i}">${s.label}</option>`)
                .join("")}</select></label>
              <label>Hair<select data-role="hair-select">${schema.hairs
                .map((h, i) => `<option value="${i}">${h.label}</option>`)
                .join("")}</select></label>
            </div>
          </section>
        </div>
      </div>
    </div>
  `;

  const q = (sel) => container.querySelector(sel);
  const portraitEl = q('[data-role="portrait"]');
  const statsEl = q('[data-role="stats"]');
  const buildPillEl = q('[data-role="build-pill"]');
  const splitFormulaEl = q('[data-role="split-formula"]');
  const rankInput = q('[data-role="rank-input"]');
  const rankSlider = q('[data-role="rank-slider"]');
  const noticeEl = q('[data-role="notice"]');
  const classTabsEl = q('[data-role="class-tabs"]');
  const skillChipsEl = q('[data-role="skill-chips"]');
  const skillMathEl = q('[data-role="skill-math"]');
  const skillRankEl = q('[data-role="skill-rank"]');
  const skillHintEl = q('[data-role="skill-hint"]');
  const relicChipsEl = q('[data-role="relic-chips"]');
  const relicRankEl = q('[data-role="relic-rank"]');
  const palRowEl = q('[data-role="pal-row"]');
  const palRankEl = q('[data-role="pal-rank"]');
  const appRankEl = q('[data-role="app-rank"]');
  const skinSelect = q('[data-role="skin-select"]');
  const hairSelect = q('[data-role="hair-select"]');

  function render(hero, notice = "") {
    const { build, cosmetics } = hero;
    const cls = schema.classes[build.classIdx];

    portraitEl.innerHTML = renderHeroSvg(schema, build, cosmetics, { compact: false });
    buildPillEl.textContent = `Build #${build.rank} · Cosmetic #${cosmetics.cosmeticRank}`;
    splitFormulaEl.textContent = `${hero.rank.toLocaleString("en-US")} = ${build.rank} × 54 + ${cosmetics.cosmeticRank}`;
    rankInput.value = String(hero.rank);
    rankSlider.value = String(hero.rank);
    noticeEl.textContent = notice;

    // Stat bars
    const statDefs = [
      ["ATK", build.stats.atk, "#dc2626"],
      ["DEF", build.stats.def, "#2563eb"],
      ["SPD", build.stats.spd, "#16a34a"],
      ["MAG", build.stats.mag, "#7c3aed"],
    ];
    statsEl.innerHTML = statDefs
      .map(
        ([lbl, val, col]) => `
        <div class="combin-rpg-stat-row">
          <span class="combin-rpg-stat-lbl">${lbl}</span>
          <div class="combin-rpg-stat-track"><i style="width:${Math.min(100, (val / 16) * 100)}%;background:${col}"></i></div>
          <span class="combin-rpg-stat-val">${val}</span>
        </div>`,
      )
      .join("");

    // Class tabs
    classTabsEl.replaceChildren();
    schema.classes.forEach((c, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "combin-rpg-chip combin-rpg-chip--class";
      btn.setAttribute("aria-pressed", String(idx === build.classIdx));
      btn.style.setProperty("--cls-color", c.color);
      btn.style.setProperty("--cls-bg", c.bg);
      btn.textContent = `${c.label} (${c.pick}/${c.skills.length})`;
      btn.onclick = () => {
        if (idx === build.classIdx) return;
        const defaultSkills = Array.from({ length: c.pick }, (_, j) => j);
        skillOrder = defaultSkills.slice();
        updateFromParts(
          idx,
          defaultSkills,
          build.relicMask,
          cosmetics.skinIdx,
          cosmetics.hairIdx,
          cosmetics.paletteIndices,
        );
      };
      classTabsEl.append(btn);
    });

    // Skills (Combinations)
    const nSk = cls.skills.length;
    const kSk = cls.pick;
    skillMathEl.textContent = `Combinations · C(${nSk}, ${kSk}) = ${engine.classSkillCounts[build.classIdx]}`;
    skillRankEl.textContent = `Rank ${build.skillRank} / ${engine.classSkillCounts[build.classIdx] - 1}`;
    skillHintEl.textContent = `Pick exactly ${kSk} ${cls.label} skills. Clicking an unselected skill replaces the oldest pick.`;

    skillChipsEl.replaceChildren();
    cls.skills.forEach((sk, idx) => {
      const active = build.skillIndices.includes(idx);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "combin-rpg-chip";
      btn.setAttribute("aria-pressed", String(active));
      btn.innerHTML = `<span>${sk.label}</span><small>${sk.ap} AP</small>`;
      btn.onclick = () => {
        if (active) return;
        const nextOrder = skillOrder.slice(1).concat(idx);
        skillOrder = nextOrder;
        updateFromParts(
          build.classIdx,
          nextOrder,
          build.relicMask,
          cosmetics.skinIdx,
          cosmetics.hairIdx,
          cosmetics.paletteIndices,
        );
      };
      skillChipsEl.append(btn);
    });

    // Relics (Subsets)
    relicRankEl.textContent = `Rank ${build.relicRank} / ${engine.relicCount - 1}`;
    relicChipsEl.replaceChildren();
    schema.relics.forEach((rel, idx) => {
      const active = build.relicMask[idx] === 1;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "combin-rpg-chip";
      btn.setAttribute("aria-pressed", String(active));
      btn.textContent = rel.label;
      btn.onclick = () => {
        const nextMask = build.relicMask.slice();
        nextMask[idx] = active ? 0 : 1;
        updateFromParts(
          build.classIdx,
          build.skillIndices,
          nextMask,
          cosmetics.skinIdx,
          cosmetics.hairIdx,
          cosmetics.paletteIndices,
        );
      };
      relicChipsEl.append(btn);
    });

    // Color Roles (Permutations S_3)
    palRankEl.textContent = `Gray rank ${cosmetics.palRank} / 5`;
    palRowEl.replaceChildren();
    cosmetics.paletteIndices.forEach((pigIdx, pos) => {
      if (pos > 0) {
        const swapBtn = document.createElement("button");
        swapBtn.type = "button";
        swapBtn.className = "combin-rpg-swap";
        swapBtn.textContent = "⇄";
        swapBtn.setAttribute(
          "aria-label",
          `Swap ${schema.paletteRoles[pos - 1]} and ${schema.paletteRoles[pos]} colors`,
        );
        swapBtn.onclick = () => {
          const nextPal = cosmetics.paletteIndices.slice();
          [nextPal[pos - 1], nextPal[pos]] = [nextPal[pos], nextPal[pos - 1]];
          updateFromParts(
            build.classIdx,
            build.skillIndices,
            build.relicMask,
            cosmetics.skinIdx,
            cosmetics.hairIdx,
            nextPal,
          );
        };
        palRowEl.append(swapBtn);
      }
      const pig = schema.pigments[pigIdx];
      const tile = document.createElement("div");
      tile.className = "combin-rpg-swatch-tile";
      tile.innerHTML = `<i style="background:${pig.hex}"></i><div><span>${schema.paletteRoles[pos]}</span><strong>${pig.label}</strong></div>`;
      palRowEl.append(tile);
    });

    // Appearance (Products)
    appRankEl.textContent = `Rank ${cosmetics.appRank} / ${engine.appCount - 1}`;
    skinSelect.value = String(cosmetics.skinIdx);
    hairSelect.value = String(cosmetics.hairIdx);
  }

  // Bind controls
  rankSlider.oninput = (e) => syncFromRank(Number(e.target.value));
  const loadRank = () => {
    const raw = rankInput.value.replace(/,/g, "").trim();
    if (!/^\d+$/.test(raw)) {
      noticeEl.textContent = `Enter an integer between 0 and ${(totalChars - 1).toLocaleString("en-US")}.`;
      return;
    }
    const val = Number(raw);
    if (val < 0 || val >= totalChars) {
      noticeEl.textContent = `Rank must be between 0 and ${(totalChars - 1).toLocaleString("en-US")}.`;
      return;
    }
    syncFromRank(val);
  };
  q('[data-action="load"]').onclick = loadRank;
  rankInput.onkeydown = (e) => {
    if (e.key === "Enter") loadRank();
  };
  q('[data-action="copy"]').onclick = async () => {
    try {
      await navigator.clipboard.writeText(String(charRank));
      noticeEl.textContent = `Copied character rank ${charRank.toLocaleString("en-US")}.`;
    } catch {
      rankInput.select();
      noticeEl.textContent = "Rank selected for copying.";
    }
  };
  q('[data-action="random"]').onclick = () => {
    const r = Math.floor(Math.random() * totalChars);
    charRank = r;
    const hero = engine.decodeCharacter(r);
    skillOrder = hero.build.skillIndices.slice();
    render(hero, `Unranked hero #${r.toLocaleString("en-US")} live in WASM.`);
  };
  skinSelect.onchange = () => {
    const hero = engine.decodeCharacter(charRank);
    updateFromParts(
      hero.build.classIdx,
      hero.build.skillIndices,
      hero.build.relicMask,
      Number(skinSelect.value),
      hero.cosmetics.hairIdx,
      hero.cosmetics.paletteIndices,
    );
  };
  hairSelect.onchange = () => {
    const hero = engine.decodeCharacter(charRank);
    updateFromParts(
      hero.build.classIdx,
      hero.build.skillIndices,
      hero.build.relicMask,
      hero.cosmetics.skinIdx,
      Number(hairSelect.value),
      hero.cosmetics.paletteIndices,
    );
  };

  // Cross-widget link: clicking a hero in Stratified Roster loads it here!
  window.addEventListener("combin-rpg:select-hero", (ev) => {
    if (ev.detail && Number.isInteger(ev.detail.charRank)) {
      syncFromRank(ev.detail.charRank);
      noticeEl.textContent = `Loaded hero #${ev.detail.charRank.toLocaleString("en-US")} from Stratified Roster.`;
    }
  });

  syncFromRank(charRank);
}
