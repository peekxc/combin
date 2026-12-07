/** Four incremental mini-builders introducing Products, Permutations, Combinations, and Subsets one layer at a time. */

import { renderHeroSvg } from "./avatar.js";

function baseWarrior(engine, skillIndices = [0, 3], relicMask = [0, 0, 0, 0]) {
  return engine.decodeBuild(engine.encodeBuild(0, skillIndices, relicMask));
}

export function mountMiniAppearance(container, engine) {
  if (!container || container.dataset.mounted === "1") return;
  container.dataset.mounted = "1";

  const { schema } = engine;
  let skinIdx = 1;
  let hairIdx = 1;

  container.innerHTML = `
    <div class="combin-rpg-card combin-rpg-mini">
      <div class="combin-rpg-mini-avatar" data-role="avatar"></div>
      <div class="combin-rpg-mini-body">
        <div class="combin-rpg-mini-head">
          <strong>Appearance · Skin × Hair</strong>
          <div class="combin-rpg-head-actions">
            <span class="combin-rpg-pill" data-role="rank"></span>
            <button type="button" class="combin-rpg-btn combin-rpg-btn--sm" data-action="random">Random</button>
          </div>
        </div>
        <div class="combin-rpg-mini-group">
          <span class="combin-rpg-mini-lbl">Skin</span>
          <div class="combin-rpg-chips" data-role="skins"></div>
        </div>
        <div class="combin-rpg-mini-group">
          <span class="combin-rpg-mini-lbl">Hair</span>
          <div class="combin-rpg-chips" data-role="hairs"></div>
        </div>
      </div>
    </div>
  `;

  const avatarEl = container.querySelector('[data-role="avatar"]');
  const rankEl = container.querySelector('[data-role="rank"]');
  const skinsEl = container.querySelector('[data-role="skins"]');
  const hairsEl = container.querySelector('[data-role="hairs"]');
  const dummyBuild = baseWarrior(engine);

  function render() {
    const r = Number(
      engine.wasm.productRank([skinIdx, hairIdx], [schema.skins.length, schema.hairs.length], {
        order: "lex",
      })[0],
    );
    rankEl.textContent = `Rank ${r} / 8`;
    avatarEl.innerHTML = renderHeroSvg(
      schema,
      dummyBuild,
      { skinIdx, hairIdx, paletteIndices: [0, 1, 2] },
      { plain: true, neutralPalette: true, compact: true },
    );

    skinsEl.replaceChildren();
    schema.skins.forEach((s, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "combin-rpg-chip";
      btn.setAttribute("aria-pressed", String(i === skinIdx));
      btn.innerHTML = `<i class="combin-rpg-dot" style="background:${s.hex}"></i>${s.label}`;
      btn.onclick = () => {
        skinIdx = i;
        render();
      };
      skinsEl.append(btn);
    });

    hairsEl.replaceChildren();
    schema.hairs.forEach((h, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "combin-rpg-chip";
      btn.setAttribute("aria-pressed", String(i === hairIdx));
      btn.textContent = h.label;
      btn.onclick = () => {
        hairIdx = i;
        render();
      };
      hairsEl.append(btn);
    });
  }

  container.querySelector('[data-action="random"]').onclick = () => {
    const r = Math.floor(Math.random() * engine.appCount);
    const [s, h] = engine.wasm.productUnrank(r, [schema.skins.length, schema.hairs.length], {
      order: "lex",
    }).toNumberArray()[0];
    skinIdx = s;
    hairIdx = h;
    render();
  };

  render();
}

export function mountMiniPalette(container, engine) {
  if (!container || container.dataset.mounted === "1") return;
  container.dataset.mounted = "1";

  const { schema } = engine;
  let paletteIndices = [0, 1, 2];

  container.innerHTML = `
    <div class="combin-rpg-card combin-rpg-mini">
      <div class="combin-rpg-mini-avatar" data-role="avatar"></div>
      <div class="combin-rpg-mini-body">
        <div class="combin-rpg-mini-head">
          <strong>Color Roles · Permutations (3! = 6)</strong>
          <div class="combin-rpg-head-actions">
            <span class="combin-rpg-pill" data-role="rank"></span>
            <button type="button" class="combin-rpg-btn combin-rpg-btn--sm" data-action="step">Gray +1</button>
            <button type="button" class="combin-rpg-btn combin-rpg-btn--sm" data-action="random">Random</button>
          </div>
        </div>
        <div class="combin-rpg-perm-row" data-role="pal-row"></div>
        <p class="combin-rpg-hint">Click ⇄ to swap two adjacent roles, or step through Gray order one swap at a time.</p>
      </div>
    </div>
  `;

  const avatarEl = container.querySelector('[data-role="avatar"]');
  const rankEl = container.querySelector('[data-role="rank"]');
  const palRowEl = container.querySelector('[data-role="pal-row"]');
  const dummyBuild = baseWarrior(engine);

  function render() {
    const r = Number(engine.wasm.permRank(paletteIndices, { order: "gray" })[0]);
    rankEl.textContent = `Gray rank ${r} / 5`;
    avatarEl.innerHTML = renderHeroSvg(
      schema,
      dummyBuild,
      { skinIdx: 1, hairIdx: 1, paletteIndices },
      { plain: true, compact: true },
    );

    palRowEl.replaceChildren();
    paletteIndices.forEach((pigIdx, pos) => {
      if (pos > 0) {
        const swap = document.createElement("button");
        swap.type = "button";
        swap.className = "combin-rpg-swap";
        swap.textContent = "⇄";
        swap.setAttribute("aria-label", `Swap ${schema.paletteRoles[pos - 1]} and ${schema.paletteRoles[pos]}`);
        swap.onclick = () => {
          const next = paletteIndices.slice();
          [next[pos - 1], next[pos]] = [next[pos], next[pos - 1]];
          paletteIndices = next;
          render();
        };
        palRowEl.append(swap);
      }
      const pig = schema.pigments[pigIdx];
      const tile = document.createElement("div");
      tile.className = "combin-rpg-swatch-tile";
      tile.innerHTML = `<i style="background:${pig.hex}"></i><div><span>${schema.paletteRoles[pos]}</span><strong>${pig.label}</strong></div>`;
      palRowEl.append(tile);
    });
  }

  container.querySelector('[data-action="step"]').onclick = () => {
    const cur = Number(engine.wasm.permRank(paletteIndices, { order: "gray" })[0]);
    paletteIndices = engine.wasm.permUnrank((cur + 1) % 6, 3, "gray").toNumberArray()[0];
    render();
  };
  container.querySelector('[data-action="random"]').onclick = () => {
    const r = Math.floor(Math.random() * 6);
    paletteIndices = engine.wasm.permUnrank(r, 3, "gray").toNumberArray()[0];
    render();
  };

  render();
}

export function mountMiniSkills(container, engine) {
  if (!container || container.dataset.mounted === "1") return;
  container.dataset.mounted = "1";

  const { schema } = engine;
  const warrior = schema.classes[0];
  let skillOrder = [0, 3];

  container.innerHTML = `
    <div class="combin-rpg-card combin-rpg-mini">
      <div class="combin-rpg-mini-avatar" data-role="avatar"></div>
      <div class="combin-rpg-mini-body">
        <div class="combin-rpg-mini-head">
          <strong>Warrior Loadout · Combinations C(4, 2) = 6</strong>
          <div class="combin-rpg-head-actions">
            <span class="combin-rpg-pill" data-role="rank"></span>
            <button type="button" class="combin-rpg-btn combin-rpg-btn--sm" data-action="random">Random</button>
          </div>
        </div>
        <div class="combin-rpg-chips" data-role="skills"></div>
        <p class="combin-rpg-hint">Pick exactly 2 stances. Selecting a new stance replaces the oldest one; order does not matter.</p>
      </div>
    </div>
  `;

  const avatarEl = container.querySelector('[data-role="avatar"]');
  const rankEl = container.querySelector('[data-role="rank"]');
  const skillsEl = container.querySelector('[data-role="skills"]');

  function render() {
    const sorted = skillOrder.slice().sort((a, b) => a - b);
    const r = Number(engine.wasm.combRank(sorted, { n: 4, order: "lex", isSorted: true })[0]);
    const build = baseWarrior(engine, sorted, [0, 0, 0, 0]);
    rankEl.textContent = `Rank ${r} / 5`;
    avatarEl.innerHTML = renderHeroSvg(
      schema,
      build,
      { skinIdx: 1, hairIdx: 1, paletteIndices: [0, 1, 2] },
      { compact: true, showSkillPips: true },
    );

    skillsEl.replaceChildren();
    warrior.skills.forEach((sk, i) => {
      const active = sorted.includes(i);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "combin-rpg-chip";
      btn.setAttribute("aria-pressed", String(active));
      btn.innerHTML = `<span>${sk.label}</span><small>${sk.ap} AP</small>`;
      btn.onclick = () => {
        if (active) return;
        skillOrder = [skillOrder[1], i];
        render();
      };
      skillsEl.append(btn);
    });
  }

  container.querySelector('[data-action="random"]').onclick = () => {
    const r = Math.floor(Math.random() * 6);
    skillOrder = engine.wasm.combUnrank(r, 2, { n: 4, order: "lex" }).toNumberArray()[0];
    render();
  };

  render();
}

export function mountMiniRelics(container, engine) {
  if (!container || container.dataset.mounted === "1") return;
  container.dataset.mounted = "1";

  const { schema } = engine;
  let mask = [1, 0, 1, 0];

  container.innerHTML = `
    <div class="combin-rpg-card combin-rpg-mini">
      <div class="combin-rpg-mini-avatar" data-role="avatar"></div>
      <div class="combin-rpg-mini-body">
        <div class="combin-rpg-mini-head">
          <strong>Relics · Subsets (2⁴ = 16)</strong>
          <div class="combin-rpg-head-actions">
            <span class="combin-rpg-pill" data-role="rank"></span>
            <button type="button" class="combin-rpg-btn combin-rpg-btn--sm" data-action="random">Random</button>
          </div>
        </div>
        <div class="combin-rpg-chips" data-role="relics"></div>
        <p class="combin-rpg-hint" data-role="stats-hint"></p>
      </div>
    </div>
  `;

  const avatarEl = container.querySelector('[data-role="avatar"]');
  const rankEl = container.querySelector('[data-role="rank"]');
  const relicsEl = container.querySelector('[data-role="relics"]');
  const statsHint = container.querySelector('[data-role="stats-hint"]');

  function render() {
    const r = Number(engine.wasm.subsetRank(mask, { order: "size" })[0]);
    const build = baseWarrior(engine, [0, 1], mask);
    rankEl.textContent = `Rank ${r} / 15`;
    avatarEl.innerHTML = renderHeroSvg(
      schema,
      build,
      { skinIdx: 1, hairIdx: 1, paletteIndices: [0, 1, 2] },
      { compact: true },
    );
    statsHint.textContent =
      `Mask [${mask.join(", ")}] · ATK ${build.stats.atk} · DEF ${build.stats.def} · SPD ${build.stats.spd} · MAG ${build.stats.mag}`;

    relicsEl.replaceChildren();
    schema.relics.forEach((rel, i) => {
      const active = mask[i] === 1;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "combin-rpg-chip";
      btn.setAttribute("aria-pressed", String(active));
      btn.textContent = rel.label;
      btn.onclick = () => {
        mask = mask.slice();
        mask[i] = active ? 0 : 1;
        render();
      };
      relicsEl.append(btn);
    });
  }

  container.querySelector('[data-action="random"]').onclick = () => {
    const r = Math.floor(Math.random() * 16);
    mask = engine.wasm.subsetUnrank(r, 4, "size").toNumberArray()[0];
    render();
  };

  render();
}
