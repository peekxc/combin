/** Tactical Encounter Sandbox: clean stacked layout preserving party on turn randomization. */

import { renderEnemyWavesSvg, renderHeroSvg } from "./avatar.js";
import { randomBigInt } from "./combin-spaces.js";
import { turnScore } from "./schema.js";

export function mountEncounterWidget(container, engine) {
  if (!container || container.dataset.mounted === "1") return;
  container.dataset.mounted = "1";

  const { schema } = engine;
  const allPacks = Array.from({ length: Number(engine.waveCount) }, (_, r) =>
    engine.wasm.npartUnrank(r, engine.enemyMinions, engine.enemyWaves).toNumberArray()[0],
  );

  // Balanced starting 4-hero party: Warrior, Ranger, Cleric, Mage
  let state = {
    partyBuilds: [22, 138, 294, 512],
    initiative: [1, 2, 0, 3],
    spellTargets: [1, 0, 1, 0],
    apSplit: [2, 1, 1, 2],
    actions: [1, 1, 1, 0],
    enemyWaves: [1, 2, 5],
  };
  let chainTwoMode = false;
  let targetOrder = [0, 2];

  container.innerHTML = `
    <div class="combin-rpg-card combin-rpg-encounter">
      <div class="combin-rpg-head">
        <div>
          <h3 class="combin-rpg-title">Tactical Encounter</h3>
        </div>
        <div class="combin-rpg-head-actions">
          <button type="button" class="combin-rpg-btn combin-rpg-btn--primary" data-action="random-turn">Randomize Turn</button>
          <button type="button" class="combin-rpg-btn" data-action="random-party">New Random Party</button>
        </div>
      </div>

      <div class="combin-rpg-enc-toolbar">
        <div class="combin-rpg-btn-group">
          <button type="button" class="combin-rpg-btn combin-rpg-btn--sm" data-action="gray-init">Swap Turn Order (Gray)</button>
          <label class="combin-rpg-toggle">
            <input type="checkbox" data-role="chain-toggle" />
            <span>Chain-2 Spell (exact 2 targets)</span>
          </label>
        </div>
        <div class="combin-rpg-btn-group">
          <button type="button" class="combin-rpg-btn combin-rpg-btn--accent combin-rpg-btn--sm" data-action="opt-init">Best Turn Order</button>
          <button type="button" class="combin-rpg-btn combin-rpg-btn--accent combin-rpg-btn--sm" data-action="opt-ap">Best AP Split</button>
          <button type="button" class="combin-rpg-btn combin-rpg-btn--accent combin-rpg-btn--sm" data-action="opt-actions">Best Actions</button>
        </div>
      </div>

      <div class="combin-rpg-arena-wrap">
        <div class="combin-rpg-arena-label">
          Turn order left to right (use ⇄ to swap) · click a portrait to toggle AoE target · assign 6 AP · pick each hero's action
        </div>
        <div class="combin-rpg-turn-track" data-role="turn-track"></div>
      </div>

      <div class="combin-rpg-enc-lower">
        <section class="combin-rpg-panel">
          <div class="combin-rpg-panel-head">
            <div>
              <strong>Goblin Packs</strong>
              <span class="combin-rpg-math">Partitions · 8 goblins in 3 packs</span>
            </div>
            <span class="combin-rpg-ranktag" data-role="wave-rank"></span>
          </div>
          <div class="combin-rpg-waves-svg" data-role="waves-svg"></div>
          <div class="combin-rpg-chips" data-role="wave-chips"></div>
          <p class="combin-rpg-hint">Larger packs make area spells (Volley, Fireball) hit harder, while evenly spread packs reduce burst.</p>
        </section>

        <section class="combin-rpg-panel combin-rpg-score-panel">
          <div class="combin-rpg-panel-head">
            <strong>Live Turn Outcome</strong>
            <span class="combin-rpg-score-big" data-role="score-big"></span>
          </div>
          <div class="combin-rpg-score-grid" data-role="score-grid"></div>
          <p class="combin-rpg-hint">Setup skills (Mark Target, Bless, Haste) boost allies acting <em>later</em> in turn order. Skills highlighted red need more AP.</p>
          <div class="combin-rpg-enc-idrow">
            <label>Encounter ID</label>
            <div class="combin-rpg-input-row">
              <input type="text" data-role="rank-input" spellcheck="false" autocomplete="off" aria-label="Encounter rank" />
              <button type="button" class="combin-rpg-btn combin-rpg-btn--sm" data-action="load">Load</button>
              <button type="button" class="combin-rpg-btn combin-rpg-btn--sm" data-action="copy">Copy</button>
            </div>
          </div>
        </section>
      </div>

      <p class="combin-rpg-status" data-role="notice" role="status"></p>
    </div>
  `;

  const q = (sel) => container.querySelector(sel);
  const rankInput = q('[data-role="rank-input"]');
  const chainToggle = q('[data-role="chain-toggle"]');
  const turnTrackEl = q('[data-role="turn-track"]');
  const waveRankEl = q('[data-role="wave-rank"]');
  const wavesSvgEl = q('[data-role="waves-svg"]');
  const waveChipsEl = q('[data-role="wave-chips"]');
  const scoreBigEl = q('[data-role="score-big"]');
  const scoreGridEl = q('[data-role="score-grid"]');
  const noticeEl = q('[data-role="notice"]');

  function clampActionsToParty() {
    state.partyBuilds.sort((a, b) => a - b);
    state.actions = state.partyBuilds.map((b, slot) => {
      const k = schema.classes[engine.buildClassIndex(b)].pick;
      return Math.min(state.actions[slot] ?? 0, k - 1);
    });
  }

  function adjustAp(slot, delta) {
    const next = state.apSplit.slice();
    if (delta > 0) {
      if (next[slot] >= engine.apBudget) return;
      let donor = -1;
      let maxVal = 0;
      for (let i = 0; i < 4; i++) {
        if (i !== slot && next[i] > maxVal) {
          maxVal = next[i];
          donor = i;
        }
      }
      if (donor === -1) return;
      next[donor] -= 1;
      next[slot] += 1;
    } else {
      if (next[slot] <= 0) return;
      const pos = state.initiative.indexOf(slot);
      const recv = state.initiative[(pos + 1) % 4];
      next[slot] -= 1;
      next[recv] += 1;
    }
    state.apSplit = next;
    render();
  }

  function render(notice = "") {
    clampActionsToParty();
    const globalRank = engine.encounterRank(state);
    const decodedEnc = engine.encounterUnrank(globalRank);
    const decodedBuilds = state.partyBuilds.map((b) => engine.decodeBuild(b));
    const ts = turnScore(schema, decodedBuilds, state);

    rankInput.value = globalRank.toString();
    noticeEl.textContent = notice;

    // Full-width 4-hero turn track
    turnTrackEl.replaceChildren();
    state.initiative.forEach((slot, turnPos) => {
      if (turnPos > 0) {
        const swap = document.createElement("button");
        swap.type = "button";
        swap.className = "combin-rpg-turn-swap";
        swap.textContent = "⇄";
        swap.title = `Swap Turn ${turnPos} and Turn ${turnPos + 1}`;
        swap.setAttribute("aria-label", `Swap turn ${turnPos} and turn ${turnPos + 1}`);
        swap.onclick = () => {
          const nextInit = state.initiative.slice();
          [nextInit[turnPos - 1], nextInit[turnPos]] = [nextInit[turnPos], nextInit[turnPos - 1]];
          state.initiative = nextInit;
          render();
        };
        turnTrackEl.append(swap);
      }

      const hero = decodedBuilds[slot];
      const cls = schema.classes[hero.classIdx];
      const cos = engine.decodeCosmetics(engine.defaultCosmeticForBuild(hero.rank));
      const targeted = state.spellTargets[slot] === 1;
      const ap = state.apSplit[slot];
      const actIdx = state.actions[slot];
      const chosenSkill = cls.skills[hero.skillIndices[actIdx]];
      const enoughAp = ap >= chosenSkill.ap;

      const card = document.createElement("div");
      card.className = "combin-rpg-turn-card" + (targeted ? " is-targeted" : "");
      card.innerHTML = `
        <div class="combin-rpg-turn-top">
          <span class="combin-rpg-turn-num">Turn ${turnPos + 1}</span>
          <span class="combin-rpg-cls-badge" style="color:${cls.color};background:${cls.bg}">${cls.label}</span>
        </div>
        <button type="button" class="combin-rpg-target-btn" data-toggle-target="${slot}" title="Click to toggle enemy AoE spell target">
          ${renderHeroSvg(schema, hero, cos, { compact: true })}
          <span class="combin-rpg-target-tag">${targeted ? "Targeted" : "Safe"}</span>
        </button>
        <div class="combin-rpg-ap-row">
          <span class="combin-rpg-ap-lbl">AP</span>
          <div class="combin-rpg-ap-ctrl">
            <button type="button" class="combin-rpg-ap-btn" data-ap-dec="${slot}" ${ap <= 0 ? "disabled" : ""}>−</button>
            <strong class="${enoughAp ? "" : "is-short"}">${ap}</strong>
            <button type="button" class="combin-rpg-ap-btn" data-ap-inc="${slot}" ${ap >= engine.apBudget ? "disabled" : ""}>+</button>
          </div>
        </div>
        <div class="combin-rpg-action-list">
          ${hero.skillIndices
            .map((skIdx, localIdx) => {
              const sk = cls.skills[skIdx];
              const active = localIdx === actIdx;
              const short = active && ap < sk.ap;
              return `<button type="button" class="combin-rpg-act-btn${short ? " is-short" : ""}" data-act-slot="${slot}" data-act-idx="${localIdx}" aria-pressed="${active}"><span>${sk.label}</span><small>${sk.ap} AP</small></button>`;
            })
            .join("")}
        </div>
      `;

      card.querySelector("[data-toggle-target]").onclick = () => {
        if (chainTwoMode) {
          if (state.spellTargets[slot] === 1) return;
          const nextOrder = targetOrder.slice(1).concat(slot);
          targetOrder = nextOrder;
          const nextMask = [0, 0, 0, 0];
          for (const s of nextOrder) nextMask[s] = 1;
          state.spellTargets = nextMask;
        } else {
          const nextMask = state.spellTargets.slice();
          nextMask[slot] = nextMask[slot] ? 0 : 1;
          state.spellTargets = nextMask;
        }
        render();
      };
      card.querySelector("[data-ap-dec]").onclick = () => adjustAp(slot, -1);
      card.querySelector("[data-ap-inc]").onclick = () => adjustAp(slot, 1);
      card.querySelectorAll("[data-act-slot]").forEach((btn) => {
        btn.onclick = () => {
          const nextActs = state.actions.slice();
          nextActs[slot] = Number(btn.dataset.actIdx);
          state.actions = nextActs;
          render();
        };
      });

      turnTrackEl.append(card);
    });

    // Goblin Packs (Partitions(8, 3))
    waveRankEl.textContent = `Rank ${decodedEnc.subRanks.wRank} / 4`;
    wavesSvgEl.innerHTML = renderEnemyWavesSvg(state.enemyWaves);
    waveChipsEl.replaceChildren();
    allPacks.forEach((w, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "combin-rpg-chip";
      btn.setAttribute("aria-pressed", String(idx === decodedEnc.subRanks.wRank));
      btn.textContent = w.join(" + ");
      btn.onclick = () => {
        state.enemyWaves = w.slice();
        render();
      };
      waveChipsEl.append(btn);
    });

    // Turn Outcome
    scoreBigEl.textContent = `${ts.score} pts`;
    scoreGridEl.innerHTML = `
      <div><span>Damage</span><strong>${ts.damage}</strong></div>
      <div><span>Combos</span><strong>${ts.combos}</strong></div>
      <div><span>Blocked</span><strong>${ts.blocked} / ${ts.incoming}</strong></div>
      <div><span>Healed</span><strong>+${ts.healed}</strong></div>
    `;
  }

  // Randomize Turn ONLY — keeps the current 4-hero party intact!
  q('[data-action="random-turn"]').onclick = () => {
    const iR = Math.floor(Math.random() * Number(engine.initCount));
    state.initiative = engine.wasm.permUnrank(iR, engine.partySize, "gray").toNumberArray()[0];

    if (chainTwoMode) {
      const cR = Math.floor(Math.random() * 6);
      const pair = engine.wasm.combUnrank(cR, 2, { n: engine.partySize, order: "lex" }).toNumberArray()[0];
      targetOrder = pair.slice();
      state.spellTargets = [0, 0, 0, 0];
      for (const s of pair) state.spellTargets[s] = 1;
    } else {
      const tR = Math.floor(Math.random() * Number(engine.targetCount));
      state.spellTargets = engine.wasm.subsetUnrank(tR, engine.partySize, "size").toNumberArray()[0];
    }

    const apR = Math.floor(Math.random() * Number(engine.apCount));
    state.apSplit = engine.wasm.compUnrank(apR, engine.apBudget, engine.partySize, "lex").toNumberArray()[0];

    const actDims = state.partyBuilds.map((b) => schema.classes[engine.buildClassIndex(b)].pick);
    const actTotal = Number(engine.wasm.productCount(actDims));
    const aR = Math.floor(Math.random() * actTotal);
    state.actions = engine.wasm.productUnrank(aR, actDims, { order: "lex" }).toNumberArray()[0];

    const wR = Math.floor(Math.random() * Number(engine.waveCount));
    state.enemyWaves = allPacks[wR].slice();
    render("Sampled a new tactical turn for your current 4-hero party.");
  };

  // New Random Party — replaces the party AND rolls a fresh turn
  q('[data-action="random-party"]').onclick = () => {
    const r = randomBigInt(engine.encounterCount);
    const dec = engine.encounterUnrank(r);
    state = {
      partyBuilds: dec.partyBuilds,
      initiative: dec.initiative,
      spellTargets: dec.spellTargets,
      apSplit: dec.apSplit,
      actions: dec.actions,
      enemyWaves: dec.enemyWaves,
    };
    chainTwoMode = false;
    chainToggle.checked = false;
    render("Drafted a fresh 4-hero party and combat turn.");
  };

  q('[data-action="gray-init"]').onclick = () => {
    state.initiative = engine.nextInitiativeGray(state.initiative);
    render("Swapped one adjacent pair in turn order (Gray step).");
  };

  chainToggle.onchange = () => {
    chainTwoMode = chainToggle.checked;
    if (chainTwoMode) {
      const active = state.spellTargets.flatMap((b, i) => (b ? [i] : []));
      targetOrder = active.length >= 2 ? active.slice(0, 2) : [0, 1];
      const nextMask = [0, 0, 0, 0];
      for (const s of targetOrder) nextMask[s] = 1;
      state.spellTargets = nextMask;
    }
    render();
  };

  q('[data-action="opt-init"]').onclick = () => {
    const decodedBuilds = state.partyBuilds.map((b) => engine.decodeBuild(b));
    let best = state.initiative;
    let bestScore = -Infinity;
    for (const perm of engine.allInitiatives()) {
      const sc = turnScore(schema, decodedBuilds, { ...state, initiative: perm }).score;
      if (sc > bestScore) {
        bestScore = sc;
        best = perm;
      }
    }
    state.initiative = best;
    render(`Checked all 24 turn orders → best score: ${bestScore} pts.`);
  };

  q('[data-action="opt-ap"]').onclick = () => {
    const decodedBuilds = state.partyBuilds.map((b) => engine.decodeBuild(b));
    let best = state.apSplit;
    let bestScore = -Infinity;
    for (const split of engine.allApSplits()) {
      const sc = turnScore(schema, decodedBuilds, { ...state, apSplit: split }).score;
      if (sc > bestScore) {
        bestScore = sc;
        best = split;
      }
    }
    state.apSplit = best;
    render(`Checked all 84 AP splits → best score: ${bestScore} pts.`);
  };

  q('[data-action="opt-actions"]').onclick = () => {
    const decodedBuilds = state.partyBuilds.map((b) => engine.decodeBuild(b));
    const tuples = engine.allActionTuples(state.partyBuilds);
    let best = state.actions;
    let bestScore = -Infinity;
    for (const act of tuples) {
      const sc = turnScore(schema, decodedBuilds, { ...state, actions: act }).score;
      if (sc > bestScore) {
        bestScore = sc;
        best = act;
      }
    }
    state.actions = best;
    render(`Checked all ${tuples.length} action combos → best score: ${bestScore} pts.`);
  };

  const loadRank = () => {
    const raw = rankInput.value.replace(/,/g, "").trim();
    if (!/^\d+$/.test(raw)) {
      noticeEl.textContent = "Enter a valid non-negative integer encounter ID.";
      return;
    }
    const r = BigInt(raw);
    if (r < 0n || r >= engine.encounterCount) {
      noticeEl.textContent = "Encounter ID is out of bounds.";
      return;
    }
    const dec = engine.encounterUnrank(r);
    state = {
      partyBuilds: dec.partyBuilds,
      initiative: dec.initiative,
      spellTargets: dec.spellTargets,
      apSplit: dec.apSplit,
      actions: dec.actions,
      enemyWaves: dec.enemyWaves,
    };
    chainTwoMode = false;
    chainToggle.checked = false;
    render();
  };
  q('[data-action="load"]').onclick = loadRank;
  rankInput.onkeydown = (e) => {
    if (e.key === "Enter") loadRank();
  };
  q('[data-action="copy"]').onclick = async () => {
    const txt = engine.encounterRank(state).toString();
    try {
      await navigator.clipboard.writeText(txt);
      noticeEl.textContent = "Copied encounter ID to clipboard.";
    } catch {
      rankInput.select();
    }
  };

  window.addEventListener("combin-rpg:send-party", (ev) => {
    if (ev.detail && Array.isArray(ev.detail.partyBuilds) && ev.detail.partyBuilds.length === 4) {
      state.partyBuilds = ev.detail.partyBuilds.slice().sort((a, b) => a - b);
      clampActionsToParty();
      render("Loaded your drafted 4-hero party into the encounter.");
      container.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  });

  render();
}
