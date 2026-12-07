/** Visual #4 — Level 3B: 4-Hero Party Builder, Gray Single-Swap, & Bench-and-Scout. */

import { renderHeroSvg } from "./avatar.js";
import { drawDistinctNumbers, randomBigInt } from "./combin-spaces.js";
import { partySynergy } from "./schema.js";

export function mountPartyWidget(container, engine) {
  if (!container || container.dataset.mounted === "1") return;
  container.dataset.mounted = "1";

  const { schema } = engine;
  // Balanced initial 4-hero party: 1 Warrior, 1 Ranger, 1 Cleric, 1 Mage
  let partyBuilds = [22, 138, 294, 512];
  let allowDuplicates = false;
  let highlightBuild = null;
  let benchedSlot = null;

  container.innerHTML = `
    <div class="combin-rpg-card">
      <div class="combin-rpg-head">
        <div>
          <h3 class="combin-rpg-title" data-role="title">4-Hero Party Builder</h3>
        </div>
        <div class="combin-rpg-head-actions">
          <label class="combin-rpg-toggle">
            <input type="checkbox" data-role="dup-toggle" />
            <span>Allow duplicate builds</span>
          </label>
          <button type="button" class="combin-rpg-btn combin-rpg-btn--primary" data-action="random">Random Party</button>
        </div>
      </div>

      <div class="combin-rpg-party-bar">
        <div class="combin-rpg-party-rank">
          <label>Party Rank</label>
          <div class="combin-rpg-input-row">
            <input type="text" data-role="rank-input" spellcheck="false" autocomplete="off" aria-label="Party rank" />
            <button type="button" class="combin-rpg-btn" data-action="load">Load</button>
            <button type="button" class="combin-rpg-btn" data-action="copy">Copy</button>
          </div>
        </div>
        <div class="combin-rpg-synergy-box">
          <span>Party Synergy</span>
          <strong data-role="synergy-val"></strong>
        </div>
      </div>

      <div class="combin-rpg-party-grid" data-role="party-grid"></div>

      <div class="combin-rpg-party-toolbar">
        <div class="combin-rpg-btn-group">
          <button type="button" class="combin-rpg-btn" data-action="gray-prev">← Swap 1 Hero (Gray)</button>
          <button type="button" class="combin-rpg-btn" data-action="gray-next">Swap 1 Hero (Gray) →</button>
        </div>
        <button type="button" class="combin-rpg-btn combin-rpg-btn--accent" data-action="send-encounter">Send Party to Encounter ↓</button>
      </div>

      <div class="combin-rpg-scout" data-role="scout-panel" hidden></div>
      <p class="combin-rpg-status" data-role="notice" role="status"></p>
    </div>
  `;

  const q = (sel) => container.querySelector(sel);
  const titleEl = q('[data-role="title"]');
  const dupToggle = q('[data-role="dup-toggle"]');
  const rankInput = q('[data-role="rank-input"]');
  const synergyEl = q('[data-role="synergy-val"]');
  const gridEl = q('[data-role="party-grid"]');
  const scoutEl = q('[data-role="scout-panel"]');
  const noticeEl = q('[data-role="notice"]');
  const prevBtn = q('[data-action="gray-prev"]');
  const nextBtn = q('[data-action="gray-next"]');

  function currentRank() {
    return engine.partyRank(partyBuilds, {
      order: allowDuplicates ? "lex" : "gray",
      allowDuplicates,
    });
  }

  function render(notice = "") {
    partyBuilds.sort((a, b) => a - b);
    const decoded = partyBuilds.map((b) => engine.decodeBuild(b));
    const syn = partySynergy(schema, decoded);
    const rk = currentRank();

    titleEl.textContent = allowDuplicates
      ? "4-Hero Party Builder · Multisets"
      : "4-Hero Party Builder · Combinations";
    rankInput.value = rk.toString();
    synergyEl.textContent = `${syn} pts`;
    prevBtn.disabled = allowDuplicates;
    nextBtn.disabled = allowDuplicates;
    noticeEl.textContent = notice;

    gridEl.replaceChildren();
    decoded.forEach((hero, slot) => {
      const cls = schema.classes[hero.classIdx];
      const cos = engine.decodeCosmetics(engine.defaultCosmeticForBuild(hero.rank));
      const isNew = highlightBuild !== null && hero.rank === highlightBuild;
      const isBenched = benchedSlot === slot;

      const card = document.createElement("div");
      card.className =
        "combin-rpg-hero-card" +
        (isNew ? " is-swapped" : "") +
        (isBenched ? " is-benched" : "");
      card.innerHTML = `
        <div class="combin-rpg-hero-card-top">
          <span class="combin-rpg-cls-badge" style="color:${cls.color};background:${cls.bg}">${cls.label}</span>
          <code>#${hero.rank}</code>
        </div>
        <div class="combin-rpg-hero-svg">${renderHeroSvg(schema, hero, cos, { compact: true })}</div>
        <div class="combin-rpg-hero-skills">${hero.skillIndices.map((i) => cls.skills[i].label).join(" · ")}</div>
        <div class="combin-rpg-hero-card-foot">
          <button type="button" class="combin-rpg-btn combin-rpg-btn--sm" data-bench="${slot}" ${allowDuplicates ? "disabled" : ""}>
            ${isBenched ? "Benched" : "Bench & Scout"}
          </button>
        </div>
      `;
      card.querySelector("[data-bench]").onclick = () => {
        benchedSlot = benchedSlot === slot ? null : slot;
        highlightBuild = null;
        render();
      };
      gridEl.append(card);
    });

    renderScoutPanel(decoded, syn);
  }

  function renderScoutPanel(decoded, currentSyn) {
    if (benchedSlot === null || allowDuplicates) {
      scoutEl.hidden = true;
      scoutEl.innerHTML = "";
      return;
    }
    scoutEl.hidden = false;
    const kept = partyBuilds.filter((_, i) => i !== benchedSlot);
    const faces = engine.partyBoundaryRanks(partyBuilds);
    // Find the exact 3-hero sub-party rank corresponding to dropping benchedSlot
    const subRank = engine.wasm.combRank(kept, {
      n: engine.buildCount,
      order: "lex",
      isSorted: true,
    })[0];

    // Evaluate 64 random candidate replacements in WASM and surface top 4
    const pool = drawDistinctNumbers(engine.buildCount, 72).filter((b) => !partyBuilds.includes(b)).slice(0, 64);
    const scored = pool.map((cand) => {
      const nextParty = kept.concat(cand).sort((a, b) => a - b);
      const nextSyn = partySynergy(schema, nextParty.map((b) => engine.decodeBuild(b)));
      return { cand, nextSyn, delta: nextSyn - currentSyn };
    });
    scored.sort((a, b) => b.delta - a.delta);
    const top4 = scored.slice(0, 4);

    scoutEl.innerHTML = `
      <div class="combin-rpg-scout-head">
        <div>
          <strong>Scout Replacements for Slot ${benchedSlot + 1}</strong>
          <span class="combin-rpg-mono-muted">3-hero sub-party rank (via <code>combBoundaryRanks</code>): #${subRank.toLocaleString("en-US")} · all 4 faces: [${faces.map((f) => f.toLocaleString("en-US")).join(", ")}]</span>
        </div>
        <button type="button" class="combin-rpg-btn combin-rpg-btn--sm" data-action="close-scout">Close</button>
      </div>
      <div class="combin-rpg-scout-grid">
        ${top4
          .map(({ cand, nextSyn, delta }) => {
            const h = engine.decodeBuild(cand);
            const c = schema.classes[h.classIdx];
            const cos = engine.decodeCosmetics(engine.defaultCosmeticForBuild(cand));
            const deltaTxt = delta >= 0 ? `+${delta}` : String(delta);
            return `
              <button type="button" class="combin-rpg-scout-card" data-recruit="${cand}">
                <div class="combin-rpg-scout-svg">${renderHeroSvg(schema, h, cos, { compact: true })}</div>
                <span class="combin-rpg-cls-badge" style="color:${c.color};background:${c.bg}">${c.label} #${cand}</span>
                <strong>${nextSyn} pts (${deltaTxt})</strong>
              </button>`;
          })
          .join("")}
      </div>
    `;

    scoutEl.querySelector('[data-action="close-scout"]').onclick = () => {
      benchedSlot = null;
      render();
    };
    scoutEl.querySelectorAll("[data-recruit]").forEach((btn) => {
      btn.onclick = () => {
        const cand = Number(btn.dataset.recruit);
        partyBuilds = kept.concat(cand).sort((a, b) => a - b);
        highlightBuild = cand;
        benchedSlot = null;
        render(`Recruited build #${cand} into the party.`);
      };
    });
  }

  function stepGray(delta) {
    if (allowDuplicates) return;
    const prevSet = new Set(partyBuilds);
    const next = engine.partyGrayStep(partyBuilds, delta);
    const incoming = next.builds.find((b) => !prevSet.has(b)) ?? null;
    const outgoing = partyBuilds.find((b) => !next.builds.includes(b)) ?? null;
    partyBuilds = next.builds;
    highlightBuild = incoming;
    benchedSlot = null;
    render(`Gray step: swapped out #${outgoing} → swapped in #${incoming} (3 heroes unchanged).`);
  }

  prevBtn.onclick = () => stepGray(-1);
  nextBtn.onclick = () => stepGray(1);

  dupToggle.onchange = () => {
    allowDuplicates = dupToggle.checked;
    benchedSlot = null;
    highlightBuild = null;
    if (!allowDuplicates && new Set(partyBuilds).size < 4) {
      partyBuilds = drawDistinctNumbers(engine.buildCount, 4).sort((a, b) => a - b);
    }
    render();
  };

  q('[data-action="random"]').onclick = () => {
    const bound = allowDuplicates ? engine.partyMultisetCount : engine.partyCount;
    const r = randomBigInt(bound);
    partyBuilds = engine.partyUnrank(r, {
      order: allowDuplicates ? "lex" : "gray",
      allowDuplicates,
    });
    highlightBuild = null;
    benchedSlot = null;
    render(`Unranked party #${r.toLocaleString("en-US")} live in WASM.`);
  };

  const loadRank = () => {
    const raw = rankInput.value.replace(/,/g, "").trim();
    const bound = allowDuplicates ? engine.partyMultisetCount : engine.partyCount;
    if (!/^\d+$/.test(raw)) {
      noticeEl.textContent = `Enter an integer between 0 and ${(bound - 1n).toLocaleString("en-US")}.`;
      return;
    }
    const r = BigInt(raw);
    if (r < 0n || r >= bound) {
      noticeEl.textContent = `Rank out of range [0, ${(bound - 1n).toLocaleString("en-US")}].`;
      return;
    }
    partyBuilds = engine.partyUnrank(r, {
      order: allowDuplicates ? "lex" : "gray",
      allowDuplicates,
    });
    highlightBuild = null;
    benchedSlot = null;
    render();
  };
  q('[data-action="load"]').onclick = loadRank;
  rankInput.onkeydown = (e) => {
    if (e.key === "Enter") loadRank();
  };
  q('[data-action="copy"]').onclick = async () => {
    const txt = currentRank().toString();
    try {
      await navigator.clipboard.writeText(txt);
      noticeEl.textContent = `Copied party rank ${BigInt(txt).toLocaleString("en-US")}.`;
    } catch {
      rankInput.select();
    }
  };
  q('[data-action="send-encounter"]').onclick = () => {
    if (new Set(partyBuilds).size < 4) {
      noticeEl.textContent = "Encounter sandbox requires 4 distinct hero builds (turn off duplicate builds first).";
      return;
    }
    window.dispatchEvent(
      new CustomEvent("combin-rpg:send-party", { detail: { partyBuilds: partyBuilds.slice() } }),
    );
    noticeEl.textContent = "Sent this 4-hero party to the Tactical Encounter sandbox below!";
  };

  render();
}
