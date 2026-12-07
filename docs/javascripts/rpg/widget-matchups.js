/** Visual #3 — Level 3A: 1v1 Combat Matchup Matrix (Builds × Builds & Arrangements). */

import { renderHeroSvg } from "./avatar.js";
import { drawDistinctNumbers } from "./combin-spaces.js";
import { matchupScore } from "./schema.js";

export function mountMatchupsWidget(container, engine) {
  if (!container || container.dataset.mounted === "1") return;
  container.dataset.mounted = "1";

  const { schema } = engine;
  // Balanced showcase roster covering all 4 classes
  let roster = [22, 74, 138, 294, 468, 598];
  let selI = 0;
  let selJ = 4;

  container.innerHTML = `
    <div class="combin-rpg-card">
      <div class="combin-rpg-head">
        <div>
          <h3 class="combin-rpg-title">1v1 Matchup Matrix</h3>
        </div>
        <div class="combin-rpg-head-actions">
          <button type="button" class="combin-rpg-btn combin-rpg-btn--primary" data-action="reroll">New 6-Hero Roster</button>
        </div>
      </div>

      <div class="combin-rpg-matchup-layout">
        <div class="combin-rpg-matrix-wrap">
          <div class="combin-rpg-matrix" data-role="matrix"></div>
          <p class="combin-rpg-hint">Click any cell to inspect that matchup. Hovering (row, col) highlights its mirror cell (col, row).</p>
        </div>

        <div class="combin-rpg-duel-card" data-role="duel"></div>
      </div>
    </div>
  `;

  const matrixEl = container.querySelector('[data-role="matrix"]');
  const duelEl = container.querySelector('[data-role="duel"]');

  function cellColor(score) {
    if (score === 0) return "rgba(148, 163, 184, 0.16)";
    const intensity = Math.min(1, Math.abs(score) / 14);
    return score > 0
      ? `rgba(22, 163, 74, ${(0.14 + 0.42 * intensity).toFixed(2)})`
      : `rgba(220, 38, 38, ${(0.14 + 0.42 * intensity).toFixed(2)})`;
  }

  function render() {
    const builds = roster.map((r) => engine.decodeBuild(r));
    const cosmetics = roster.map((r) => engine.decodeCosmetics(engine.defaultCosmeticForBuild(r)));

    // 7x7 grid: top-left corner + 6 col headers + 6 rows
    const cells = ['<div class="combin-rpg-mat-corner">ATK ╲ DEF</div>'];
    for (let j = 0; j < 6; j++) {
      cells.push(
        `<div class="combin-rpg-mat-hdr" title="${builds[j].classLabel} build #${builds[j].rank}">` +
          renderHeroSvg(schema, builds[j], cosmetics[j], { compact: true }) +
          `<span>#${builds[j].rank}</span></div>`,
      );
    }

    for (let i = 0; i < 6; i++) {
      cells.push(
        `<div class="combin-rpg-mat-hdr" title="${builds[i].classLabel} build #${builds[i].rank}">` +
          renderHeroSvg(schema, builds[i], cosmetics[i], { compact: true }) +
          `<span>#${builds[i].rank}</span></div>`,
      );
      for (let j = 0; j < 6; j++) {
        const sc = matchupScore(schema, builds[i], builds[j]);
        const sign = sc > 0 ? `+${sc}` : String(sc);
        const active = i === selI && j === selJ ? " is-selected" : "";
        const mRank = engine.matchupRank(roster[i], roster[j]);
        cells.push(
          `<button type="button" class="combin-rpg-mat-cell${active}" data-i="${i}" data-j="${j}" ` +
            `style="background:${cellColor(sc)}" ` +
            `title="${builds[i].classLabel} #${roster[i]} vs ${builds[j].classLabel} #${roster[j]} · Matchup #${mRank.toLocaleString("en-US")}">${sign}</button>`,
        );
      }
    }
    matrixEl.innerHTML = cells.join("");

    // Hover symmetry highlight + click selection
    const cellNodes = matrixEl.querySelectorAll(".combin-rpg-mat-cell");
    cellNodes.forEach((btn) => {
      const i = Number(btn.dataset.i);
      const j = Number(btn.dataset.j);
      btn.onmouseenter = () => {
        const mirror = matrixEl.querySelector(`.combin-rpg-mat-cell[data-i="${j}"][data-j="${i}"]`);
        if (mirror && mirror !== btn) mirror.classList.add("is-mirror");
      };
      btn.onmouseleave = () => {
        matrixEl.querySelectorAll(".is-mirror").forEach((el) => el.classList.remove("is-mirror"));
      };
      btn.onclick = () => {
        selI = i;
        selJ = j;
        render();
      };
    });

    // Duel Inspector
    const att = builds[selI];
    const def = builds[selJ];
    const attCos = cosmetics[selI];
    const defCos = cosmetics[selJ];
    const sc = matchupScore(schema, att, def);
    const mRank = engine.matchupRank(att.rank, def.rank);
    const dRankTxt =
      att.rank !== def.rank
        ? `Duel #${engine.duelRank(att.rank, def.rank).toLocaleString("en-US")}`
        : "Mirror match (not in Arrangements)";
    const verdict =
      sc > 0
        ? `${att.classLabel} leads by +${sc}`
        : sc < 0
          ? `${def.classLabel} leads by +${Math.abs(sc)}`
          : "Even matchup (0)";

    duelEl.innerHTML = `
      <div class="combin-rpg-duel-head">
        <strong>${verdict}</strong>
        <span class="combin-rpg-mono-muted">Product #${mRank.toLocaleString("en-US")} · ${dRankTxt}</span>
      </div>
      <div class="combin-rpg-duel-versus">
        <div class="combin-rpg-duel-side">
          <div class="combin-rpg-duel-avatar">${renderHeroSvg(schema, att, attCos, { compact: true })}</div>
          <span class="combin-rpg-cls-badge" style="color:${schema.classes[att.classIdx].color};background:${schema.classes[att.classIdx].bg}">${att.classLabel} #${att.rank}</span>
          <div class="combin-rpg-mini-stats">ATK ${att.stats.atk} · DEF ${att.stats.def} · SPD ${att.stats.spd} · MAG ${att.stats.mag}</div>
        </div>
        <div class="combin-rpg-vs-badge">VS</div>
        <div class="combin-rpg-duel-side">
          <div class="combin-rpg-duel-avatar">${renderHeroSvg(schema, def, defCos, { compact: true })}</div>
          <span class="combin-rpg-cls-badge" style="color:${schema.classes[def.classIdx].color};background:${schema.classes[def.classIdx].bg}">${def.classLabel} #${def.rank}</span>
          <div class="combin-rpg-mini-stats">ATK ${def.stats.atk} · DEF ${def.stats.def} · SPD ${def.stats.spd} · MAG ${def.stats.mag}</div>
        </div>
      </div>
      <div class="combin-rpg-duel-actions">
        <button type="button" class="combin-rpg-btn" data-action="step-def">Tweak Defender Build (+1)</button>
        <button type="button" class="combin-rpg-btn" data-action="swap-sides">Swap Attacker ⇄ Defender</button>
      </div>
    `;

    duelEl.querySelector('[data-action="step-def"]').onclick = () => {
      let next = engine.stepBuildLocal(roster[selJ], 1);
      while (roster.includes(next)) next = engine.stepBuildLocal(next, 1);
      roster[selJ] = next;
      render();
    };
    duelEl.querySelector('[data-action="swap-sides"]').onclick = () => {
      [selI, selJ] = [selJ, selI];
      render();
    };
  }

  container.querySelector('[data-action="reroll"]').onclick = () => {
    roster = drawDistinctNumbers(engine.buildCount, 6).sort((a, b) => a - b);
    selI = 0;
    selJ = 5;
    render();
  };

  render();
}
