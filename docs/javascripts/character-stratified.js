import {
  init,
  productCount,
  productRank,
  productUnrank,
  combCount,
  combUnrank,
  permCount,
  permUnrank,
  subsetCount,
  subsetRank,
  subsetUnrank,
} from "../assets/combin/dist/browser.js";

const SKINS = ["light", "warm", "deep"];
const HAIRS = ["crop", "sweep", "curls"];
const COATS = ["forest", "indigo", "clay"];
const SKILLS = ["moon", "leaf", "flame", "wave", "spark"];
const ITEMS = ["key", "potion", "compass"];
const ACCESSORIES = ["glasses", "scarf", "satchel", "pin"];

const SKIN_HEX = ["#f1c7a3", "#c99168", "#86573f"];
const COAT_HEX = ["#699d86", "#7485b0", "#cb8869"];

const AXIS_META = {
  skin: { idx: 0, labels: ["Light", "Warm", "Deep"], noun: "skins" },
  hair: { idx: 1, labels: ["Crop", "Sweep", "Curls"], noun: "hairs" },
  coat: { idx: 2, labels: ["Forest", "Indigo", "Clay"], noun: "coats" },
};

const ICON_MARKUP = {
  moon: '<path d="M19 16.5A9 9 0 0 1 7.5 4.3 9.2 9.2 0 1 0 19 16.5Z" fill="#b7adef" stroke="#554c85" stroke-width="1.5" stroke-linejoin="round"/>',
  leaf: '<path d="M4 19C0 6 12 3 21 3c0 10-5 18-17 16Z" fill="#a5d39a" stroke="#406b43" stroke-width="1.5"/><path d="m3 21 14-13" stroke="#406b43" stroke-width="1.5" stroke-linecap="round"/>',
  flame: '<path d="M12 2c4 5 2 7 6 10 6 8-5 15-12 8-5-5 1-8 2-12 1 3 2 4 3 4 2-4 0-7 1-10Z" fill="#eb9467" stroke="#9a4a32" stroke-width="1.4" stroke-linejoin="round"/>',
  wave: '<path d="M2 16C7 4 14 2 18 10c-5-2-7 6-2 7 3 1 4-2 6-2v5H2Z" fill="#8ec9df" stroke="#3b7288" stroke-width="1.5" stroke-linejoin="round"/>',
  spark: '<path d="m12 2 2.6 7.4L22 12l-7.4 2.6L12 22l-2.6-7.4L2 12l7.4-2.6Z" fill="#f5ce74" stroke="#9b7134" stroke-width="1.5" stroke-linejoin="round"/>',
  key: '<circle cx="7" cy="7" r="4.5" fill="#f3ce79" stroke="#805e32" stroke-width="1.8"/><path d="m10.5 10.5 10 10m-4-4 3-3m-6 0 3-3" fill="none" stroke="#805e32" stroke-width="3" stroke-linecap="round"/>',
  potion: '<path d="M9 3h6v6l5 7a4 4 0 0 1-3.5 5h-9A4 4 0 0 1 4 16l5-7Z" fill="#dfece9" stroke="#52626a" stroke-width="1.5" stroke-linejoin="round"/><path d="M6 15h12l2 3-2 3H6l-2-3Z" fill="#a98acb"/><path d="M8 3h8" stroke="#805e32" stroke-width="3" stroke-linecap="round"/>',
  compass: '<circle cx="12" cy="12" r="9" fill="#fff1c7" stroke="#805e32" stroke-width="2"/><path d="m16 6-3 7-5 5 2-7Z" fill="#bd5f4b" stroke="#805e32" stroke-linejoin="round"/>',
};

const HAIR_MARKUP = [
  '<path d="M111 117q-12-39 12-52 18-26 58-16 58 5 50 68l-14-20q-42 9-79-8Z" fill="#47362f"/>',
  '<path d="M109 120q-13-43 14-62 34-23 77-10l-7 7q37 11 40 62l-14-11q-7-17-15-25-26 29-71 17Z" fill="#77513b"/>',
  '<path d="M109 119q-10-10-5-24-14-15 3-30-2-22 20-22 14-18 33-7 20-13 36 2 26-6 33 17 20 9 13 30 8 19-12 34l-11-20q-17 9-30-1-22 14-43-2-18 11-24-2Z" fill="#564339"/>',
];

const ACC_MARKUP = [
  '<g fill="none" stroke="#34434b" stroke-width="3"><rect x="128" y="120" width="33" height="24" rx="8"/><rect x="179" y="120" width="33" height="24" rx="8"/><path d="M161 129q9-5 18 0m-51 1-16-4m100 4 16-4"/></g>',
  '<g fill="#c66b59" stroke="#743f39"><path d="m156 192 38 4-4 49-13-5-13 8Z"/><path d="M133 177q37 16 74 0l-3 22q-34 12-68 0Z"/></g>',
  '<g><path d="m132 188 70 91" fill="none" stroke="#5d4235" stroke-width="9"/><rect x="190" y="263" width="45" height="40" rx="9" fill="#ae7851"/><path d="M190 274q22 13 45 0v-3q0-8-8-8h-29q-8 0-8 8Z" fill="#c69265"/><circle cx="213" cy="279" r="3" fill="#f4ce81" stroke-width="1"/></g>',
  '<path d="m211 213 3 7 8 1-6 5 2 8-7-4-7 4 2-8-6-5 8-1Z" fill="#f5ce74" stroke="#805e32" stroke-width="1.5"/>',
];

function drawDistinct(total, count) {
  const swaps = new Map();
  const out = [];
  for (let i = 0; i < count; i++) {
    const j = i + Math.floor(Math.random() * (total - i));
    const valJ = swaps.has(j) ? swaps.get(j) : j;
    const valI = swaps.has(i) ? swaps.get(i) : i;
    swaps.set(j, valI);
    out.push(valJ);
  }
  return out;
}

function renderAvatarSvg(rank, app, sk, inv, mask) {
  const [skin, hair, coat] = app;
  const skinFill = SKIN_HEX[skin];
  const coatFill = COAT_HEX[coat];
  const accParts = [];
  const accNames = [];
  for (let i = 0; i < 4; i++) {
    if (mask[i]) {
      accParts.push(ACC_MARKUP[i]);
      accNames.push(ACCESSORIES[i]);
    }
  }
  const accDesc = accNames.length ? accNames.join(", ") : "no accessories";
  const label = `Adventurer #${rank}: ${SKINS[skin]} skin, ${HAIRS[hair]} hair, ${COATS[coat]} coat, skills ${SKILLS[sk[0]]}, ${SKILLS[sk[1]]}, ${accDesc}`;
  return (
    `<svg viewBox="58 34 224 328" role="img" aria-label="${label}" xmlns="http://www.w3.org/2000/svg">` +
    `<circle cx="170" cy="177" r="131" fill="#d4e5df"/>` +
    `<circle cx="170" cy="177" r="111" fill="none" stroke="#b3d0c5" stroke-dasharray="4 8"/>` +
    `<ellipse cx="170" cy="349" rx="102" ry="13" fill="#b6ccc5"/>` +
    `<g stroke="#26343b" stroke-width="3" stroke-linejoin="round">` +
    `<path d="m124 262 44 1-6 65h-39Z" fill="#424d55"/><path d="m172 263 44-1 1 66h-39Z" fill="#424d55"/>` +
    `<path d="M124 318h38v23h-53q-3-15 15-23Z" fill="#8b6043"/><path d="M178 318h39q18 8 15 23h-54Z" fill="#8b6043"/>` +
    `<path d="M135 182q-23-3-33 17l-17 48 27 10 27-47Z" fill="${coatFill}"/>` +
    `<path d="M205 182q23-3 33 17l17 48-27 10-27-47Z" fill="${coatFill}"/>` +
    `<path d="m85 244 25 10-4 13q-5 14-18 6-13-9-3-29Z" fill="${skinFill}"/>` +
    `<path d="m255 244-25 10 4 13q5 14 18 6 13-9 3-29Z" fill="${skinFill}"/>` +
    `<path d="M137 182h66q16 12 18 34l8 72q-28 11-59 11t-59-11l8-72q2-22 18-34Z" fill="${coatFill}"/>` +
    `<path d="M170 190v100" stroke="#26343b" stroke-opacity=".4"/>` +
    `<path d="m137 182 33 28 33-28" fill="#e2dfc9"/>` +
    `<path d="M115 251h110v17H115Z" fill="#805b45"/>` +
    `<rect x="159" y="249" width="22" height="21" rx="3" fill="#eccb81"/>` +
    `<path d="M166 255h9v9h-9Z" fill="#805b45" stroke-width="1"/>` +
    `<path d="M153 157h34v28q-17 13-34 0Z" fill="${skinFill}"/>` +
    `<circle cx="111" cy="131" r="12" fill="${skinFill}"/><circle cx="229" cy="131" r="12" fill="${skinFill}"/>` +
    `<rect x="110" y="77" width="120" height="101" rx="45" fill="${skinFill}"/>` +
    `<g fill="#26343b" stroke="none"><ellipse cx="145" cy="132" rx="4" ry="5"/><ellipse cx="195" cy="132" rx="4" ry="5"/></g>` +
    `<path d="M161 151q9 9 18 0" fill="none" stroke-width="2.5" stroke-linecap="round"/>` +
    `<path d="M135 119q9-4 18 0m34 0q9-4 18 0" fill="none" stroke-width="2.3" stroke-linecap="round"/>` +
    HAIR_MARKUP[hair] +
    accParts.join("") +
    `</g><g>` +
    `<circle cx="139" cy="222" r="13" fill="#f7f5e7" stroke="#26343b" stroke-width="1.5"/>` +
    `<g transform="translate(129 212) scale(0.8333)">${ICON_MARKUP[SKILLS[sk[0]]]}</g>` +
    `<circle cx="165" cy="228" r="12" fill="#f7f5e7" stroke="#26343b" stroke-width="1.5"/>` +
    `<g transform="translate(155 218) scale(0.8333)">${ICON_MARKUP[SKILLS[sk[1]]]}</g>` +
    `</g><g>` +
    `<g transform="translate(118 263)"><rect width="36" height="34" rx="7" fill="#f9f4dd" stroke="#26343b" stroke-width="2"/><g transform="translate(7 6) scale(0.9167)">${ICON_MARKUP[ITEMS[inv[0]]]}</g></g>` +
    `<g transform="translate(154 269)"><rect width="36" height="34" rx="7" fill="#f9f4dd" stroke="#26343b" stroke-width="2"/><g transform="translate(7 6) scale(0.9167)">${ICON_MARKUP[ITEMS[inv[1]]]}</g></g>` +
    `<g transform="translate(190 263)"><rect width="36" height="34" rx="7" fill="#f9f4dd" stroke="#26343b" stroke-width="2"/><g transform="translate(7 6) scale(0.9167)">${ICON_MARKUP[ITEMS[inv[2]]]}</g></g>` +
    `</g></svg>`
  );
}

function buildAppTuple(fixedAxis, fixedVal, freePair) {
  const out = [];
  let p = 0;
  for (let i = 0; i < 3; i++) {
    out.push(i === fixedAxis ? fixedVal : freePair[p++]);
  }
  return out;
}

export function sampleStratifiedRanks(stratAcc, stratApp, dims) {
  const [nApp, nSkill, nPerm, nSub] = dims;
  const total = Number(productCount(dims));

  if (!stratAcc && stratApp === "none") {
    return {
      ranks: drawDistinct(total, 30),
      cols: 6,
      rowLabels: null,
      colHeaders: null,
      strataCount: 1,
    };
  }

  if (stratAcc && stratApp === "none") {
    const ranks = [];
    for (let k = 0; k <= 4; k++) {
      const sDims = [nApp, nSkill, nPerm, Number(combCount(4, k))];
      const sTotal = Number(productCount(sDims));
      const draws = drawDistinct(sTotal, 6);
      const tuples = productUnrank(draws, sDims, { order: "lex" }).toNumberArray();
      for (const [rApp, rSkill, rPerm, rComb] of tuples) {
        const chosen = k === 0 ? [] : combUnrank(rComb, k, { n: 4, order: "lex" }).toNumberArray()[0];
        const mask = [0, 0, 0, 0];
        for (const idx of chosen) mask[idx] = 1;
        const rSub = Number(subsetRank(mask, { order: "size" })[0]);
        ranks.push(Number(productRank([rApp, rSkill, rPerm, rSub], dims, { order: "lex" })[0]));
      }
    }
    return {
      ranks,
      cols: 6,
      rowLabels: ["k=0", "k=1", "k=2", "k=3", "k=4"],
      colHeaders: null,
      strataCount: 5,
    };
  }

  const meta = AXIS_META[stratApp];
  const subAppCount = Number(productCount(3, 2)); // 9

  if (!stratAcc) {
    const ranks = [];
    const sDims = [subAppCount, nSkill, nPerm, nSub];
    const sTotal = Number(productCount(sDims));
    for (let val = 0; val < 3; val++) {
      const draws = drawDistinct(sTotal, 10);
      const tuples = productUnrank(draws, sDims, { order: "lex" }).toNumberArray();
      for (const [rSubApp, rSkill, rPerm, rSub] of tuples) {
        const freePair = productUnrank(rSubApp, 3, { repeat: 2, order: "lex" }).toNumberArray()[0];
        const appTuple = buildAppTuple(meta.idx, val, freePair);
        const rApp = Number(productRank(appTuple, 3, { repeat: 3, order: "lex" })[0]);
        ranks.push(Number(productRank([rApp, rSkill, rPerm, rSub], dims, { order: "lex" })[0]));
      }
    }
    return {
      ranks,
      cols: 5,
      rowLabels: [meta.labels[0], "", meta.labels[1], "", meta.labels[2], ""],
      colHeaders: null,
      strataCount: 3,
    };
  }

  const ranks = [];
  for (let k = 0; k <= 4; k++) {
    const sDims = [subAppCount, nSkill, nPerm, Number(combCount(4, k))];
    const sTotal = Number(productCount(sDims));
    for (let val = 0; val < 3; val++) {
      const draws = drawDistinct(sTotal, 2);
      const tuples = productUnrank(draws, sDims, { order: "lex" }).toNumberArray();
      for (const [rSubApp, rSkill, rPerm, rComb] of tuples) {
        const freePair = productUnrank(rSubApp, 3, { repeat: 2, order: "lex" }).toNumberArray()[0];
        const appTuple = buildAppTuple(meta.idx, val, freePair);
        const rApp = Number(productRank(appTuple, 3, { repeat: 3, order: "lex" })[0]);
        const chosen = k === 0 ? [] : combUnrank(rComb, k, { n: 4, order: "lex" }).toNumberArray()[0];
        const mask = [0, 0, 0, 0];
        for (const idx of chosen) mask[idx] = 1;
        const rSub = Number(subsetRank(mask, { order: "size" })[0]);
        ranks.push(Number(productRank([rApp, rSkill, rPerm, rSub], dims, { order: "lex" })[0]));
      }
    }
  }
  return {
    ranks,
    cols: 6,
    rowLabels: ["k=0", "k=1", "k=2", "k=3", "k=4"],
    colHeaders: [
      meta.labels[0],
      meta.labels[0],
      meta.labels[1],
      meta.labels[1],
      meta.labels[2],
      meta.labels[2],
    ],
    strataCount: 15,
  };
}

function renderMosaic(gridEl, summaryEl, result, dims, stratApp) {
  const { ranks, cols, rowLabels, colHeaders, strataCount } = result;
  const hasRows = rowLabels !== null;
  gridEl.className = hasRows ? "combin-char-grid combin-char-grid--labeled" : "combin-char-grid";
  gridEl.style.setProperty("--char-cols", String(cols));

  const subTuples = productUnrank(ranks, dims, { order: "lex" }).toNumberArray();
  const appRows = productUnrank(subTuples.map(t => t[0]), 3, { repeat: 3, order: "lex" }).toNumberArray();
  const skRows = combUnrank(subTuples.map(t => t[1]), 2, { n: 5, order: "lex" }).toNumberArray();
  const permRows = permUnrank(subTuples.map(t => t[2]), 3, "lex").toNumberArray();
  const subRows = subsetUnrank(subTuples.map(t => t[3]), 4, "size").toNumberArray();

  const accHist = [0, 0, 0, 0, 0];
  const appHist = [0, 0, 0];
  const trackAxis = stratApp === "none" ? 2 : AXIS_META[stratApp].idx;
  const trackNoun = stratApp === "none" ? "coats" : AXIS_META[stratApp].noun;

  const html = [];
  if (colHeaders) {
    if (hasRows) html.push('<div class="combin-char-colhead"></div>');
    for (const h of colHeaders) html.push(`<div class="combin-char-colhead">${h}</div>`);
  }

  for (let i = 0; i < ranks.length; i++) {
    if (hasRows && i % cols === 0) {
      const rlbl = rowLabels[Math.floor(i / cols)] ?? "";
      html.push(`<div class="combin-char-rowhead">${rlbl}</div>`);
    }
    const rk = ranks[i];
    const app = appRows[i];
    const sk = skRows[i];
    const inv = permRows[i];
    const mask = subRows[i];
    const accCount = mask[0] + mask[1] + mask[2] + mask[3];
    accHist[accCount] += 1;
    appHist[app[trackAxis]] += 1;

    const accNames = ACCESSORIES.filter((_, j) => mask[j]);
    const accText = accNames.length ? accNames.join(", ") : "none";
    const tup = subTuples[i].join("-");
    const tip =
      `Rank #${rk} (${tup}) | ${SKINS[app[0]]}, ${HAIRS[app[1]]}, ${COATS[app[2]]} | ` +
      `skills: ${SKILLS[sk[0]]}, ${SKILLS[sk[1]]} | belt: ${ITEMS[inv[0]]}, ${ITEMS[inv[1]]}, ${ITEMS[inv[2]]} | ` +
      `accessories (${accCount}): ${accText}`;
    html.push(
      `<div class="combin-char-tile" title="${tip}">` +
      renderAvatarSvg(rk, app, sk, inv, mask) +
      `<span class="combin-char-id">#${rk}</span></div>`
    );
  }

  gridEl.innerHTML = html.join("");
  if (summaryEl) {
    const modeLabel = strataCount === 1 ? "uniform (0 strata)" : `${strataCount} strata`;
    summaryEl.textContent =
      `30 characters · ${modeLabel} · accessories k = [${accHist.join(", ")}] · ${trackNoun} = [${appHist.join(", ")}]`;
  }
}

async function mountStratifiedDemo() {
  const gridEl = document.getElementById("combin-stratified-mosaic");
  const accInput = document.getElementById("combin-strat-acc");
  const appSelect = document.getElementById("combin-strat-app");
  const sampleBtn = document.getElementById("combin-strat-sample");
  const summaryEl = document.getElementById("combin-strat-summary");
  if (!gridEl || !accInput || !appSelect || !sampleBtn || sampleBtn.dataset.bound === "1") {
    return;
  }
  sampleBtn.dataset.bound = "1";

  try {
    await init();
    const dims = [
      Number(productCount(3, 3)),
      Number(combCount(5, 2)),
      Number(permCount(3)),
      Number(subsetCount(4)),
    ];
    const resample = () => {
      const result = sampleStratifiedRanks(accInput.checked, appSelect.value, dims);
      renderMosaic(gridEl, summaryEl, result, dims, appSelect.value);
    };
    sampleBtn.onclick = resample;
    accInput.onchange = resample;
    appSelect.onchange = resample;
  } catch (err) {
    if (summaryEl) {
      summaryEl.textContent = `Could not load combin-wasm (${err.message}). Serve docs over HTTP (e.g. just serve).`;
    }
  }
}

if (typeof document !== "undefined") {
  mountStratifiedDemo();
  document.addEventListener("DOMContentLoaded", mountStratifiedDemo);
  if (typeof window !== "undefined" && window.document$ && typeof window.document$.subscribe === "function") {
    window.document$.subscribe(mountStratifiedDemo);
  }
}
