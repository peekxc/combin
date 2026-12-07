/** Pure BigInt WASM mirror of examples/character.py across Levels 1–4. */

import {
  init,
  productCount,
  productRank,
  productUnrank,
  productSuccessor,
  combCount,
  combRank,
  combUnrank,
  combSuccessor,
  combBoundaryRanks,
  multisetCount,
  multisetRank,
  multisetUnrank,
  arrangementCount,
  arrangementRank,
  arrangementUnrank,
  permCount,
  permRank,
  permUnrank,
  permSuccessor,
  perms,
  subsetCount,
  subsetRank,
  subsetUnrank,
  compCount,
  compRank,
  compUnrank,
  comps,
  npartCount,
  npartRank,
  npartUnrank,
} from "../../assets/combin/dist/browser.js";
import { buildStats, loadSchema } from "./schema.js";

let readyPromise = null;

export async function createRpgEngine(wasmInitOverride = null) {
  if (!readyPromise) {
    readyPromise = (async () => {
      if (wasmInitOverride) await wasmInitOverride();
      else await init();
      const schema = await loadSchema();
      return new RpgEngine(schema);
    })();
  }
  return readyPromise;
}

export function randomBigInt(bound) {
  const max = BigInt(bound);
  if (max <= 0n) return 0n;
  if (max <= 0x1_0000_0000n) {
    return BigInt(Math.floor(Math.random() * Number(max)));
  }
  const bytes = new Uint32Array(2);
  if (typeof crypto !== "undefined" && crypto.getRandomValues) {
    crypto.getRandomValues(bytes);
  } else {
    bytes[0] = Math.floor(Math.random() * 0x1_0000_0000);
    bytes[1] = Math.floor(Math.random() * 0x1_0000_0000);
  }
  const hi = BigInt(bytes[0]);
  const lo = BigInt(bytes[1]);
  return ((hi << 32n) | lo) % max;
}

export function drawDistinctNumbers(total, count) {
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

export class RpgEngine {
  constructor(schema) {
    this.schema = schema;
    this.partySize = schema.partySize;
    this.apBudget = schema.apBudget;
    this.enemyMinions = schema.enemyMinions;
    this.enemyWaves = schema.enemyWaves;

    // Cosmetics: Appearance (3x3 = 9) x Palette (3! = 6) = 54
    this.nSkins = schema.skins.length;
    this.nHairs = schema.hairs.length;
    this.nPigments = schema.pigments.length;
    this.nRelics = schema.relics.length;
    this.appCount = Number(productCount([this.nSkins, this.nHairs]));
    this.palCount = Number(permCount(this.nPigments));
    this.cosmeticDims = [this.appCount, this.palCount];
    this.cosmeticCount = Number(productCount(this.cosmeticDims));

    // Builds: DisjointUnion over 4 classes of (ClassSkills x Relics)
    this.relicCount = Number(subsetCount(this.nRelics));
    this.classSkillCounts = schema.classes.map((c) => Number(combCount(c.skills.length, c.pick)));
    this.classBuildSizes = this.classSkillCounts.map((s) => s * this.relicCount);
    this.classOffsets = [0];
    for (const sz of this.classBuildSizes) {
      this.classOffsets.push(this.classOffsets[this.classOffsets.length - 1] + sz);
    }
    this.buildCount = this.classOffsets[this.classOffsets.length - 1];

    // Full Characters: Builds x Cosmetics = 35,424
    this.charCount = this.buildCount * this.cosmeticCount;

    // Level 3: Matchups, Duels, 4-Hero Parties, 4-Hero Multisets
    this.matchupCount = productCount([this.buildCount, this.buildCount]);
    this.duelCount = arrangementCount(this.buildCount, 2);
    this.partyCount = combCount(this.buildCount, this.partySize);
    this.partyMultisetCount = multisetCount(this.buildCount, this.partySize);

    // Level 4: 57-bit Encounter Space grouped by 35 class mixes Compositions(4, 4)
    this.initCount = permCount(this.partySize);
    this.targetCount = subsetCount(this.partySize);
    this.apCount = compCount(this.apBudget, this.partySize);
    this.waveCount = npartCount(this.enemyMinions, this.enemyWaves);
    this.classPicks = schema.classes.map((c) => c.pick);

    this.classMixes = comps(this.partySize, schema.classes.length, "lex").toNumberArray();
    this.mixPartyDims = [];
    this.mixActionDims = [];
    this.mixDims = [];
    this.mixSizes = [];
    this.mixOffsets = [0n];
    this.mixLookup = new Map();

    this.classMixes.forEach((mix, idx) => {
      this.mixLookup.set(mix.join(","), idx);
      const pDims = mix.map((cnt, c) =>
        cnt > 0 ? combCount(this.classBuildSizes[c], cnt) : 1n,
      );
      const pTotal = productCount(pDims);
      const aDims = [];
      for (let c = 0; c < mix.length; c++) {
        for (let t = 0; t < mix[c]; t++) aDims.push(this.classPicks[c]);
      }
      const aTotal = productCount(aDims);
      const dims = [pTotal, this.initCount, this.targetCount, this.apCount, aTotal, this.waveCount];
      const sz = productCount(dims);
      this.mixPartyDims.push(pDims);
      this.mixActionDims.push(aDims);
      this.mixDims.push(dims);
      this.mixSizes.push(sz);
      this.mixOffsets.push(this.mixOffsets[this.mixOffsets.length - 1] + sz);
    });
    this.encounterCount = this.mixOffsets[this.mixOffsets.length - 1];
  }

  // ---- Level 1: Builds & Characters ----

  defaultCosmeticForBuild(buildRank) {
    // Deterministic harmonious cosmetic style for a gameplay-only build
    const clsIdx = this.buildClassIndex(buildRank);
    const skin = (buildRank + clsIdx) % this.nSkins;
    const hair = Math.floor(buildRank / 7) % this.nHairs;
    const palRank = clsIdx % this.palCount;
    const appRank = Number(productRank([skin, hair], [this.nSkins, this.nHairs], { order: "lex" })[0]);
    return Number(productRank([appRank, palRank], this.cosmeticDims, { order: "lex" })[0]);
  }

  buildClassIndex(buildRank) {
    const r = Number(buildRank);
    for (let c = 0; c < this.classBuildSizes.length; c++) {
      if (r < this.classOffsets[c + 1]) return c;
    }
    throw new RangeError(`Build rank ${r} out of bounds`);
  }

  decodeBuild(buildRank) {
    const r = Number(buildRank);
    const classIdx = this.buildClassIndex(r);
    const local = r - this.classOffsets[classIdx];
    const cls = this.schema.classes[classIdx];
    const [skillRank, relicRank] = productUnrank(
      local,
      [this.classSkillCounts[classIdx], this.relicCount],
      { order: "lex" },
    ).toNumberArray()[0];
    const skillIndices = combUnrank(skillRank, cls.pick, {
      n: cls.skills.length,
      order: "lex",
    }).toNumberArray()[0];
    const relicMask = subsetUnrank(relicRank, this.nRelics, "size").toNumberArray()[0];
    const stats = buildStats(this.schema, classIdx, skillIndices, relicMask);
    return {
      rank: r,
      classIdx,
      classId: cls.id,
      classLabel: cls.label,
      skillRank,
      skillIndices,
      skillIds: skillIndices.map((i) => cls.skills[i].id),
      relicRank,
      relicMask,
      relicIds: relicMask.flatMap((b, i) => (b ? [this.schema.relics[i].id] : [])),
      stats,
    };
  }

  encodeBuild(classIdx, skillIndices, relicMask) {
    const cls = this.schema.classes[classIdx];
    const sorted = skillIndices.slice().sort((a, b) => a - b);
    const skillRank = Number(combRank(sorted, { n: cls.skills.length, order: "lex", isSorted: true })[0]);
    const relicRank = Number(subsetRank(relicMask, { order: "size" })[0]);
    const local = Number(
      productRank([skillRank, relicRank], [this.classSkillCounts[classIdx], this.relicCount], {
        order: "lex",
      })[0],
    );
    return this.classOffsets[classIdx] + local;
  }

  decodeCosmetics(cosmeticRank) {
    const [appRank, palRank] = productUnrank(cosmeticRank, this.cosmeticDims, {
      order: "lex",
    }).toNumberArray()[0];
    const [skinIdx, hairIdx] = productUnrank(appRank, [this.nSkins, this.nHairs], {
      order: "lex",
    }).toNumberArray()[0];
    const paletteIndices = permUnrank(palRank, this.nPigments, "gray").toNumberArray()[0];
    return {
      cosmeticRank: Number(cosmeticRank),
      appRank,
      palRank,
      skinIdx,
      hairIdx,
      paletteIndices,
    };
  }

  encodeCosmetics(skinIdx, hairIdx, paletteIndices) {
    const appRank = Number(productRank([skinIdx, hairIdx], [this.nSkins, this.nHairs], { order: "lex" })[0]);
    const palRank = Number(permRank(paletteIndices, { order: "gray" })[0]);
    return Number(productRank([appRank, palRank], this.cosmeticDims, { order: "lex" })[0]);
  }

  decodeCharacter(charRank) {
    const r = Number(charRank);
    const buildRank = Math.floor(r / this.cosmeticCount);
    const cosmeticRank = r % this.cosmeticCount;
    return {
      rank: r,
      build: this.decodeBuild(buildRank),
      cosmetics: this.decodeCosmetics(cosmeticRank),
    };
  }

  encodeCharacter(buildRank, cosmeticRank) {
    return Number(buildRank) * this.cosmeticCount + Number(cosmeticRank);
  }

  // ---- Level 2: Stratified Character Sampling ----

  sampleStratifiedCharacters(count, { byClass = false, byRelicCount = false, byPrimary = false } = {}) {
    const clsList = byClass ? [0, 1, 2, 3] : [null];
    const kList = byRelicCount ? [0, 1, 2, 3, 4] : [null];
    const priList = byPrimary ? [0, 1, 2] : [null];

    const strata = [];
    for (const c of clsList) {
      for (const k of kList) {
        for (const p of priList) {
          strata.push({ c, k, p });
        }
      }
    }

    const basePer = Math.floor(count / strata.length);
    let rem = count - basePer * strata.length;
    const ranks = [];
    const meta = [];

    for (const st of strata) {
      const nDraw = basePer + (rem > 0 ? 1 : 0);
      if (rem > 0) rem -= 1;
      const pool = this.enumerateStratumCandidates(st);
      const picks = drawDistinctNumbers(pool.length, Math.min(nDraw, pool.length));
      for (const idx of picks) {
        ranks.push(pool[idx]);
        meta.push(st);
      }
    }
    return { ranks, strata, meta };
  }

  enumerateStratumCandidates({ c, k, p }) {
    // Fast exact rank generation in the stratum via WASM unranking
    const classes = c === null ? [0, 1, 2, 3] : [c];
    const validRelicRanks = [];
    if (k === null) {
      for (let r = 0; r < this.relicCount; r++) validRelicRanks.push(r);
    } else {
      const kCount = Number(combCount(this.nRelics, k));
      for (let r = 0; r < kCount; r++) {
        const chosen = k === 0 ? [] : combUnrank(r, k, { n: this.nRelics, order: "lex" }).toNumberArray()[0];
        const mask = [0, 0, 0, 0];
        for (const idx of chosen) mask[idx] = 1;
        validRelicRanks.push(Number(subsetRank(mask, { order: "size" })[0]));
      }
    }

    const validPalRanks = [];
    for (let pr = 0; pr < this.palCount; pr++) {
      const perm = permUnrank(pr, this.nPigments, "gray").toNumberArray()[0];
      if (p === null || perm[0] === p) validPalRanks.push(pr);
    }

    const out = [];
    for (const clsIdx of classes) {
      const nSk = this.classSkillCounts[clsIdx];
      for (let sk = 0; sk < nSk; sk++) {
        for (const rr of validRelicRanks) {
          const buildR = this.classOffsets[clsIdx] + sk * this.relicCount + rr;
          for (let app = 0; app < this.appCount; app++) {
            for (const pr of validPalRanks) {
              const cosR = app * this.palCount + pr;
              out.push(buildR * this.cosmeticCount + cosR);
            }
          }
        }
      }
    }
    return out;
  }

  // ---- Level 3A: Matchups & Duels ----

  matchupRank(buildA, buildB) {
    return productRank([buildA, buildB], [this.buildCount, this.buildCount], { order: "lex" })[0];
  }

  matchupUnrank(rank) {
    return productUnrank(BigInt(rank), [this.buildCount, this.buildCount], { order: "lex" }).toNumberArray()[0];
  }

  duelRank(buildA, buildB) {
    return arrangementRank([buildA, buildB], this.buildCount)[0];
  }

  duelUnrank(rank) {
    return arrangementUnrank(BigInt(rank), 2, this.buildCount).toNumberArray()[0];
  }

  // ---- Level 3B: 4-Hero Parties ----

  partyUnrank(rank, { order = "gray", allowDuplicates = false } = {}) {
    if (allowDuplicates) {
      return multisetUnrank(BigInt(rank), this.partySize, { n: this.buildCount, order: "lex" }).toNumberArray()[0];
    }
    return combUnrank(BigInt(rank), this.partySize, { n: this.buildCount, order }).toNumberArray()[0];
  }

  partyRank(partyBuilds, { order = "gray", allowDuplicates = false } = {}) {
    const sorted = partyBuilds.slice().sort((a, b) => a - b);
    if (allowDuplicates) {
      return multisetRank(sorted, { n: this.buildCount, order: "lex" })[0];
    }
    return combRank(sorted, { n: this.buildCount, order, isSorted: true })[0];
  }

  partyGrayStep(partyBuilds, delta = 1) {
    const curRank = this.partyRank(partyBuilds, { order: "gray" });
    const nextRank = (curRank + BigInt(delta) + this.partyCount) % this.partyCount;
    return { rank: nextRank, builds: this.partyUnrank(nextRank, { order: "gray" }) };
  }

  partyBoundaryRanks(partyBuilds) {
    const lexRank = this.partyRank(partyBuilds, { order: "lex" });
    const raw = combBoundaryRanks(lexRank, this.partySize, { n: this.buildCount, order: "lex" });
    return Array.from(raw.data);
  }

  // ---- Level 4: 57-Bit Complete Encounter Space ----

  findMixIndex(globalRank) {
    const r = BigInt(globalRank);
    let lo = 0;
    let hi = this.mixSizes.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (r < this.mixOffsets[mid + 1]) hi = mid;
      else lo = mid + 1;
    }
    return lo;
  }

  encounterUnrank(rank) {
    const r = BigInt(rank);
    if (r < 0n || r >= this.encounterCount) {
      throw new RangeError(`Encounter rank ${r} out of range`);
    }
    const mixIdx = this.findMixIndex(r);
    const local = r - this.mixOffsets[mixIdx];
    const mix = this.classMixes[mixIdx];

    const tuple = productUnrank(local, this.mixDims[mixIdx], { order: "lex" }).data;
    const pRank = tuple[0];
    const iRank = Number(tuple[1]);
    const tRank = Number(tuple[2]);
    const apRank = Number(tuple[3]);
    const aRank = Number(tuple[4]);
    const wRank = Number(tuple[5]);

    const pSub = productUnrank(pRank, this.mixPartyDims[mixIdx], { order: "lex" }).data;
    const partyBuilds = [];
    for (let c = 0; c < mix.length; c++) {
      const cnt = mix[c];
      if (cnt === 0) continue;
      const chosen = combUnrank(pSub[c], cnt, {
        n: this.classBuildSizes[c],
        order: "lex",
      }).toNumberArray()[0];
      const off = this.classOffsets[c];
      for (const v of chosen) partyBuilds.push(off + v);
    }

    const initiative = permUnrank(iRank, this.partySize, "gray").toNumberArray()[0];
    const spellTargets = subsetUnrank(tRank, this.partySize, "size").toNumberArray()[0];
    const apSplit = compUnrank(apRank, this.apBudget, this.partySize, "lex").toNumberArray()[0];
    const actions = productUnrank(aRank, this.mixActionDims[mixIdx], { order: "lex" }).toNumberArray()[0];
    const enemyWaves = npartUnrank(wRank, this.enemyMinions, this.enemyWaves).toNumberArray()[0];

    return {
      rank: r,
      classMixIdx: mixIdx,
      classMix: mix,
      partyBuilds,
      initiative,
      spellTargets,
      apSplit,
      actions,
      enemyWaves,
      subRanks: { pRank, iRank, tRank, apRank, aRank, wRank },
    };
  }

  encounterRank(enc) {
    const sortedBuilds = enc.partyBuilds.slice().sort((a, b) => a - b);
    const perClass = this.classBuildSizes.map(() => []);
    for (const b of sortedBuilds) {
      const c = this.buildClassIndex(b);
      perClass[c].push(b - this.classOffsets[c]);
    }
    const mix = perClass.map((g) => g.length);
    const mixIdx = this.mixLookup.get(mix.join(","));
    if (mixIdx === undefined) throw new RangeError("Invalid party size for encounter");

    const pSub = perClass.map((group, c) =>
      group.length > 0
        ? combRank(group, { n: this.classBuildSizes[c], order: "lex", isSorted: true })[0]
        : 0n,
    );
    const pRank = productRank(pSub, this.mixPartyDims[mixIdx], { order: "lex" })[0];
    const iRank = permRank(enc.initiative, { order: "gray" })[0];
    const tRank = subsetRank(enc.spellTargets, { order: "size" })[0];
    const apRank = compRank(enc.apSplit, this.apBudget, "lex")[0];
    const aRank = productRank(enc.actions, this.mixActionDims[mixIdx], { order: "lex" })[0];
    const wRank = npartRank(enc.enemyWaves, this.enemyMinions, this.enemyWaves)[0];

    const local = productRank(
      [pRank, iRank, tRank, apRank, aRank, wRank],
      this.mixDims[mixIdx],
      { order: "lex" },
    )[0];
    return this.mixOffsets[mixIdx] + local;
  }

  allInitiatives() {
    return perms(this.partySize, "gray").toNumberArray();
  }

  allApSplits() {
    return comps(this.apBudget, this.partySize, "lex").toNumberArray();
  }

  allActionTuples(partyBuilds) {
    const dims = partyBuilds.map((b) => this.schema.classes[this.buildClassIndex(b)].pick);
    const total = Number(productCount(dims));
    const ranks = Array.from({ length: total }, (_, i) => i);
    return productUnrank(ranks, dims, { order: "lex" }).toNumberArray();
  }

  nextInitiativeGray(initiative) {
    const r = Number(permRank(initiative, { order: "gray" })[0]);
    const nextR = (r + 1) % Number(this.initCount);
    return permUnrank(nextR, this.partySize, "gray").toNumberArray()[0];
  }

  stepCosmeticGray(cosmeticRank) {
    const nextR = (Number(cosmeticRank) + 1) % this.cosmeticCount;
    return nextR;
  }

  stepBuildLocal(buildRank, delta = 1) {
    return (Number(buildRank) + delta + this.buildCount) % this.buildCount;
  }

  // Re-export helpers for widgets
  get wasm() {
    return {
      productCount,
      productRank,
      productUnrank,
      productSuccessor,
      combCount,
      combRank,
      combUnrank,
      combSuccessor,
      combBoundaryRanks,
      permCount,
      permRank,
      permUnrank,
      permSuccessor,
      subsetCount,
      subsetRank,
      subsetUnrank,
      compCount,
      compRank,
      compUnrank,
      npartCount,
      npartRank,
      npartUnrank,
    };
  }
}
