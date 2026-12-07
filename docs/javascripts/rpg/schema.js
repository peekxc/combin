/** Shared RPG schema loader and deterministic combat scoring rules (mirrors examples/character.py). */

let cachedSchema = null;

export async function loadSchema() {
  if (cachedSchema) return cachedSchema;
  const url = new URL("../../assets/rpg-schema.json", import.meta.url);
  if (typeof fetch === "function" && url.protocol !== "file:") {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Failed to fetch rpg-schema.json (${res.status})`);
    cachedSchema = await res.json();
    return cachedSchema;
  }
  const { readFileSync } = await import("node:fs");
  cachedSchema = JSON.parse(readFileSync(url, "utf8"));
  return cachedSchema;
}

export function buildStats(schema, classIdx, skillIndices, relicMask) {
  const cls = schema.classes[classIdx];
  const stats = { ...cls.baseStats };
  for (const idx of skillIndices) {
    const key = cls.skills[idx].stat;
    stats[key] += 1;
  }
  for (let i = 0; i < relicMask.length; i++) {
    if (relicMask[i]) {
      const relic = schema.relics[i];
      for (const key of ["atk", "def", "spd", "mag"]) {
        stats[key] = Math.max(1, stats[key] + relic[key]);
      }
    }
  }
  return stats;
}

const CLASS_EDGE = [
  [0, 4, 1, -4],
  [-4, 0, 2, 4],
  [-1, -2, 0, 3],
  [4, -4, -3, 0],
];

export function matchupScore(schema, attacker, defender) {
  const aOff = attacker.stats.atk + attacker.stats.mag;
  const dOff = defender.stats.atk + defender.stats.mag;
  const aDur = attacker.stats.def + attacker.stats.spd;
  const dDur = defender.stats.def + defender.stats.spd;
  const raw = (aOff - dDur) - (dOff - aDur) + CLASS_EDGE[attacker.classIdx][defender.classIdx];
  const aCls = schema.classes[attacker.classIdx];
  const dCls = schema.classes[defender.classIdx];
  const aPow = attacker.skillIndices.reduce((s, i) => s + aCls.skills[i].power, 0);
  const dPow = defender.skillIndices.reduce((s, i) => s + dCls.skills[i].power, 0);
  return raw + Math.floor((aPow - dPow) / 4);
}

export function partySynergy(schema, decodedBuilds) {
  const classes = new Set(decodedBuilds.map((b) => b.classIdx));
  const tags = new Set();
  for (const b of decodedBuilds) {
    const cls = schema.classes[b.classIdx];
    for (const idx of b.skillIndices) tags.add(cls.skills[idx].tag);
  }
  const roleBonus = classes.size * 12;
  const tagBonus = tags.size * 5;
  const hasCombo = tags.has("setup") && (tags.has("strike") || tags.has("aoe")) ? 10 : 0;
  const hasSustain = tags.has("heal") && tags.has("guard") ? 8 : 0;
  const statTotal = decodedBuilds.reduce(
    (sum, b) => sum + b.stats.atk + b.stats.def + b.stats.spd + b.stats.mag,
    0,
  );
  return roleBonus + tagBonus + hasCombo + hasSustain + Math.floor(statTotal / 4);
}

export function turnScore(schema, decodedBuilds, enc) {
  const maxWave = Math.max(...enc.enemyWaves);
  const nTargeted = enc.spellTargets.reduce((a, b) => a + b, 0);
  const incomingAoe = nTargeted * (6 + maxWave);

  let damage = 0;
  let mitigated = 0;
  let healed = 0;
  let activeBuff = 0;
  let combos = 0;

  for (const slot of enc.initiative) {
    const hero = decodedBuilds[slot];
    const cls = schema.classes[hero.classIdx];
    const skill = cls.skills[hero.skillIndices[enc.actions[slot]]];
    const ap = enc.apSplit[slot];
    if (ap < skill.ap) {
      damage += 3;
      continue;
    }
    const extraAp = (ap - skill.ap) * 2;
    const statVal = hero.stats[skill.stat];
    let hit = skill.power + Math.floor(statVal / 2) + extraAp;
    if (skill.tag === "aoe") hit += maxWave * 2;
    if ((skill.tag === "strike" || skill.tag === "aoe" || skill.tag === "counter") && activeBuff > 0) {
      hit += activeBuff;
      combos += 1;
    }
    if (skill.tag === "counter" && enc.spellTargets[slot]) hit += 7;
    damage += hit;
    if (skill.tag === "setup") activeBuff += skill.buff;

    let block = skill.block;
    if (skill.tag === "dodge" && enc.spellTargets[slot]) block += 6 + maxWave;
    else if (skill.tag === "guard") block += nTargeted * 2;
    mitigated += block;
    healed += skill.heal * (nTargeted >= 2 ? 2 : 1);
  }

  const netTaken = Math.max(0, incomingAoe - mitigated);
  const effectiveHeal = Math.min(netTaken, healed);
  const blocked = Math.min(incomingAoe, mitigated);
  return {
    score: damage + effectiveHeal + blocked - netTaken,
    damage,
    blocked,
    healed: effectiveHeal,
    incoming: incomingAoe,
    combos,
  };
}
