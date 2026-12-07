/** Shared SVG renderer for 4 RPG classes, 3-role palette permutations, 4 relics, and enemy waves. */

const HAIR_PATHS = [
  // 0: crop
  '<path d="M111 116q-11-38 12-51 18-24 57-15 56 5 49 66l-14-19q-41 9-77-8Z" fill="#44342d"/>',
  // 1: sweep
  '<path d="M109 119q-12-42 14-60 33-22 76-10l-7 7q36 11 39 60l-14-10q-7-17-15-25-26 28-69 16Z" fill="#754f38"/>',
  // 2: curls
  '<path d="M109 118q-10-10-5-24-13-14 3-29-2-21 20-21 14-17 32-7 19-12 35 2 25-6 32 16 19 9 13 29 7 18-12 33l-11-19q-16 9-29-1-22 14-42-2-18 11-24-2Z" fill="#533f36"/>',
];

function classBackLayer(classId, pri, sec, acc) {
  if (classId === "cleric") {
    return (
      `<circle cx="170" cy="116" r="68" fill="none" stroke="${acc.hex}" stroke-width="6" stroke-opacity="0.7"/>` +
      `<circle cx="170" cy="116" r="76" fill="none" stroke="${acc.hex}" stroke-width="2" stroke-dasharray="5 6" stroke-opacity="0.65"/>`
    );
  }
  if (classId === "ranger") {
    // Quiver + arrow fletching peeking over left shoulder
    return (
      `<g transform="rotate(-18 120 190)">` +
      `<rect x="106" y="138" width="22" height="62" rx="6" fill="#7c5439" stroke="#26343b" stroke-width="2.5"/>` +
      `<path d="M112 138v-18m6 18v-22m6 22v-16" stroke="#26343b" stroke-width="2.5" stroke-linecap="round"/>` +
      `<path d="M108 124l4-8 4 8m2-4l4-8 4 8" fill="${acc.hex}" stroke="#26343b" stroke-width="1.5"/>` +
      `</g>`
    );
  }
  if (classId === "warrior") {
    // Broadsword hilted behind/right shoulder
    return (
      `<g transform="rotate(14 235 220)">` +
      `<path d="M236 92l10 14v112h-20V106Z" fill="#cfd8e0" stroke="#26343b" stroke-width="2.6"/>` +
      `<path d="M236 96v118" stroke="#8b9aa6" stroke-width="2"/>` +
      `<rect x="218" y="216" width="36" height="9" rx="3" fill="${acc.hex}" stroke="#26343b" stroke-width="2.5"/>` +
      `<rect x="231" y="225" width="10" height="24" rx="3" fill="#5e4332" stroke="#26343b" stroke-width="2.2"/>` +
      `<circle cx="236" cy="252" r="6" fill="${acc.hex}" stroke="#26343b" stroke-width="2"/>` +
      `</g>`
    );
  }
  return "";
}

function classTorsoAccent(classId, pri, sec, acc) {
  if (classId === "warrior") {
    return (
      // Steel-trimmed pauldrons + chest plate line
      `<path d="M110 184q12-16 32-8l-8 28q-18 2-24-20Z" fill="${sec.hex}"/>` +
      `<path d="M230 184q-12-16-32-8l8 28q18 2 24-20Z" fill="${sec.hex}"/>` +
      `<path d="M144 196h52l-6 46h-40Z" fill="${sec.hex}" fill-opacity="0.35"/>` +
      `<path d="M170 202l10 12-10 12-10-12Z" fill="${acc.hex}"/>`
    );
  }
  if (classId === "ranger") {
    return (
      // Diagonal scout cowl & leather cross-strap
      `<path d="M132 180q38 22 76 0l6 24q-44 18-88 0Z" fill="${sec.hex}"/>` +
      `<path d="M136 196l66 56" stroke="#5d4235" stroke-width="7" stroke-linecap="round"/>` +
      `<circle cx="170" cy="224" r="7" fill="${acc.hex}"/>`
    );
  }
  if (classId === "cleric") {
    return (
      // Vertical liturgical stole with accent cross-emblem
      `<path d="M152 182h36l6 108h-48Z" fill="${sec.hex}"/>` +
      `<path d="M170 198v32m-12-16h24" stroke="${acc.hex}" stroke-width="6" stroke-linecap="round"/>`
    );
  }
  // mage
  return (
    `<path d="M137 182l33 34 33-34l12 22-45 36-45-36Z" fill="${sec.hex}"/>` +
    `<path d="M170 218l7 10-7 10-7-10Z" fill="${acc.hex}"/>`
  );
}

function classHeadgear(classId, sec, acc) {
  if (classId === "mage") {
    return (
      `<g>` +
      `<ellipse cx="170" cy="78" rx="76" ry="16" fill="${sec.hex}"/>` +
      `<path d="M118 76q24-66 64-70-8 30 28 68Z" fill="${sec.hex}"/>` +
      `<path d="M122 73q48 12 94 0l-4-11q-44 10-86 0Z" fill="${acc.hex}"/>` +
      `<rect x="160" y="62" width="18" height="14" rx="2" fill="#f7e29c" stroke="#26343b" stroke-width="2"/>` +
      `</g>`
    );
  }
  if (classId === "warrior") {
    // Open-face iron brow circlet with accent plume crest
    return (
      `<g>` +
      `<path d="M164 46q6-24 22-22-4 14 6 24Z" fill="${acc.hex}"/>` +
      `<path d="M111 94q59-22 118 0l-4-15q-55-20-110 0Z" fill="#9fb0bd"/>` +
      `<path d="M170 74l9 12-9 10-9-10Z" fill="${acc.hex}"/>` +
      `</g>`
    );
  }
  if (classId === "ranger") {
    // Scout hood rim framing top of head
    return (
      `<path d="M104 114q-4-54 66-66 70 12 66 66l-14-14q-4-34-52-38-48 4-52 38Z" fill="${sec.hex}"/>` +
      `<path d="M170 50l8 11-8 8-8-8Z" fill="${acc.hex}"/>`
    );
  }
  // cleric: soft circlet with accent gem
  return (
    `<path d="M116 90q54-16 108 0" fill="none" stroke="${acc.hex}" stroke-width="6" stroke-linecap="round"/>` +
    `<circle cx="170" cy="82" r="7" fill="${sec.hex}"/>`
  );
}

function classWeaponFront(classId, pri, sec, acc) {
  if (classId === "warrior") {
    // Heater shield held on left side
    return (
      `<g transform="translate(64 205)">` +
      `<path d="M4 6h54v36q0 28-27 42Q4 70 4 42Z" fill="${pri.hex}" stroke="#26343b" stroke-width="3"/>` +
      `<path d="M11 13h40v28q0 20-20 31-20-11-20-31Z" fill="none" stroke="${sec.hex}" stroke-width="4"/>` +
      `<path d="M31 20v44M16 38h30" stroke="${acc.hex}" stroke-width="6" stroke-linecap="round"/>` +
      `</g>`
    );
  }
  if (classId === "ranger") {
    // Recurve bow held on right side
    return (
      `<g transform="translate(232 162)">` +
      `<path d="M14 6q34 48 0 116" fill="none" stroke="#7d5336" stroke-width="7" stroke-linecap="round"/>` +
      `<path d="M14 6l-3 116" stroke="#e2dfc9" stroke-width="2"/>` +
      `<path d="M4 64h38" stroke="#5d4235" stroke-width="3" stroke-linecap="round"/>` +
      `<path d="M40 58l10 6-10 6Z" fill="${acc.hex}" stroke="#26343b" stroke-width="1.8"/>` +
      `</g>`
    );
  }
  if (classId === "cleric") {
    // Radiant healing staff on right side
    return (
      `<g transform="translate(242 124)">` +
      `<path d="M18 44v166" stroke="#7d5336" stroke-width="7" stroke-linecap="round"/>` +
      `<circle cx="18" cy="28" r="19" fill="${acc.hex}" fill-opacity="0.28" stroke="${acc.hex}" stroke-width="2.5"/>` +
      `<path d="M18 13v30M6 28h24" stroke="${acc.hex}" stroke-width="5" stroke-linecap="round"/>` +
      `<circle cx="18" cy="28" r="5" fill="#fff9db" stroke="#26343b" stroke-width="1.5"/>` +
      `</g>`
    );
  }
  // mage: arcane crystal staff on right side
  return (
    `<g transform="translate(244 126)">` +
    `<path d="M16 42v166" stroke="#5c4236" stroke-width="7" stroke-linecap="round"/>` +
    `<path d="M4 40q12-28 24 0" fill="none" stroke="${sec.hex}" stroke-width="4" stroke-linecap="round"/>` +
    `<path d="M16 4l12 18-12 18-12-18Z" fill="${acc.hex}" stroke="#26343b" stroke-width="2.4"/>` +
    `<circle cx="16" cy="22" r="4" fill="#fff9db" stroke="none"/>` +
    `</g>`
  );
}

function relicBackMarkup(relicMask, sec) {
  // index 1 = cloak (rendered behind torso for clean silhouette framing)
  if (!relicMask[1]) return "";
  return `<path d="M124 184q-32 46-36 132 82 22 164 0-4-86-36-132Z" fill="${sec.dark}" stroke="#26343b" stroke-width="3" stroke-linejoin="round"/>`;
}

function relicFrontMarkup(relicMask, acc) {
  const parts = [];
  // 0: amulet (chest pendant)
  if (relicMask[0]) {
    parts.push(
      `<g>` +
      `<path d="M148 184q22 24 44 0" fill="none" stroke="#eab308" stroke-width="2.8"/>` +
      `<path d="M170 198l9 11-9 11-9-11Z" fill="#38bdf8" stroke="#26343b" stroke-width="2"/>` +
      `</g>`,
    );
  }
  // 2: lantern (warm glowing lantern hanging at left waist)
  if (relicMask[2]) {
    parts.push(
      `<g transform="translate(86 266)">` +
      `<circle cx="14" cy="24" r="22" fill="#fde047" fill-opacity="0.28" stroke="none"/>` +
      `<path d="M8 8h12l4 28H4Z" fill="#fef08a" stroke="#26343b" stroke-width="2.4"/>` +
      `<path d="M6 8h16M5 36h18" stroke="#785233" stroke-width="4" stroke-linecap="round"/>` +
      `<path d="M10 8q4-8 8 0" fill="none" stroke="#26343b" stroke-width="2"/>` +
      `</g>`,
    );
  }
  // 3: visor (sleek goggles/spectacles)
  if (relicMask[3]) {
    parts.push(
      `<g fill="#e0f2fe" fill-opacity="0.45" stroke="#26343b" stroke-width="3">` +
      `<rect x="126" y="119" width="35" height="24" rx="9"/>` +
      `<rect x="179" y="119" width="35" height="24" rx="9"/>` +
      `<path d="M161 130q9-5 18 0m-53 1-16-4m104 4 16-4" fill="none"/>` +
      `<circle cx="137" cy="127" r="3" fill="#ffffff" stroke="none"/>` +
      `<circle cx="190" cy="127" r="3" fill="#ffffff" stroke="none"/>` +
      `</g>`,
    );
  }
  return parts.join("");
}

/**
 * Render an RPG hero SVG from a decoded build + cosmetics.
 */
export function renderHeroSvg(
  schema,
  build,
  cosmetics,
  {
    compact = false,
    plain = false,
    neutralPalette = false,
    showBackdrop = true,
    showSkillPips = !compact && !plain,
    viewBox = compact ? "50 18 242 346" : "0 0 340 390",
  } = {},
) {
  const cls = schema.classes[build.classIdx];
  const skin = schema.skins[cosmetics.skinIdx];
  const neutralPri = { label: "Slate", hex: "#64748b", dark: "#334155" };
  const neutralSec = { label: "Mist", hex: "#94a3b8", dark: "#475569" };
  const neutralAcc = { label: "Brass", hex: "#cbd5e1", dark: "#64748b" };
  const pri = neutralPalette ? neutralPri : schema.pigments[cosmetics.paletteIndices[0]];
  const sec = neutralPalette ? neutralSec : schema.pigments[cosmetics.paletteIndices[1]];
  const acc = neutralPalette ? neutralAcc : schema.pigments[cosmetics.paletteIndices[2]];

  const relicMask = plain ? [0, 0, 0, 0] : build.relicMask;
  const relicNames = build.relicIds.length ? build.relicIds.join(", ") : "no relics";
  const label = plain
    ? `Adventurer: ${skin.label} skin, ${schema.hairs[cosmetics.hairIdx].label} hair, ${pri.label}/${sec.label}/${acc.label} palette`
    : `${cls.label} build #${build.rank}: ${skin.label} skin, ${pri.label}/${sec.label}/${acc.label} palette, skills ${build.skillIds.join(", ")}, ${relicNames}`;

  const bgFill = plain ? "#e2e8f0" : cls.bg;
  const ringStroke = plain ? "#64748b" : cls.color;

  let pipMarkup = "";
  if (showSkillPips) {
    const k = build.skillIndices.length;
    const spacing = 22;
    const startX = 170 - ((k - 1) * spacing) / 2;
    const pips = [];
    for (let i = 0; i < k; i++) {
      const cx = startX + i * spacing;
      pips.push(
        `<circle cx="${cx}" cy="364" r="8" fill="${cls.bg}" stroke="${cls.color}" stroke-width="2.2"/>` +
        `<circle cx="${cx}" cy="364" r="3.4" fill="${cls.color}"/>`,
      );
    }
    pipMarkup = `<g>${pips.join("")}</g>`;
  }

  const plainTorsoTrim =
    `<path d="M137 182l33 28 33-28l10 18-43 32-43-32Z" fill="${sec.hex}"/>` +
    `<path d="M170 212l7 10-7 10-7-10Z" fill="${acc.hex}"/>`;

  return (
    `<svg viewBox="${viewBox}" role="img" aria-label="${label}" xmlns="http://www.w3.org/2000/svg">` +
    (showBackdrop
      ? `<circle cx="170" cy="182" r="134" fill="${bgFill}" fill-opacity="0.72"/>` +
        `<circle cx="170" cy="182" r="114" fill="none" stroke="${ringStroke}" stroke-opacity="0.28" stroke-width="2" stroke-dasharray="5 8"/>`
      : "") +
    `<ellipse cx="170" cy="348" rx="96" ry="12" fill="#94a3b8" fill-opacity="0.34"/>` +
    relicBackMarkup(relicMask, sec) +
    (plain ? "" : classBackLayer(cls.id, pri, sec, acc)) +
    `<g stroke="#26343b" stroke-width="3" stroke-linejoin="round">` +
    // Trousers & boots
    `<path d="m126 262 42 1-6 64h-37Z" fill="#3f4b56"/>` +
    `<path d="m172 263 42-1 1 65h-37Z" fill="#3f4b56"/>` +
    `<path d="M126 317h36v22h-50q-3-14 14-22Z" fill="#7c5439"/>` +
    `<path d="M178 317h37q17 8 14 22h-51Z" fill="#7c5439"/>` +
    // Sleeves & hands
    `<path d="M135 182q-23-3-32 17l-17 47 26 10 27-46Z" fill="${pri.hex}"/>` +
    `<path d="M205 182q23-3 32 17l17 47-26 10-27-46Z" fill="${pri.hex}"/>` +
    `<path d="m86 243 24 10-4 13q-5 13-17 6-13-9-3-29Z" fill="${skin.hex}"/>` +
    `<path d="m254 243-24 10 4 13q5 13 17 6 13-9 3-29Z" fill="${skin.hex}"/>` +
    // Tunic / torso
    `<path d="M137 182h66q16 12 18 34l8 71q-28 11-59 11t-59-11l8-71q2-22 18-34Z" fill="${pri.hex}"/>` +
    (plain ? plainTorsoTrim : classTorsoAccent(cls.id, pri, sec, acc)) +
    // Belt & buckle
    `<path d="M116 251h108v16H116Z" fill="#6e4d3a"/>` +
    `<rect x="159" y="249" width="22" height="20" rx="3" fill="${acc.hex}"/>` +
    `<path d="M166 255h8v8h-8Z" fill="#6e4d3a" stroke-width="1"/>` +
    // Neck, ears & face
    `<path d="M153 157h34v28q-17 13-34 0Z" fill="${skin.hex}"/>` +
    `<circle cx="111" cy="131" r="12" fill="${skin.hex}"/>` +
    `<circle cx="229" cy="131" r="12" fill="${skin.hex}"/>` +
    `<rect x="110" y="77" width="120" height="101" rx="45" fill="${skin.hex}"/>` +
    `<g fill="#26343b" stroke="none"><ellipse cx="145" cy="132" rx="4" ry="5"/><ellipse cx="195" cy="132" rx="4" ry="5"/></g>` +
    `<path d="M161 151q9 9 18 0" fill="none" stroke-width="2.5" stroke-linecap="round"/>` +
    `<path d="M135 119q9-4 18 0m34 0q9-4 18 0" fill="none" stroke-width="2.3" stroke-linecap="round"/>` +
    HAIR_PATHS[cosmetics.hairIdx] +
    (plain ? "" : classHeadgear(cls.id, sec, acc)) +
    relicFrontMarkup(relicMask, acc) +
    `</g>` +
    (plain ? "" : classWeaponFront(cls.id, pri, sec, acc)) +
    pipMarkup +
    `</svg>`
  );
}

/** Render a goblin pack partition `(a_0, a_1, a_2)` as a crisp grouped SVG. */
export function renderEnemyWavesSvg(waves) {
  const rowH = 36;
  const height = waves.length * rowH + 10;
  const parts = [
    `<svg viewBox="0 0 216 ${height}" role="img" aria-label="Goblin packs ${waves.join(" + ")}" xmlns="http://www.w3.org/2000/svg">`,
  ];
  waves.forEach((count, row) => {
    const y = 6 + row * rowH;
    parts.push(
      `<rect x="4" y="${y}" width="208" height="28" rx="8" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.2"/>` +
      `<text x="12" y="${y + 18}" font-family="ui-monospace, monospace" font-size="10.5" font-weight="700" fill="#991b1b">P${row + 1}</text>`,
    );
    for (let i = 0; i < count; i++) {
      const cx = 48 + i * 24;
      const cy = y + 14;
      parts.push(
        `<g transform="translate(${cx} ${cy})">` +
        `<circle r="8.5" fill="#ef4444" stroke="#7f1d1d" stroke-width="1.5"/>` +
        `<path d="M-5-6l-3-5 6 2M5-6l3-5-6 2" fill="#ef4444" stroke="#7f1d1d" stroke-width="1.3"/>` +
        `<circle cx="-3" cy="-1" r="1.4" fill="#fef08a"/><circle cx="3" cy="-1" r="1.4" fill="#fef08a"/>` +
        `</g>`,
      );
    }
    parts.push(
      `<text x="202" y="${y + 18}" text-anchor="end" font-family="ui-monospace, monospace" font-size="10.5" font-weight="700" fill="#991b1b">×${count}</text>`,
    );
  });
  parts.push("</svg>");
  return parts.join("");
}
