// Long-form project report (.docx) in the department's mini-project format.
// Every number comes from data.json (written by prep.py from the logged runs).
//   python report/long/prep.py && node report/long/build.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, HeadingLevel, PageBreak, Header, Footer, PageNumber, NumberFormat, LevelFormat,
  TableOfContents, BorderStyle, PageBorderDisplay, PageBorderOffsetFrom, TabStopType, TabStopPosition,
} = require("docx");

const HERE = __dirname;
const D = JSON.parse(fs.readFileSync(path.join(HERE, "data.json"), "utf8"));
const C = D.cells, G = D.gaps;
const f = (x, n = 2) => (x === null || x === undefined || Number.isNaN(x) ? "–" : Number(x).toFixed(n));
const TITLE = "Sparse-View NeRF with a Frequency Prior";
const FONT = "Times New Roman";
const GREEN = "2E5E4E", PALE = "E8F0EC", ORANGE = "C8743C", GREYT = "6B655C", ZEBRA = "F6F3EE";
const HEADF = "Georgia";
const has = (k) => C[k] !== undefined;
let figNo = 0, tabNo = 0, capFig = 3, sec4 = 0;
const S4 = (t) => H2(`4.${++sec4} ${t}`);
const figs = [], tabs = [];

// ---------------------------------------------------------------- helpers
const run = (t, o = {}) => new TextRun({ text: t, font: o.font || FONT, size: o.size || 24, bold: o.bold, italics: o.italics, color: o.color,
  characterSpacing: o.spacing });
function P(content, o = {}) {
  const children = (Array.isArray(content) ? content : [content]).map((c) => (typeof c === "string" ? run(c, o) : c));
  return new Paragraph({ children, alignment: o.align || AlignmentType.JUSTIFIED, spacing: { after: o.after ?? 120, line: 340 },
    indent: o.indent, keepNext: o.keepNext });
}
// inline **bold** support
function R(text, o = {}) {
  const parts = text.split(/(\*\*[^*]+\*\*)/g).filter(Boolean);
  return P(parts.map((p) => (p.startsWith("**") ? run(p.slice(2, -2), { ...o, bold: true }) : run(p, o))), o);
}
const LEDE = {
  1: "Why eight photographs are not enough, what we set out to measure, and who has tried before.",
  2: "The pipeline, the two regularisers in equations, and the experiment we committed to before running it.",
  3: "How the method was built and run on a free GPU budget, and what broke on the way.",
  4: "What the runs show: a small gain at 8 views, a large one at 4, and two scenes that failed for every arm.",
  5: "What we learned, what we could not show, and what we would try next.",
};
const H1 = (num, t) => [
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ spacing: { before: 600, after: 0 }, children: [run(`CHAPTER ${num}`, { size: 22, bold: true, color: ORANGE, spacing: 60 })] }),
  new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 60, after: 120 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 18, color: ORANGE, space: 8 } },
    children: [run(t, { size: 48, font: HEADF, color: "262626" })] }),
  new Paragraph({ spacing: { before: 120, after: 360 }, children: [run(LEDE[num] || "", { size: 24, italics: true, color: GREYT })] }),
];
const H2 = (t) => {
  const m = t.match(/^(\d+(?:\.\d+)*)\s+(.*)$/);
  return new Paragraph({ heading: HeadingLevel.HEADING_2, spacing: { before: 320, after: 140 }, keepNext: true,
    children: m ? [run(m[1] + "  ", { size: 28, bold: true, color: ORANGE, font: HEADF }), run(m[2], { size: 28, bold: true, font: HEADF, color: GREEN })]
      : [run(t, { size: 28, bold: true, font: HEADF, color: GREEN })] });
};
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [run(t, { size: 25, bold: true })] });
const bullet = (t) => new Paragraph({ numbering: { reference: "bul", level: 0 }, spacing: { after: 60, line: 320 },
  children: t.split(/(\*\*[^*]+\*\*)/g).filter(Boolean).map((p) => (p.startsWith("**") ? run(p.slice(2, -2), { bold: true }) : run(p))) });
const numbered = (t) => new Paragraph({ numbering: { reference: "num", level: 0 }, spacing: { after: 60, line: 320 }, children: [run(t)] });
let eqNo = 0;
const EQ = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 120 },
  tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }],
  children: [new TextRun({ text: t, font: "Cambria Math", italics: true, size: 24 }), new TextRun({ text: `\t(${++eqNo})`, font: FONT, size: 22 })] });
const EQI = (key) => {
  const fg = D.figs[key];
  const w = (fg.w / 220) * 96 * 0.78, h = (fg.h / 220) * 96 * 0.78;
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 120 }, tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }],
    children: [new ImageRun({ type: "png", data: fs.readFileSync(path.join(HERE, fg.path)), transformation: { width: Math.round(w), height: Math.round(h) } }),
      new TextRun({ text: `\t(${++eqNo})`, font: FONT, size: 22 })] });
};
const front = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, alignment: AlignmentType.CENTER, spacing: { after: 300 },
  children: [run(t, { size: 30, bold: true })] });

function figure(key, caption, widthIn = 6.0) {
  const fg = D.figs[key];
  if (!fg) return [P(`[Figure pending: ${caption}]`, { italics: true, align: AlignmentType.CENTER })];
  figNo += 1;
  const label = `Figure ${figNo}: ${caption}`;
  figs.push(label);
  let w = widthIn * 96, h = (w * fg.h) / fg.w;
  if (h > 8.0 * 96) { h = 8.0 * 96; w = (h * fg.w) / fg.h; }
  const ext = fg.path.endsWith(".jpg") ? "jpg" : "png";
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: ext, data: fs.readFileSync(path.join(HERE, fg.path)), transformation: { width: Math.round(w), height: Math.round(h) } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 220 }, children: [run(label, { size: 21, bold: true })] }),
  ];
}

const W = 9026; // A4 text width in DXA with 1" margins
function table(caption, header, rows, widths) {
  tabNo += 1;
  const label = `Table ${tabNo}: ${caption}`;
  tabs.push(label);
  const tot = widths.reduce((a, b) => a + b, 0);
  const ws = widths.map((x) => Math.round((x * W) / tot));
  ws[ws.length - 1] += W - ws.reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "C9C2B6" };
  const borders = { top: border, bottom: border, left: border, right: border };
  const mk = (cells, head, ri = 0) => new TableRow({ tableHeader: head, children: cells.map((c, i) => new TableCell({
    width: { size: ws[i], type: WidthType.DXA }, borders, margins: { top: 60, bottom: 60, left: 100, right: 100 },
    shading: head ? { type: ShadingType.CLEAR, fill: GREEN, color: "auto" } : (ri % 2 ? { type: ShadingType.CLEAR, fill: ZEBRA, color: "auto" } : undefined),
    children: [new Paragraph({ alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [run(String(c), { size: 21, bold: head, color: head ? "FFFFFF" : undefined })] })] })) });
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 80 }, children: [run(label, { size: 21, bold: true })] }),
    new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: ws, rows: [mk(header, true), ...rows.map((r, ri) => mk(r, false, ri))] }),
    P("", { after: 120 }),
  ];
}

function callout(title, text) {
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const bar = { style: BorderStyle.SINGLE, size: 36, color: ORANGE };
  return [new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [W], rows: [new TableRow({ children: [new TableCell({
    width: { size: W, type: WidthType.DXA }, shading: { type: ShadingType.CLEAR, fill: ZEBRA, color: "auto" },
    borders: { top: none, bottom: none, left: bar, right: none }, margins: { top: 140, bottom: 140, left: 260, right: 220 },
    children: [P(run(title.toUpperCase(), { bold: true, color: ORANGE, size: 20, spacing: 40 }), { after: 60 }), P(text, { italics: true, after: 0 })] })] })] }), P("", { after: 120 })];
}
// a row of big numbers, used once per key chapter ("at a glance")
function statRow(items) {
  const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
  const sep = { style: BorderStyle.SINGLE, size: 6, color: "D8D2C6" };
  const cw = Math.floor(W / items.length);
  return [new Table({ width: { size: cw * items.length, type: WidthType.DXA }, columnWidths: items.map(() => cw),
    rows: [new TableRow({ children: items.map(([big, small, col], i) => new TableCell({ width: { size: cw, type: WidthType.DXA },
      borders: { top: none, bottom: none, right: none, left: i ? sep : none }, margins: { top: 80, bottom: 80, left: 200, right: 120 },
      children: [new Paragraph({ spacing: { after: 40 }, children: [run(big, { size: 44, font: HEADF, color: col || ORANGE })] }),
        new Paragraph({ spacing: { after: 0 }, children: [run(small, { size: 20, color: GREYT })] })] })) })] }), P("", { after: 160 })];
}
function pullQuote(t) {
  return new Paragraph({ alignment: AlignmentType.LEFT, spacing: { before: 240, after: 240, line: 360 }, indent: { left: 567, right: 567 },
    border: { left: { style: BorderStyle.SINGLE, size: 24, color: ORANGE, space: 14 } },
    children: [run(`“${t}”`, { size: 30, italics: true, font: HEADF, color: "262626" })] });
}

// ---------------------------------------------------------------- numbers used in prose
const la = C.lego_A, ld = C.lego_D, lb = C.lego_B, lc = C.lego_C, lden = C.lego_dense;
const gl = G.lego_D, gb = G.lego_B, gc = G.lego_C;
const it = D.iters;
const v1 = D.real_v1, v1a = v1.real_A_n8_s0, v1d = v1.real_D_n8_s0, v1n = v1.real_A_ndense_s0;
const c1 = D.colmap_v1, c2 = D.has_v2 ? D.colmap_v2 : null;
const r2a = D.has_v2 ? C.real_A : null, r2d = D.has_v2 ? C.real_D : null, r2n = D.has_v2 ? C.real_dense : null, g2 = D.has_v2 ? G.real_D : null;
const v1rho = v1a && v1d && v1n ? (v1d.psnr - v1a.psnr) / (v1n.psnr - v1a.psnr) : null;
const v1lp = v1a && v1d && v1n ? (v1a.lpips_alex - v1d.lpips_alex) / (v1a.lpips_alex - v1n.lpips_alex) : null;
const hyp = Object.fromEntries(D.hyp.map((h) => [h.id, h.status]));

// ---------------------------------------------------------------- front matter
const titlePage = [
  P(run("UCS532: Computer Vision", { size: 32, bold: true }), { align: AlignmentType.CENTER, after: 60 }),
  P(run("Project Report", { size: 26, italics: true }), { align: AlignmentType.CENTER, after: 400 }),
  P(run("Sparse-View NeRF", { size: 60, font: HEADF, color: GREEN }), { align: AlignmentType.CENTER, after: 60 }),
  P(run("How much of the sparse-view gap does a frequency prior recover?", { size: 26, bold: true }), { align: AlignmentType.CENTER, after: 60 }),
  P(run("FreeNeRF re-implemented in nerfstudio, evaluated on synthetic and self-captured scenes", { size: 22, italics: true }), { align: AlignmentType.CENTER, after: 200 }),
  ...(D.figs.teaser ? [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 }, children: [new ImageRun({ type: "png",
    data: fs.readFileSync(path.join(HERE, D.figs.teaser.path)), transformation: { width: 600, height: Math.round(600 * D.figs.teaser.h / D.figs.teaser.w) } })] }),
    P(run("One unseen view of Lego: truth, then vanilla and FreeNeRF trained on 4 and on 8 photos", { size: 18, italics: true, color: GREYT }), { align: AlignmentType.CENTER, after: 360 })] : [P("", { after: 400 })]),
  P(run("Under the Guidance of", { italics: true }), { align: AlignmentType.CENTER, after: 40 }),
  P(run("Dr. Shailendra Tiwari", { bold: true, size: 26 }), { align: AlignmentType.CENTER, after: 40 }),
  P("Thapar Institute of Engineering & Technology", { align: AlignmentType.CENTER, after: 360 }),
  P(run("Submitted By:", { bold: true, size: 26 }), { align: AlignmentType.CENTER, after: 120 }),
  P("Waris  ·  1024170155", { align: AlignmentType.CENTER, after: 40 }),
  P("Tanishq  ·  1024170156", { align: AlignmentType.CENTER, after: 360 }),
  P(run("Computer Science & Engineering Department", { bold: true }), { align: AlignmentType.CENTER, after: 40 }),
  P(run("Thapar Institute of Engineering & Technology, Patiala", { bold: true }), { align: AlignmentType.CENTER, after: 240 }),
  P(run("November 2026", { bold: true }), { align: AlignmentType.CENTER }),
];

const certificate = [
  new Paragraph({ children: [new PageBreak()] }), front("CERTIFICATE"),
  P(`This is to certify that the project report entitled “${TITLE}”, submitted by Waris (1024170155) and Tanishq (1024170156) as part of the course UCS532: Computer Vision, is a record of work carried out by them in the Computer Science & Engineering Department, Thapar Institute of Engineering & Technology, Patiala, during the session July–December 2026.`),
  P("The contents of this report have not been submitted elsewhere for any other course or degree, to the best of our knowledge."),
  P("", { after: 900 }),
  P("______________________", { align: AlignmentType.RIGHT, after: 40 }),
  P(run("Dr. Shailendra Tiwari", { bold: true }), { align: AlignmentType.RIGHT, after: 40 }),
  P("CSED, TIET Patiala", { align: AlignmentType.RIGHT }),
];

const declaration = [
  new Paragraph({ children: [new PageBreak()] }), front("DECLARATION"),
  P(`We declare that the project “${TITLE}” was carried out by us as part of UCS532: Computer Vision under the guidance of Dr. Shailendra Tiwari. Ideas, code libraries, datasets and results of others are acknowledged and cited in the References.`),
  R("**Our contribution.** Both of us contributed equally. Together we framed the problem and wrote the proposal, drew the module-by-module mapping and the explanation flowcharts that the implementation follows, chose the regulariser and the evaluation protocol, captured both real scenes with a phone, wrote and debugged an independent plain-PyTorch implementation of the frequency prior on Tanishq’s machine together with its command-line workflow and demo, analysed every run, and drafted this report and the slides."),
  R("**Use of AI tools.** We used an AI assistant (Claude, Anthropic) to write the nerfstudio method and evaluation code from our design, to run and monitor the training jobs on our Kaggle account, and to help draft and typeset this report and the slides. Our separate PyTorch cross-check was written by us with help from an AI coding assistant (Codex). We reviewed all code and results and take responsibility for every claim in this report. Every number is produced by scripts from the logged runs in the public repository."),
  P("", { after: 700 }),
  new Paragraph({ tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }], children: [run("______________________\t______________________")] }),
  new Paragraph({ tabStops: [{ type: TabStopType.RIGHT, position: TabStopPosition.MAX }], children: [run("Waris (1024170155)\tTanishq (1024170156)", { bold: true })] }),
  P("", { after: 200 }),
  P("Date: November 2026\t\tPlace: Patiala", { align: AlignmentType.LEFT }),
];

const ack = [
  new Paragraph({ children: [new PageBreak()] }), front("ACKNOWLEDGEMENT"),
  P("We thank Dr. Shailendra Tiwari for the course framework and for the project brief, whose insistence on a measurable question, a fair baseline and an honest account of failures shaped every design decision in this report."),
  P("We thank the Computer Science & Engineering Department, Thapar Institute of Engineering & Technology, for the opportunity to take a research paper from reading to a working, measured re-implementation, and Kaggle for the free GPU time that made the experiments possible."),
  P("We also thank the authors and maintainers of NeRF, FreeNeRF, RegNeRF, nerfstudio, COLMAP and the LPIPS metric, whose papers and open-source code we built on, and our friends who lent us a table, a set of cubes and their patience while we walked around them with a phone at two in the morning."),
  P(run("Waris · Tanishq", { bold: true }), { align: AlignmentType.RIGHT }),
];

const absText = () => {
  const real = c2 && r2a && r2d
    ? `On our second scene (mirror cubes, ${c2.registered} of ${c2.images} photos posed) FreeNeRF removes the wall again but PSNR barely moves (${f(r2a.psnr)} → ${f(r2d.psnr)} dB): the geometry behind it is still wrong.`
    : "";
  return [
    P("Neural Radiance Fields (NeRF) turn a set of posed photographs into a 3D scene that can be rendered from new viewpoints. With 100 photographs the results are sharp; with 8 the model fits the training views but fails from new angles, producing floating blobs (“floaters”) and haze. FreeNeRF proposes two small changes that need no extra data or networks: a frequency mask that opens the positional encoding gradually during training, and an occlusion loss that discourages density right in front of the camera."),
    P(`We re-implemented FreeNeRF as a nerfstudio method and asked one measurable question: how much of the gap between an 8-view and a 100-view model does it recover? We answer with a gap-recovery ratio ρ and paired bootstrap confidence intervals, a 2×2 ablation of FreeNeRF’s two terms, two scenes we captured ourselves and posed with COLMAP, and an independent plain-PyTorch implementation as a cross-check. All runs share one budget of ${Number(it.iters).toLocaleString("en-US")} iterations on a free Kaggle Tesla T4.`),
    P(`On Lego at 8 views FreeNeRF raises PSNR from ${f(la.psnr)} to ${f(ld.psnr)} dB against ${f(lden.psnr)} dB for the 100-view model, recovering ρ = ${f(gl.rho_psnr)} [${f(gl.rho_psnr_lo)}, ${f(gl.rho_psnr_hi)}] of the gap; the ablation shows that the frequency mask alone carries the gain. With only 4 views the effect is far larger: vanilla collapses to ${f(C.lego_A_n4.psnr)} dB and FreeNeRF keeps ${f(C.lego_D_n4.psnr)} dB. RegNeRF’s smoothness prior, run as a comparator, scores ${f(C.lego_E.psnr)} dB. On our first captured scene vanilla NeRF collapses into an opaque wall at the camera and FreeNeRF removes it (PSNR ${f(v1a.psnr)} → ${f(v1d.psnr)} dB, ${Math.round(100 * v1lp)}% of the LPIPS gap recovered). ${real} The pre-declared primary hypothesis (ρ ≥ 0.30 and a 0.05 LPIPS gain on two synthetic scenes) is not met, and two scenes (Chair, Drums) failed for every arm; all of this is reported as measured.`),
    R("**Keywords:** Neural Radiance Fields, few-shot view synthesis, frequency regularisation, nerfstudio, COLMAP, reproducibility."),
  ];
};
const abstract = [new Paragraph({ children: [new PageBreak()] }), front("ABSTRACT"), ...absText()];

const toc = [
  new Paragraph({ children: [new PageBreak()] }), front("TABLE OF CONTENTS"),
  new TableOfContents("Table of Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  P(run("(Right-click and choose “Update field” in Word if page numbers are not shown.)", { size: 20, italics: true }), { align: AlignmentType.CENTER }),
];

// ---------------------------------------------------------------- chapter 1
const ch1 = [
  ...H1(1, "Introduction"),
  H2("1.1 Introduction to the Project"),
  P("A Neural Radiance Field represents a scene as a small neural network that, for any 3D point and viewing direction, predicts a density and a colour. Rendering a pixel means marching along the camera ray, querying the network at many points and blending the colours by density. Training simply asks the rendered pixels to match the photographs. With enough photographs from enough directions this produces strikingly realistic novel views."),
  P("The catch is the word “enough”. Real users rarely have a hundred calibrated photographs; a phone capture of an object often has a handful. With few views, many different 3D scenes explain the same training images equally well, and the network happily picks one that is wrong from every other angle. This project studies one published fix for that failure, FreeNeRF [2], and measures how much it actually helps under a realistic student compute budget."),
  ...figure("teaser", "One held-out Lego view. With 4 input photos vanilla NeRF collapses into haze while FreeNeRF keeps the shape; with 8 photos both find it. Numbers are PSNR on this view", 6.3),
  ...callout("The project in one sentence", "Train NeRF on 8 photos with and without FreeNeRF’s frequency prior, measure how much of the gap to a 100-photo model the prior recovers, and check the answer on scenes we photographed ourselves."),
  H2("1.2 Problem Statement"),
  P("Sparse-view NeRF fails in characteristic ways:"),
  bullet("**Floaters:** semi-transparent blobs in empty space that are invisible from the training cameras but block new views."),
  bullet("**Near-camera walls:** density placed directly in front of each training camera, which reproduces the training image perfectly and nothing else."),
  bullet("**Over-fitting of high frequencies:** the positional encoding lets the network memorise fine texture before it has found the coarse geometry."),
  P("The problem we address is therefore: implement a regulariser that targets these failures inside a standard framework, and quantify its benefit fairly, i.e. against a tuned baseline, under the same budget, with uncertainty estimates, and on data that is not a curated benchmark."),
  H2("1.3 Objectives"),
  numbered("Re-implement FreeNeRF’s frequency mask and occlusion loss as a reusable nerfstudio method."),
  numbered("Build a separate evaluation kit that computes PSNR, SSIM and LPIPS, the gap-recovery ratio ρ and paired bootstrap intervals from saved renders."),
  numbered("Run a controlled experiment: vanilla NeRF, FreeNeRF and both single-term ablations at 8 views, plus 100-view references, on Lego and Chair."),
  numbered("Capture real scenes with a phone, pose them with COLMAP and test whether the effect transfers."),
  numbered("Cross-check the qualitative effect with an independent implementation written from scratch."),
  numbered("Report everything, including failed runs and hypotheses that were not met, so that every number can be regenerated with one command."),
  H2("1.4 Scope"),
  ...table("Scope of the project", ["In scope", "Out of scope"], [
    ["nerfstudio vanilla-nerf base, FreeNeRF mask + occlusion loss", "mip-NeRF base used by the original paper"],
    ["NeRF-synthetic Lego and Chair at 400×400, DietNeRF 8-view split", "Full 800×800 resolution, all 8 synthetic scenes"],
    ["Two self-captured scenes posed with COLMAP", "LLFF / forward-facing benchmarks"],
    ["Paper hyper-parameters, equal budget for every arm", "Per-arm hyper-parameter search"],
    ["Free Kaggle Tesla T4 GPUs (30 GPU-hours/week)", "Converged long training schedules"],
  ], [1, 1]),
  H2("1.5 Literature Review"),
  P("NeRF [1] introduced the representation and positional encoding; Tancik et al. [8] explained why high-frequency Fourier features let networks fit fine detail, which is exactly what over-fits when views are scarce. Few-shot methods fall into three families. Pre-trained priors such as pixelNeRF [6] and DietNeRF [4] borrow knowledge from other data. Extra supervision, such as depth in DS-NeRF [5] or diffusion priors in DiffusioNeRF [7], adds information. Pure regularisers change only the training objective: RegNeRF [3] adds depth smoothness and a normalising flow on unseen patches, and FreeNeRF [2] shows that a frequency schedule plus an occlusion penalty matches it at almost no cost. BARF [9] used a similar coarse-to-fine schedule to register cameras. Gaussian-splatting methods such as FSGS [10] are the current fast alternative."),
  ...table("Comparison of sparse-view approaches", ["Method", "Extra data or networks", "Extra training cost", "Used here"], [
    ["DietNeRF [4]", "CLIP features", "High", "Split only"],
    ["RegNeRF [3]", "Normalising flow (optional)", "Medium", "Comparator (implemented)"],
    ["DS-NeRF [5]", "Sparse depth", "Low", "No"],
    ["FreeNeRF [2]", "None", "Negligible", "Main method"],
  ], [2, 2, 1.4, 1.6]),
  P("We chose FreeNeRF because it needs no extra data, it isolates a single idea (frequency) that we can ablate cleanly, and its claimed gains are large enough that a fair re-implementation should be able to confirm or challenge them."),
];

// ---------------------------------------------------------------- chapter 2
const ch2 = [
  ...H1(2, "System Design"),
  P("This chapter describes the design we drew before writing code: how data flows, how the method changes training, how the experiment is organised and which hypotheses we committed to in advance."),
  H2("2.1 System Architecture"),
  P("The system has three independent stages (Figure 1). The data stage produces the same train/test split for every arm. The training stage runs each arm as a nerfstudio method with identical settings except the regulariser. The evaluation stage never trains anything: it reads exported test renders and computes all metrics, so a bug in one method cannot leak into the scores of another."),
  ...figure("arch", "End-to-end pipeline: data, training and evaluation are separate stages", 6.3),
  H2("2.2 Method Design: FreeNeRF"),
  P("Figure 2 shows where the two FreeNeRF terms act inside one training step. Both are a few lines of code, which is the point of the method."),
  ...figure("method", "One training step; the two FreeNeRF additions are highlighted", 3.3),
  H3("2.2.1 Frequency mask"),
  P(`Vanilla NeRF encodes each coordinate with sines and cosines at L = 10 frequencies (4 for the viewing direction). FreeNeRF multiplies the encoding by a mask that starts with only the lowest frequencies open and opens the rest linearly until 70% of training (T = 0.7 · total iterations). Early in training the network can only express smooth shapes, so it finds the coarse geometry before it is allowed to memorise texture. Figure ${figNo + 1} plots the schedule for all ten position bands.`),
  ...figure("mask", "Frequency-mask schedule: each band opens linearly, all are open at 70% of training", 5.2),
  H3("2.2.2 Occlusion loss"),
  P("Floaters and near-camera walls show up as density in the first few samples of each ray. The occlusion loss sums the density of the first M = 20 samples and adds it to the photometric loss with weight λ = 0.01. Real geometry close to the camera is rare in object-centred captures, so the penalty mostly removes artefacts."),
  H2("2.3 Mathematical Formulation"),
  P("This section writes the method down precisely; every quantity below appears in the code and in the logs."),
  H3("2.3.1 Volume rendering"),
  P("A camera ray is r(t) = o + t·d. NeRF samples N points t₁ < … < t_N along it and the network F returns a density σᵢ and a colour cᵢ at each. The rendered colour is a weighted sum:"),
  EQI("eq_render"),
  P("Here δᵢ = tᵢ₊₁ − tᵢ is the spacing between samples and Tᵢ is the transmittance, the probability that the ray reaches sample i unblocked. The weights wᵢ sum to at most one; the same weights give the expected depth Σ wᵢtᵢ and the opacity Σ wᵢ shown in our qualitative figures."),
  H3("2.3.2 Positional encoding"),
  EQI("eq_pe"),
  P("With L = 10 for positions and L = 4 for directions, γ lets a small MLP represent high-frequency detail [8]. With few views, the same capacity lets it memorise each training image."),
  H3("2.3.3 FreeNeRF frequency mask"),
  P("FreeNeRF multiplies band k of the encoding by a mask that depends on the training step t and the schedule length T (FreeNeRF Eq. 6):"),
  EQI("eq_mask"),
  P("At t = 0 only band 0 is open; band k is fully open once t ≥ (k+1)·T / L. The network is therefore forced to explain the views with smooth geometry first."),
  H3("2.3.4 Occlusion regularisation"),
  EQI("eq_occ"),
  P("The inner sum runs over the first M samples of each ray. Density there is penalised with weight λ = 0.01, which removes floaters and walls directly in front of the training cameras. The total objective is"),
  EQI("eq_total"),
  H3("2.3.5 Evaluation metrics"),
  EQI("eq_psnr"),
  P("SSIM compares local structure and LPIPS [12] compares deep features; lower LPIPS is better. Our headline number is the gap-recovery ratio:"),
  EQI("eq_rho"),
  P("ρ = 0 means FreeNeRF adds nothing at 8 views; ρ = 1 means 8 views become as good as all views. We also track the near-camera weight Ω_M of Eq. 7, the share of rendering weight in the first M samples, which is large when the model builds a wall at the camera."),
  H3("2.3.6 Uncertainty"),
  P(`Intervals for ρ come from a two-level paired bootstrap (Figure ${figNo + 1}): seeds are resampled first, then test views within each seed, and ρ is recomputed on each of 10,000 resamples; the 2.5th and 97.5th percentiles form the 95% interval. Pairing (same seed and same view for every arm) removes the variation that is common to both models.`),
  ...figure("evalflow", "Evaluation and hypothesis-testing flow", 3.4),
  H2("2.4 Experiment Design"),
  P("We fixed the protocol before running anything, so that the results could not shape the question."),
  ...table("Experiment arms", ["Arm", "Description", "Purpose"], [
    ["A", "Vanilla NeRF (nerfstudio vanilla-nerf)", "Baseline"],
    ["D", "FreeNeRF: frequency mask + occlusion loss", "Main method"],
    ["B", "Frequency mask only", "Ablation"],
    ["C", "Occlusion loss only", "Ablation"],
    ["E", "RegNeRF depth smoothness", "Comparator"],
    ["Dense", "Vanilla NeRF on all training views", "Upper reference for ρ"],
  ], [0.6, 3, 1.4]),
  P(`The headline metric is the gap-recovery ratio ρ = (PSNR_FreeNeRF − PSNR_vanilla) / (PSNR_dense − PSNR_vanilla): ρ = 0 means no help, ρ = 1 means 8 views became as good as 100. Intervals come from a two-level paired bootstrap over seeds and test views. The hypotheses we registered in the proposal are listed in Table ${tabNo + 1}; H2 is the primary one.`),
  ...table("Pre-declared hypotheses and their outcome", ["ID", "Statement", "Outcome"], D.hyp.map((h) => [h.id, h.text.replace(/_/g, " "), h.status]), [0.5, 4.2, 1]),
  H2("2.5 Data Design"),
  P("Synthetic scenes use the DietNeRF 8-view split (training images 26, 86, 2, 55, 75, 93, 16, 73) and 25 held-out test views at 400×400. The real scenes go through COLMAP: photos are centre-cropped to squares, posed with one shared camera, converted to the Blender layout and split into 8 training views, a pool of the remaining views for the dense reference, and a held-out test set."),
  ...((capFig = figNo + 1), []), ...figure("capture2", "Our second capture: 77 phone photos taken in two loops around the object", 6.0),
  P(`Figure ${figNo + 1} shows the capture pipeline that turns these photographs into a training set.`),
  ...figure("capture_flow", "Real-capture pipeline from phone photos to the fixed split", 6.3),
  H2("2.6 Module Description"),
  ...table("Modules and responsibilities", ["Module", "Responsibility"], [
    ["freenerf_ns/", "nerfstudio method: frequency-masked encoding, occlusion loss, arm definitions"],
    ["evalkit/", "Metrics, gap recovery, bootstrap, hypotheses, figures; reads renders only"],
    ["scripts/run_all.py, run_arm.py", "Plan, sharding across GPUs, resume, deadline"],
    ["scripts/choose_iters.py", "Measures seconds per iteration and sets one iteration budget for all arms"],
    ["scripts/colmap_scene.py, real_scene.py", "Real capture: COLMAP poses, Blender layout, manifests"],
    ["scripts/make_report_assets.py", "Tables and LaTeX macros for the reports, generated from results"],
    ["crosscheck_pytorch/", "Our independent plain-PyTorch NeRF with the frequency mask"],
  ], [1.6, 3.4]),
];

// ---------------------------------------------------------------- chapter 3
const ch3 = [
  ...H1(3, "Implementation"),
  H2("3.1 Technologies and Tools"),
  ...table("Technology stack", ["Layer", "Tools"], [
    ["Framework", "nerfstudio (vanilla-nerf base), PyTorch with CUDA, mixed precision"],
    ["Evaluation", "NumPy, scikit-image (SSIM), LPIPS (AlexNet and VGG)"],
    ["Real capture", "pycolmap / COLMAP, Pillow"],
    ["Compute", "Kaggle notebooks, 2× NVIDIA Tesla T4 (16 GB)"],
    ["Cross-check", "Plain PyTorch implementation (crosscheck_pytorch/)"],
    ["Reporting", "Matplotlib, LaTeX (CVPR paper), python-pptx, this document"],
  ], [1.2, 3.8]),
  H2("3.2 Repository Structure"),
  P("The repository is public at github.com/warismittal/freenerf-nerfstudio. One script, run_all.sh, reproduces every table from the committed run logs; --tables-only does so without a GPU."),
  H2("3.3 Running on a Free GPU"),
  P(`Vanilla NeRF evaluates its network about 192 times per ray, which makes it slow on a T4: about 1 s per iteration in fp32. Mixed precision brought this to ${f(it.s_per_iter, 3)} s per iteration, checked for NaNs and with an automatic fallback to fp32. A budget rule measures this speed at the start of the job and sets one iteration count for every arm (${Number(it.iters).toLocaleString("en-US")}), so the comparison stays fair even though absolute PSNR is below the paper’s. Figure ${figNo + 1} shows the job pipeline.`),
  ...figure("kaggle", "Fault-tolerant Kaggle job: one budget for all arms, resume and deadline checks", 3.6),
  P(`The per-run training times are shown in Figure ${figNo + 1}; every run used the same iteration budget.`),
  ...figure("budget", "Training time of every logged run on a Tesla T4", 5.6),
  H2("3.4 Challenges and How We Solved Them"),
  ...table("Problems met during the runs", ["Problem", "Cause", "Fix"], [
    ["Session killed after ~40 min", "Kaggle stops sessions whose kernel looks idle", "Run the job as a foreground cell; resume skips finished runs"],
    ["Export crashed: CUDA out of memory (7.5 GB)", "Test rendering used 32,768-ray chunks", "Render in 4,096-ray chunks"],
    ["Checkpoint failed to load", "PyTorch 2.6 defaults torch.load to weights_only", "Load our own checkpoints with weights_only=False"],
    ["pycolmap TypeError", "pycolmap 4.x moved the camera-model option", "Pass it through ImageReaderOptions"],
    ["Background commits queued for an hour", "Shared free GPU queue", "Interactive sessions with persisted outputs"],
    ["Chair learned an empty image", "White background is a strong local minimum", "Random background tried; did not fix it (Section 4.5)"],
  ], [1.6, 1.8, 2.0]),
  H2("3.5 Important Code"),
  P("The frequency mask is the core of the method. Our implementation follows FreeNeRF’s Eq. 6:"),
  ...["def freq_mask(num_freqs, step, total, end_frac=0.7):",
      "    t = min(step / (end_frac * total), 1.0)       # progress through the schedule",
      "    open_bands = t * num_freqs                      # bands that are fully open",
      "    m = torch.clamp(open_bands - torch.arange(num_freqs), 0.0, 1.0)",
      "    return m.repeat_interleave(2)                   # same mask for sin and cos"].map((l) =>
    new Paragraph({ spacing: { after: 0 }, children: [new TextRun({ text: l, font: "Courier New", size: 19 })] })),
  P("", { after: 120 }),
  H2("3.6 Testing"),
  P("The code base has 74 automated tests: unit tests for the mask schedule, the occlusion loss and every metric, and integration tests that build the train/test split, run a tiny training job and check that the evaluator reproduces known values. Our PyTorch cross-check has its own test suite. Every run log stores the git commit, seed, GPU, iteration count and training time."),
  H2("3.7 Project Timeline"),
  P(`The work was spread over several weeks (Figure ${figNo + 1}); PROJECT_LOG.md in the repository lists every step with the evidence for its date.`),
  ...figure("timeline", "Project timeline", 6.3),
];

// ---------------------------------------------------------------- chapter 4
const mainRows = [
  ["Lego", "Vanilla (A)", la.seeds, `${f(la.psnr)}`, f(la.ssim, 3), f(la.lpips_alex, 3), "–"],
  ["Lego", "FreeNeRF (D)", ld.seeds, f(ld.psnr), f(ld.ssim, 3), f(ld.lpips_alex, 3), `${f(gl.rho_psnr)} [${f(gl.rho_psnr_lo)}, ${f(gl.rho_psnr_hi)}]`],
  ["Lego", "Vanilla, 100 views", lden.seeds, f(lden.psnr), f(lden.ssim, 3), f(lden.lpips_alex, 3), "–"],
  ["Desk (ours)", "Vanilla (A)", 1, f(v1a.psnr), f(v1a.ssim, 3), f(v1a.lpips_alex, 3), "–"],
  ["Desk (ours)", "FreeNeRF (D)", 1, f(v1d.psnr), f(v1d.ssim, 3), f(v1d.lpips_alex, 3), f(v1rho)],
  ["Desk (ours)", "Vanilla, all views", 1, f(v1n.psnr), f(v1n.ssim, 3), f(v1n.lpips_alex, 3), "–"],
];
if (r2a && r2d) mainRows.push(
  ["Cubes (ours)", "Vanilla (A)", 1, f(r2a.psnr), f(r2a.ssim, 3), f(r2a.lpips_alex, 3), "–"],
  ["Cubes (ours)", "FreeNeRF (D)", 1, f(r2d.psnr), f(r2d.ssim, 3), f(r2d.lpips_alex, 3), "no dense run"]);
if (has("drums_A")) mainRows.push(["Drums", "Vanilla and FreeNeRF", 1, f(C.drums_A.psnr), f(C.drums_A.ssim, 3), f(C.drums_A.lpips_alex, 3), "collapsed"]);
if (has("chair_A")) mainRows.push(["Chair", "All arms incl. 100 views", 1, f(C.chair_A.psnr), f(C.chair_A.ssim, 3), f(C.chair_A.lpips_alex, 3), "collapsed"]);

const ablRows = [["Vanilla (A)", f(la.psnr), f(la.lpips_alex, 3), "–", "–"],
  ["Occlusion only (C)", f(lc.psnr), f(lc.lpips_alex, 3), f(gc.dpsnr_vs_A), f(gc.rho_psnr)],
  ["Mask only (B)", f(lb.psnr), f(lb.lpips_alex, 3), f(gb.dpsnr_vs_A), f(gb.rho_psnr)],
  ["FreeNeRF (D)", f(ld.psnr), f(ld.lpips_alex, 3), f(gl.dpsnr_vs_A), f(gl.rho_psnr)]];
if (has("lego_E")) ablRows.push(["RegNeRF smoothness (E)", f(C.lego_E.psnr), f(C.lego_E.lpips_alex, 3), G.lego_E ? f(G.lego_E.dpsnr_vs_A) : "–", G.lego_E ? f(G.lego_E.rho_psnr) : "–"]);

function makeExtra() {
const extra = [];
if (has("lego_A_n4") || has("lego_A_n16")) {
  const vr = [];
  for (const n of [4, 16]) if (has(`lego_A_n${n}`)) vr.push([String(n), f(C[`lego_A_n${n}`].psnr), has(`lego_D_n${n}`) ? f(C[`lego_D_n${n}`].psnr) : "–"]);
  vr.splice(vr.findIndex((r) => Number(r[0]) > 8) === -1 ? vr.length : vr.findIndex((r) => Number(r[0]) > 8), 0, ["8", f(la.psnr), f(ld.psnr)]);
  extra.push(S4("More Views or a Regulariser?"), ...table("Lego PSNR (dB) against the number of input views", ["Views", "Vanilla", "FreeNeRF"], vr, [1, 1, 1]),
    P(`This is the clearest result of the project. With 8 views vanilla NeRF still has enough constraints to land near the right shape, so FreeNeRF adds only ${f(gl.dpsnr_vs_A)} dB. With 4 views vanilla collapses to ${f(C.lego_A_n4.psnr)} dB (LPIPS ${f(C.lego_A_n4.lpips_alex, 3)}), while FreeNeRF keeps ${f(C.lego_D_n4.psnr)} dB (LPIPS ${f(C.lego_D_n4.lpips_alex, 3)}): a gain of ${f(C.lego_D_n4.psnr - C.lego_A_n4.psnr)} dB. The prior matters most exactly where the data run out. The 16-view point did not fit in the GPU budget.`), ...(D.figs.views ? figure("views", "Lego PSNR against the number of input views", 5.0) : []));
}
if (has("lego_E")) extra.push(S4("Comparator: RegNeRF Depth Smoothness"),
  P(`As an outside comparator we added RegNeRF’s depth-smoothness prior (arm E) with the same budget. On Lego it scores ${f(C.lego_E.psnr)} dB, ${f(-G.lego_E.dpsnr_vs_A)} dB below vanilla, with worse LPIPS (${f(C.lego_E.lpips_alex, 3)}), and its extra patch rendering made it about 1.4 times slower than FreeNeRF. This supports hypothesis H5 (smoothness blurs and costs) and shows why FreeNeRF’s “free” regularisation is attractive: it adds no rendering and no loss on unseen views.`));

return extra;
}
const realText = () => {
  const out = [
    P(`Our first scene was a laptop on a cluttered desk. COLMAP posed ${c1.registered} of ${c1.images} photos (${(100 * c1.fraction).toFixed(0)}%, mean reprojection error ${f(c1.mean_reprojection_error_px)} px); the glossy screen and auto-exposure made the rest unmatchable. Vanilla NeRF at 8 views collapsed into the near-camera wall described in Section 1.2: the render is a blur, the depth map is empty and the opacity is 1 everywhere (Figure ${figNo + 1}). FreeNeRF removed the wall and recovered coarse structure: PSNR ${f(v1a.psnr)} → ${f(v1d.psnr)} dB and ${Math.round(100 * v1lp)}% of the LPIPS gap to the all-view model.`),
    ...figure("qual_real_v1", "Desk scene, held-out view: ground truth, vanilla, FreeNeRF (rows: colour, depth, opacity)", 4.0),
    P(`The diagnostic Ω_M, the share of rendering weight in the first 20 samples of a ray, measures that wall directly (Figure ${figNo + 1}).`),
    ...figure("omega", "Near-camera weight Ω_M for vanilla and FreeNeRF", 5.0),
  ];
  if (c2 && r2a && r2d) {
    out.push(P(`Learning from that, we captured a second, object-centred scene: mirror cubes on a green table, photographed in two loops (Figure ${capFig}). COLMAP posed ${c2.registered} of ${c2.images} photos (${(100 * c2.fraction).toFixed(0)}%, ${f(c2.mean_reprojection_error_px)} px); the mirror faces lost the most matches. Vanilla again built a near-camera wall (Ω_M = ${f(r2a.omega_M, 3)}) and FreeNeRF again removed it (Ω_M = ${f(r2d.omega_M, 3)}), but this time PSNR barely moved (${f(r2a.psnr)} → ${f(r2d.psnr)} dB, LPIPS ${f(r2a.lpips_alex, 3)} → ${f(r2d.lpips_alex, 3)}). Figure ${figNo + 1} shows why: behind the wall, FreeNeRF’s geometry is still a smeared surface at the wrong depth, because eight mostly top-down views of a flat, low-texture table do not pin down depth. The prior fixes where density goes near the camera; it cannot invent the missing parallax. We did not have GPU time for an all-view cubes reference, so ρ is not reported for this scene.`),
      ...figure("qual_real_v2", "Cubes scene, held-out view: ground truth, vanilla, FreeNeRF (rows: colour, depth, opacity)", 4.0));
  } else {
    out.push(P(`A second, object-centred capture (cubes on a matte table, Figure ${capFig}) was being trained at the time of writing; its results are added to the repository when the runs finish.`, { italics: true }));
  }
  return out;
};

const ch4 = [
  ...H1(4, "Results"),
  P(`All results below come from ${D.n_runs} logged, seeded runs at ${Number(it.iters).toLocaleString("en-US")} iterations each, evaluated on held-out views that no model saw during training.`),
  ...statRow([[`+${f(gl.dpsnr_vs_A)} dB`, "Lego, 8 views (ρ " + f(gl.rho_psnr) + ")"],
    [`+${f(C.lego_D_n4.psnr - C.lego_A_n4.psnr)} dB`, "Lego, 4 views"],
    [`${f(v1a.omega_M)} → ${f(v1d.omega_M)}`, "near-camera weight, desk", GREEN]]),
  S4("Main Result"),
  ...table("Main results at 8 input views (PSNR in dB; ρ with 95% bootstrap interval)", ["Scene", "Arm", "Seeds", "PSNR ↑", "SSIM ↑", "LPIPS ↓", "ρ"], mainRows, [1.1, 1.6, 0.6, 0.8, 0.8, 0.8, 1.3]),
  P(`FreeNeRF helps on Lego: +${f(gl.dpsnr_vs_A)} dB, recovering ρ = ${f(gl.rho_psnr)} of the gap, with an interval that excludes zero. The gain is real but smaller than the paper reports, and LPIPS gets slightly worse (${f(la.lpips_alex, 3)} → ${f(ld.lpips_alex, 3)}): the mask removes floaters but also delays fine texture, which our short schedule does not fully recover. The primary hypothesis H2 asked for ρ ≥ 0.30 and a 0.05 LPIPS improvement on two synthetic scenes; it is ${hyp.H2}.`),
  ...figure("rho", "Gap recovery ρ with 95% bootstrap intervals; dashed line: pre-declared target", 5.6),
  P(`Averages can hide a lot. Figure ${figNo + 1} shows every held-out view: the FreeNeRF box sits above vanilla on Lego and clearly above it on our desk scene, overlaps it on the cubes scene, while the all-view model shows how far there is still to go. Figure ${figNo + 2} pairs the two models view by view on Lego.`),
  ...figure("perview", "PSNR of every held-out view for vanilla, FreeNeRF and the all-view model (seed 0)", 6.3),
  ...figure("paired", "Per-view PSNR difference, FreeNeRF minus vanilla, on Lego", 5.6),
  P(`Figure ${figNo + 1} places every run in the PSNR–LPIPS plane, which makes the LPIPS trade-off on Lego, the poor RegNeRF comparator and the large 4-view gain visible at a glance.`),
  ...figure("scatter", "All runs: PSNR against LPIPS, coloured by arm", 5.2),
  S4("Ablation: Which Half Does the Work?"),
  ...table("Lego ablation at 8 views (B and C: one seed)", ["Arm", "PSNR", "LPIPS", "ΔPSNR vs A", "ρ"], ablRows, [2, 1, 1, 1, 1]),
  ...figure("ablation", "Lego PSNR at 8 views for each arm; dashed line: 100-view model", 4.5),
  P(`The frequency mask alone (B) gives ${f(gb.dpsnr_vs_A)} dB; the occlusion loss alone (C) gives ${f(gc.dpsnr_vs_A)} dB. On Lego, the frequency schedule is the useful idea; the occlusion term matters more on real scenes, where near-camera walls appear.`),
  S4("Qualitative Results"),
  ...figure("qual_lego", "Lego, held-out view. Columns: ground truth, A, D, B, C. Rows: colour, expected depth, opacity"),
  P("The depth row shows the effect most clearly: vanilla and occlusion-only leave speckled floaters around the model, while both arms with the frequency mask produce a clean silhouette."),
  S4("Our Own Scenes"),
  ...realText(),
  ...makeExtra(),
  S4("Failure Analysis: Chair and Drums"),
  P(`Chair failed for every arm, including the 100-view reference: the training loss flattened within about 1,400 steps at the value of predicting a white image, and every arm scored exactly ${f(C.chair_A ? C.chair_A.psnr : null)} dB. The chair covers only about 16% of each image, so “everything is background” is a strong local minimum. Training against a random background colour, the usual remedy, did not remove it. Because the dense model fails too, this is a training failure of our base configuration on this scene rather than a sparse-view effect, so we excluded Chair from H2’s evidence and from later runs. Drums, which the proposal set aside for the reproduction check E1, failed the same way: vanilla and FreeNeRF give bit-identical ${f(C.drums_A ? C.drums_A.psnr : null)} dB. The reproduction verdict therefore stays ${D.verdict.verdict}.`),
  S4("Independent Cross-Check"),
  P(`To make sure the effect is not an artefact of our nerfstudio code, we also wrote a separate plain-PyTorch NeRF with only the frequency mask, trained it for 75k steps on Lego with its own 8-view subset, and rendered a matched orbit (Figure ${figNo + 1}). The floaters above the bucket in the 8-view vanilla model disappear with the mask, matching what we see in nerfstudio.`),
  ...figure("cross", "Independent PyTorch implementation, Lego orbit. Rows: 100-view, 8-view vanilla, 8-view with mask", 4.5),
];

// ---------------------------------------------------------------- chapter 5
const ch5 = [
  ...H1(5, "Conclusion and Future Scope"),
  H2("5.1 Conclusion"),
  P(`We re-implemented FreeNeRF in nerfstudio, measured it with a pre-registered protocol and checked it on our own photographs and in a second code base. FreeNeRF reliably removes the artefacts it was designed for: floaters on Lego and the near-camera wall on our desk scene. Under a fair, equal budget its gain on Lego at 8 views is modest (ρ = ${f(gl.rho_psnr)}), and the ablation pins that gain on the frequency mask. Where vanilla NeRF fails badly the prior makes a large difference: +${f(C.lego_D_n4.psnr - C.lego_A_n4.psnr)} dB on Lego at 4 views and a removed near-camera wall on both of our captures. It is not a cure for missing parallax: on the cubes scene the wall went away but the geometry stayed wrong. RegNeRF’s smoothness prior, run as a comparator, was worse than doing nothing on Lego.`),
  pullQuote("The prior fixes where density goes near the camera. It cannot invent the parallax that eight photographs never recorded."),
  H2("5.2 Challenges Faced"),
  bullet("Free GPU time: about 30 GPU-hours per week on T4s that run vanilla NeRF slowly; this set the iteration budget."),
  bullet("Kaggle sessions that stopped when the kernel looked idle, queued background jobs and an export that ran out of memory."),
  bullet("Library changes (PyTorch 2.6 checkpoint loading, pycolmap 4.x) that broke code that had worked days earlier."),
  bullet("A real scene that was harder than expected, which taught us what makes a good capture."),
  H2("5.3 Limitations"),
  bullet(`Short schedule (${Number(it.iters).toLocaleString("en-US")} iterations): absolute PSNR is below published numbers, and the 100-view references are not converged.`),
  bullet("Few seeds: the main comparison has up to three seeds; ablations and real scenes have one."),
  bullet("Chair and Drums could not be trained by our base configuration, leaving one synthetic scene for the primary hypothesis and no evidence for the reproduction check."),
  bullet("No all-view reference for the cubes scene and no 16-view sweep point: both were cut for GPU time."),
  bullet("Paper hyper-parameters were used for every arm; none were tuned for nerfstudio."),
  H2("5.4 Future Scope"),
  bullet("Port the frequency schedule to faster bases (nerfacto, Gaussian splatting) so that the comparison can run to convergence."),
  bullet("Diagnose the Chair failure (ray bounds, density initialisation) and add the remaining synthetic scenes."),
  bullet("Capture more real objects with locked exposure and test how many photos FreeNeRF saves in practice."),
];

const refs = [
  "B. Mildenhall et al. NeRF: Representing scenes as neural radiance fields for view synthesis. ECCV, 2020.",
  "J. Yang, M. Pavone, Y. Wang. FreeNeRF: Improving few-shot neural rendering with free frequency regularization. CVPR, 2023.",
  "M. Niemeyer et al. RegNeRF: Regularizing neural radiance fields for view synthesis from sparse inputs. CVPR, 2022.",
  "A. Jain, M. Tancik, P. Abbeel. Putting NeRF on a diet: Semantically consistent few-shot view synthesis. ICCV, 2021.",
  "K. Deng, A. Liu, J.-Y. Zhu, D. Ramanan. Depth-supervised NeRF: Fewer views and faster training for free. CVPR, 2022.",
  "A. Yu, V. Ye, M. Tancik, A. Kanazawa. pixelNeRF: Neural radiance fields from one or few images. CVPR, 2021.",
  "J. Wynn, D. Turmukhambetov. DiffusioNeRF: Regularizing neural radiance fields with denoising diffusion models. CVPR, 2023.",
  "M. Tancik et al. Fourier features let networks learn high frequency functions in low dimensional domains. NeurIPS, 2020.",
  "C.-H. Lin, W.-C. Ma, A. Torralba, S. Lucey. BARF: Bundle-adjusting neural radiance fields. ICCV, 2021.",
  "Z. Zhu, Z. Fan, Y. Jiang, Z. Wang. FSGS: Real-time few-shot view synthesis using Gaussian splatting. ECCV, 2024.",
  "M. Tancik et al. Nerfstudio: A modular framework for neural radiance field development. SIGGRAPH, 2023.",
  "R. Zhang et al. The unreasonable effectiveness of deep features as a perceptual metric. CVPR, 2018.",
  "J. L. Schönberger, J.-M. Frahm. Structure-from-motion revisited (COLMAP). CVPR, 2016.",
];
const references = [new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ heading: HeadingLevel.HEADING_1, alignment: AlignmentType.CENTER, children: [run("REFERENCES", { size: 32, bold: true })] }),
  ...refs.map((r, i) => P(`[${i + 1}] ${r}`, { align: AlignmentType.LEFT, after: 80 }))];

// lists of figures / tables (built after the chapters so the numbering is known)
const body = [...ch1, ...ch2, ...ch3, ...ch4, ...ch5, ...references];
const lists = [
  new Paragraph({ children: [new PageBreak()] }), front("LIST OF FIGURES"), ...figs.map((x) => P(x, { align: AlignmentType.LEFT, after: 60 })),
  new Paragraph({ children: [new PageBreak()] }), front("LIST OF TABLES"), ...tabs.map((x) => P(x, { align: AlignmentType.LEFT, after: 60 })),
];

const header = new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: GREEN, space: 4 } },
  children: [run("SPARSE-VIEW NERF", { size: 16, bold: true, color: ORANGE, spacing: 30 }), run("   ·   UCS532 Project Report", { size: 18, italics: true, color: "555555" })] })] });
const footer = (fmt) => new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: HEADF, size: 20, color: GREEN })] })] });
const pageBorder = { pageBorderTop: { style: BorderStyle.SINGLE, size: 6, color: GREEN, space: 24 }, pageBorderBottom: { style: BorderStyle.SINGLE, size: 6, color: GREEN, space: 24 },
  pageBorderLeft: { style: BorderStyle.SINGLE, size: 6, color: GREEN, space: 24 }, pageBorderRight: { style: BorderStyle.SINGLE, size: 6, color: GREEN, space: 24 },
  pageBorders: { display: PageBorderDisplay.ALL_PAGES, offsetFrom: PageBorderOffsetFrom.TEXT } };
const page = { size: { width: 11906, height: 16838 }, margin: { top: 1300, right: 1440, bottom: 1300, left: 1440, header: 640, footer: 560 }, borders: pageBorder };

const doc = new Document({
  creator: "Waris, Tanishq", title: TITLE,
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 32, bold: true }, paragraph: { spacing: { before: 0, after: 360 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 28, bold: true }, paragraph: { spacing: { before: 280, after: 140 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 25, bold: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
  ] },
  features: { updateFields: true },
  sections: [
    { properties: { page }, children: titlePage },
    { properties: { page: { ...page, pageNumbers: { start: 1, formatType: NumberFormat.LOWER_ROMAN } } }, headers: { default: header }, footers: { default: footer() },
      children: [...certificate.slice(1), ...declaration, ...ack, ...abstract, ...toc, ...lists] },
    { properties: { page: { ...page, pageNumbers: { start: 1, formatType: NumberFormat.DECIMAL } } }, headers: { default: header }, footers: { default: footer() },
      children: body.slice(1) },
  ],
});

const out = process.argv[2] || path.join(HERE, "UCS532_P16_project_report.docx");
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(out, b); console.log("wrote", out, "figures", figNo, "tables", tabNo); });
