// node tests/check_player.js OUT_DIR : draws the player at each phase end in headless Chromium and saves PNGs
// (OUT_DIR/player_check/phaseN.png) for compare_player.py.
const { chromium } = require("playwright");
const fs = require("fs"), path = require("path");
(async () => {
  const out = process.argv[2];
  const doc = JSON.parse(fs.readFileSync(path.join(out, "ops.json")));
  const ends = {};
  doc.ops.forEach((o, i) => { ends[o.phase] = i + 1; });
  const b = await chromium.launch();
  const p = await b.newPage({ deviceScaleFactor: 1 });
  const errs = [];
  p.on("pageerror", e => errs.push(String(e)));
  await p.goto("file://" + path.resolve(out, "player.html"));
  await p.evaluate(() => window.dfReady);
  fs.mkdirSync(path.join(out, "player_check"), { recursive: true });
  for (const [ph, k] of Object.entries(ends)) {
    await p.evaluate(k => window.dfSeek(0) + window.dfSeek(k), k);
    const url = await p.evaluate(() => document.getElementById("c").toDataURL("image/png"));
    fs.writeFileSync(path.join(out, "player_check", `phase${ph}.png`), Buffer.from(url.split(",")[1], "base64"));
  }
  await p.evaluate(() => window.dfSeek(Math.floor(window.dfSeek(1e9) / 2)));
  await p.screenshot({ path: path.join(out, "player_check", "ui.png") });
  await b.close();
  console.log(JSON.stringify({ phases: Object.keys(ends).length, errors: errs }));
})();
