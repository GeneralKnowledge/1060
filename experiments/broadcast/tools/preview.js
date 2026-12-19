// Screenshots (and optionally a short video) of a running studio, for reviewing the look without OBS or Twitch.
//   node tools/preview.js http://127.0.0.1:8095 out_dir [--video seconds] [--focus ai,chess,...] [--scale 1]
// Pins focus through /api/control for each shot and puts it back to auto afterwards.
const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");
(async () => {
  const [base, out] = process.argv.slice(2);
  const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
  const foci = arg("--focus", "auto").split(",");
  const video = +arg("--video", 0);
  const scale = +arg("--scale", 1);
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: scale,
    ...(video ? { recordVideo: { dir: out, size: { width: 1920, height: 1080 } } } : {}) });
  const page = await ctx.newPage();
  const control = (b) => page.evaluate((b) => fetch("/api/control", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) }), b);
  await page.goto(base + "/");
  await page.waitForTimeout(2500);
  for (const f of foci) {
    if (f === "standby") await control({ scene: "standby" });
    else await control({ scene: f === "auto" ? "auto" : "lab", focus: f });
    await page.waitForTimeout(f === "dreamforge" ? 6000 : 2500);
    await page.screenshot({ path: path.join(out, `${f}.png`) });
    console.log("shot", f);
  }
  if (video) { await control({ scene: "auto", focus: "auto" }); await page.waitForTimeout(video * 1000); }
  await control({ scene: "auto", focus: "auto" });
  await ctx.close(); await browser.close();
})();
