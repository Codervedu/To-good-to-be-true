// Record the README animation and preview image from the real page.
//
//   python -m http.server 8000 -d docs
//   npm install --no-save playwright-core
//   node tools/record.mjs http://localhost:8000 /usr/bin/google-chrome
//
// Needs ffmpeg. Writes docs/puzzle.gif and docs/preview.png.
import { execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const { chromium } = createRequire(join(process.cwd(), "package.json"))("playwright-core");
const [url, executablePath] = process.argv.slice(2);
const docs = fileURLToPath(new URL("../docs/", import.meta.url));
const browser = await chromium.launch({ executablePath, args: ["--no-sandbox"] });
const page = await browser.newPage({ viewport: { width: 1100, height: 800 }, reducedMotion: "reduce" });
await page.goto(`${url}/#03-voices`);
await page.waitForSelector(".code");
await page.evaluate(() => document.fonts.ready);
await page.locator(".sheet").evaluate((node) => scrollTo(0, node.getBoundingClientRect().top + scrollY));

const folder = mkdtempSync(join(tmpdir(), "puzzle-"));
const list = [];
async function hold(seconds) {
  const file = join(folder, `${list.length}.png`);
  await page.screenshot({ path: file });
  list.push(`file '${file}'\nduration ${seconds}`);
  return file;
}
const point = (text) => page.locator("button.line", { hasText: text }).hover();
const pick = (text) => page.locator("button.line", { hasText: text }).click();
await hold(3);
await point("model = ");
await hold(0.6);
await pick("model = ");
await hold(3.2);
await point("folds = ");
await hold(0.8);
await pick("folds = ");
await page.mouse.move(5, 5);
const preview = await hold(3.5);
await page.locator(".clue").evaluate((node) => scrollTo(0, node.getBoundingClientRect().top + scrollY - 20));
const last = await hold(5);
await browser.close();

const index = join(folder, "list.txt");
writeFileSync(index, list.join("\n") + `\nfile '${last}'\n`);
const filter = "scale=900:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=none";
execFileSync("ffmpeg", ["-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", index, "-filter_complex", filter, "-fps_mode", "vfr", join(docs, "puzzle.gif")]);
execFileSync("ffmpeg", ["-y", "-v", "error", "-i", preview, join(docs, "preview.png")]);
