// Capture the running UI without a personal browser profile or live customer data.
import { chromium } from "playwright";
import { mkdir } from "node:fs/promises";
const path = "/tmp/bitlens-capture";
await mkdir(path, { recursive: true });
const b = await chromium.launch({ channel: "chrome" });
try {
  const p = await b.newPage({ viewport: { width: 1440, height: 900 } });
  await p.goto("http://127.0.0.1:5176");
  await p.getByText("Try the demo").waitFor();
  await p.evaluate(() => document.fonts.ready);
  await p.screenshot({ path: "../docs/media/home.png" });
  await p.addStyleTag({
    content:
      "button:hover,a:hover{outline:2px solid #ffad76;outline-offset:3px} *{cursor:none!important}",
  });
  let i = 0;
  async function record(seconds) {
    const start = Date.now();
    for (let j = 0; j < seconds * 12; j++) {
      await p.waitForTimeout(Math.max(0, start + (j * 1000) / 12 - Date.now()));
      await p.screenshot({
        path: path + "/frame" + String(i++).padStart(4, "0") + ".jpg",
        quality: 92,
      });
    }
  }
  async function click(locator) {
    await locator.hover();
    await record(0.5);
    await locator.click();
    await p.mouse.move(0, 0);
  }
  await record(3);
  await click(p.getByText("Try the demo"));
  await record(2);
  await click(
    p.getByText("How did operating margin change from Q2 to Q3 2026?"),
  );
  await record(4);
  await click(p.locator(".cite").first());
  await record(2);
  await click(
    p.getByText("How did Tesla total revenues change from Q2 to Q3 2026?"),
  );
  await record(4);
  await click(p.locator(".cite").last());
  await record(2);
  await p.screenshot({ path: "../docs/media/workspace.png" });
  await p.locator(".brand").click();
  await record(2);
  console.log(i, "frames");
} finally {
  await b.close();
}
