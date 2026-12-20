import { chromium } from "playwright";
import assert from "node:assert/strict";
const b = await chromium.launch({ channel: "chrome" });
try {
  for (const width of [1440, 390]) {
    const p = await b.newPage({ viewport: { width, height: 900 } });
    const errors = [];
    p.on("pageerror", (e) => console.error(e) || errors.push(e.message));
    p.setDefaultTimeout(6000);
    await p.goto(process.env.URL || "http://127.0.0.1:5176/");
    await p.getByText("Try the demo").waitFor();
    await p.evaluate(() => document.fonts.ready);
    const shot = (stage) =>
      p.screenshot({ path: "/tmp/bitlens-" + stage + width + ".png" });
    await shot("home");
    await p.getByText("Try the demo").click();
    await p.getByText("How fast did revenue grow?").click();
    await p.getByText("Behind this answer").waitFor();
    await p.locator(".cite").click();
    await p.locator(".marked").waitFor();
    await shot("demo");
    await p.getByLabel("Next page").click();
    await p.getByText("Page 3 of 3").waitFor();
    await p.getByRole("button", { name: "Sign in" }).click();
    await p.locator("dialog").waitFor();
    await p.keyboard.press("Escape");
    // Exercise the authenticated renderer without contacting a provider.
    const fixture = {
      doc_name: "Annual.pdf",
      doc_id: "A",
      total_pages: 9,
      page_num: 8,
      score: 1,
    };
    await p.route("**/api/**", async (route) => {
      const path = new URL(route.request().url()).pathname;
      if (path === "/api/auth/login")
        return route.fulfill({ json: { token: "local-test" } });
      assert.equal(
        route.request().headers().authorization,
        "Bearer local-test",
      );
      if (path === "/api/auth/me")
        return route.fulfill({
          json: { user: { full_name: "Test", department_id: "finance" } },
        });
      if (path === "/api/documents")
        return route.fulfill({ json: { documents: [fixture] } });
      if (path.startsWith("/api/pages/"))
        return route.fulfill({
          contentType: "image/svg+xml",
          body: '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"></svg>',
        });
      assert.equal(path, "/api/query/stream");
      const events = [
        {
          type: "sources",
          pages: [
            fixture,
            { ...fixture, doc_id: "B", doc_name: "Quarter.pdf" },
          ],
        },
        { type: "delta", text: "Revenue **rose** [S" },
        { type: "delta", text: "2]" },
        { type: "done", search_ms: 80, total_ms: 240 },
      ];
      return route.fulfill({
        contentType: "application/x-ndjson",
        body: events.map((e) => JSON.stringify(e) + "\n").join(""),
      });
    });
    await p.getByRole("button", { name: "Sign in" }).click();
    await p.getByPlaceholder("Work email").fill("test@example.org");
    await p.getByPlaceholder("Password").fill("test-login");
    await p.locator("dialog form button").click();
    await p.getByPlaceholder("Ask about your reports…").fill("Revenue?");
    await p.getByLabel("Send", { exact: true }).click();
    await p.getByText("Quarter.pdf · p. 8 ↗").click();
    await p.getByAltText("Quarter.pdf page 8").waitFor();
    await p.getByText("Sign out").click();
    assert.deepEqual(errors, []);
    await p.close();
  }
} finally {
  await b.close();
}
