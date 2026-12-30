import { chromium } from "playwright";
import assert from "node:assert/strict";
const b = await chromium.launch({ channel: "chrome" });
try {
  for (const width of [1440, 390]) {
    const p = await b.newPage({ viewport: { width, height: 900 } });
    const errors = [];
    let expectedMode = "fast";
    p.on("pageerror", (e) => console.error(e) || errors.push(e.message));
    p.setDefaultTimeout(6000);
    await p.goto(process.env.URL || "http://127.0.0.1:5176/");
    await p.getByText("Try the demo").waitFor();
    await p.evaluate(() => document.fonts.ready);
    const shot = (stage) =>
      p.screenshot({ path: "/tmp/bitlens-" + stage + width + ".png" });
    await shot("home");
    await p.getByText("Try the demo").click();
    await p
      .getByText("How did Tesla total revenues change from Q2 to Q3 2026?")
      .click();
    await p.getByText("Behind this answer").waitFor();
    await p.locator(".cite").click();
    await p.getByAltText("Tesla Q3 2026 financial summary, page 4").waitFor();
    await shot("demo");
    await p.getByRole("button", { name: "Sign in" }).click();
    await p.locator("dialog").waitFor();
    await p.keyboard.press("Escape");
    // Exercise the authenticated renderer without contacting a provider.
    const fixture = {
      doc_name: "Annual.pdf",
      doc_id: "A",
      series_id: "friendly",
      department_id: "finance",
      valid_from: "2026-01-01",
      total_pages: 9,
      page_num: 8,
      score: 1,
    };
    let uploads = 0,
      polls = 0;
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
      if (path === "/api/upload") {
        uploads++;
        return route.fulfill({
          json: {
            ...fixture,
            job_id: "1",
            stage: "checking",
            message: "Checking for duplicate reports",
          },
        });
      }
      if (path === "/api/jobs/1") {
        polls++;
        return route.fulfill({
          json: {
            ...fixture,
            stage: polls <= 3 ? "encoding" : "ready",
            message: "Encoding visual patches",
            completed_pages: 4,
            duplicate: uploads === 2,
          },
        });
      }
      if (path === "/api/documents") {
        const prior = {
          ...fixture,
          doc_id: "older",
          doc_name: "Previous.pdf",
          valid_from: "2025-01-01",
          valid_to: "2026-01-01",
        };
        return route.fulfill({
          json: {
            documents: [
              route.request().url().includes("2025-01-01") ? prior : fixture,
            ],
            history: [prior, fixture],
          },
        });
      }
      if (path.startsWith("/api/pages/"))
        return route.fulfill({
          contentType: "image/svg+xml",
          body: '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100"></svg>',
        });
      assert.equal(path, "/api/query/stream");
      assert.equal(route.request().postDataJSON().compare_to, "2025-02-01");
      assert.equal(route.request().postDataJSON().mode, expectedMode);
      const events = [
        { type: "status", message: "Checking claims and citations" },
        {
          type: "sources",
          pages: [
            fixture,
            { ...fixture, doc_id: "B", doc_name: "Quarter.pdf" },
          ],
        },
        { type: "delta", text: "Revenue **rose** [S" },
        { type: "delta", text: "2]" },
        {
          type: "done",
          verification:
            expectedMode === "verified"
              ? { status: "passed", attempts: 1, review_ms: 140 }
              : undefined,
          pipeline: {
            release: "v1",
            model: "test-model",
            encoder: "test",
            top_k: 5,
            prompt_hash: "abc",
            pipeline_id: "def",
          },
          search_ms: 80,
          total_ms: 240,
        },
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
    const upload = () =>
      p.locator("input[type=file]").setInputFiles({
        name: "Annual.pdf",
        mimeType: "application/pdf",
        buffer: Buffer.from("mock"),
      });
    await p.getByText("History", { exact: true }).click();
    await p.getByText("Previous.pdf", { exact: false }).first().click();
    await p
      .locator('select[aria-label="Document scope"] option[value="older"]')
      .waitFor({ state: "attached" });
    assert.equal(
      await p.getByLabel("As of", { exact: true }).inputValue(),
      "2025-01-01",
    );
    await upload();
    await p.locator(".versions select").selectOption("friendly");
    await p.locator(".versions input").fill("2026-01-01");
    await p
      .getByText("This document already has a version on that date.")
      .waitFor();
    await p.locator(".versions input").fill("2027-01-01");
    await shot("revision");
    await p.getByText("Index PDF").click();
    await p.getByText("4 / 9 pages").waitFor();
    await shot("ingestion");
    await p.getByText("Report ready").waitFor();
    await upload();
    await p.getByText("Index PDF").click();
    await p.getByText("Already indexed · Using existing report").waitFor();
    await p.getByText("Compare dates").click();
    await p.locator(".compare input").fill("2025-02-01");
    await p.getByPlaceholder("Ask about your reports…").fill("Revenue?");
    await p.getByLabel("Send", { exact: true }).click();
    await p.getByText("Behind this answer").last().click();
    await p.getByText("Release v1 · test-model", { exact: false }).waitFor();
    await p.getByText("Quarter.pdf · p. 8 · 2026-01-01 ↗").click();
    await p.getByAltText("Quarter.pdf page 8").waitFor();
    if (width === 390) await p.getByText("Questions", { exact: true }).click();
    expectedMode = "verified";
    await p.getByRole("button", { name: "Verified", exact: true }).click();
    await p.getByPlaceholder("Ask about your reports…").fill("Revenue again?");
    await p.getByLabel("Send", { exact: true }).click();
    await p.getByText("✓ Verified").waitFor();
    await shot("verified");
    await p.getByText("Sign out").click();
    assert.deepEqual(errors, []);
    await p.close();
  }
} finally {
  await b.close();
}
