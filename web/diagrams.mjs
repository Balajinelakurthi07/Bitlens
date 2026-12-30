// Run from web/ with node diagrams.mjs. Each lane reads left to right.
import { chromium } from "playwright";
import { fileURLToPath } from "node:url";
const diagrams = [
  [
    "runtime",
    "From a PDF to a cited answer",
    [
      [
        "Index a report",
        "Duplicate files reuse the existing report within the department.",
        "PDF upload|FastAPI checks the|signed session",
        "Ingestion worker|Neon queue or RQ|SHA-256 deduplication",
        "Render and encode|PDFium pages|Modal · ColQwen2.5",
        "Publish revision|R2 images · Qdrant vectors|Neon effective dates",
      ],
      [
        "Ask a question",
        "Fast can reuse a cached answer. Verified always requests a fresh review.",
        "React workspace|Question and date|or two dates",
        "FastAPI|Check access and|Redis rate limits",
        "Neon registry|Select authorized|document revisions",
        "Fast answer cache|Redis checks scope,|query and release",
      ],
      [
        "Retrieval and delivery",
        "Without eligible evidence, BitLens skips Gemini and returns a no-match message.",
        "Query vectors|Reuse Redis vectors|or call ColQwen2.5",
        "Qdrant search|MaxSim ranking per date|LangGraph for two dates",
        "Visual evidence|Load selected pages|and neighbors from R2",
        "Gemini → React|Fast streams immediately|Verified checks first",
      ],
    ],
  ],
  [
    "trace",
    "Inside a streamed request",
    [
      [
        "Request entry",
        "An invalid session or an exceeded limit can stop the request here.",
        "Trace middleware|Create a trace ID for|the incoming request",
        "Access checks|Verify the session|and department",
        "Revision lookup|Record dates and|eligible document count",
        "Answer cache|Fast checks Redis|Verified bypasses it",
      ],
      [
        "Fast · stream on a miss",
        "The response carries X-Trace-ID so a report can be matched to its trace.",
        "Encoding|Measure time and|vector cache reuse",
        "Retrieval|Time Qdrant search|and collect evidence",
        "Generation|Record model, first token|and invalid citations",
        "Stream and finish|Optional background|audit after delivery",
      ],
      [
        "Verified · review before delivery",
        "Only approved text reaches the user. Errors and failed reviews return a safe message.",
        "Private draft|Send progress only|while drafting",
        "Source checks|Check IDs and dates|then review images",
        "Visual judge|Require 5/5 on grounding|and citation precision",
        "Release decision|Pass, revise once|or withhold",
      ],
    ],
  ],
  [
    "quality",
    "How a release is evaluated",
    [
      [
        "Automatic replay",
        "Every push and pull request runs without live model calls.",
        "GitHub Actions|Test draft blocking|and six saved cases",
        "Local Qdrant|Rank pages using|recorded vectors",
        "Replay answers|Check numbers, source|IDs and evidence order",
        "CI result|Flag score drops or|pipeline changes",
      ],
      [
        "Fresh evaluation",
        "Run manually to test current providers before accepting a new baseline.",
        "Synthetic reports|Six pages with known|figures and questions",
        "Modal|Encode new page|and query vectors",
        "Qdrant + Gemini|Retrieve pages and|generate fresh answers",
        "Compare scores|Recall@5 · nDCG@5|Numbers and citations",
      ],
      [
        "Release changes",
        "A passing check reports test results. Deployment is configured separately.",
        "New release file|Version models, prompts|and generation settings",
        "Review candidates|Inspect fresh answers,|rankings and citations",
        "Commit baseline|Update vectors and|answers together",
        "Rerun CI|Verify replay against|the new release",
      ],
    ],
  ],
];
const browser = await chromium.launch({ channel: "chrome" });
try {
  const page = await browser.newPage({
    viewport: { width: 1200, height: 800 },
    deviceScaleFactor: 3,
  });
  const palettes = [
    ["#eff5ff", "#28589b"],
    ["#eaf8f4", "#116951"],
    ["#fff5e9", "#955011"],
  ];
  for (const [i, [slug, title, rows]] of diagrams.entries()) {
    const html = rows
      .map(([label, note, ...nodes], j) => {
        const [bg, ink] = palettes[j];
        return `<section style="--bg:${bg};--ink:${ink}"><h2><b>0${j + 1}</b>${label}</h2><div>${nodes
          .map((node) => {
            const [name, ...lines] = node.split("|");
            return `<article><strong>${name}</strong>${lines.join("<br>")}</article>`;
          })
          .join(
            '<svg width="38" height="20" viewBox="0 0 38 20"><path d="M4 10H32M25 4L32 10L25 16" fill="none" stroke="currentColor" stroke-width="2"/></svg>',
          )}</div><p>${note}</p></section>`;
      })
      .join("");
    await page.setContent(`<style>
*{box-sizing:border-box}body{margin:0;color:#172c42;font:19px Arial;background:#fff}
main{padding:28px 32px}header,h2,div{display:flex;align-items:center}
header{justify-content:space-between;font-weight:700;font-size:32px}
small,b{font:bold 16px monospace;letter-spacing:1px}small{color:#53657a}
section{background:var(--bg);padding:16px 20px;border-radius:14px;margin-top:16px}
h2,div{color:var(--ink)}h2{font-size:22px;margin:0 0 12px}b{margin-right:14px}
article{flex:1;text-align:center;background:white;border:1px solid #cdd8df;border-radius:9px;line-height:24px;padding:14px 0;color:#3c5063}
strong{display:block;font-size:20px;color:#132b42;margin-bottom:5px}
p{margin:12px 0 0;color:#31485b}
</style><main><header>${title}<small>BITLENS / 0${i + 1}</small></header>${html}${slug === "trace" ? "<p>Trace recorder &nbsp; · &nbsp; Each stage logs duration and failures under one trace ID. Langfuse export is optional.</p>" : ""}</main>`);
    if (
      await page
        .locator("article")
        .evaluateAll((cards) => cards.some((c) => c.offsetHeight > 109))
    )
      throw Error("Wrapped text in " + slug);
    await page.locator("main").screenshot({
      path: fileURLToPath(new URL("../docs/" + slug + ".png", import.meta.url)),
    });
  }
} finally {
  await browser.close();
}
