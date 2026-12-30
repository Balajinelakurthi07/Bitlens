import { Versions } from "./Versions";
import { Ingestion, type UploadJob } from "./Ingestion";
import { useEffect, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  ArrowUpRight,
  ArrowUp,
  FileText,
  Square,
  Minus,
  Plus,
  RotateCcw,
} from "lucide-react";
import Markdown from "react-markdown";
import gfm from "remark-gfm";
import { Orb, reports } from "./Visual";
import tesla from "./tesla-q3-page4.jpg";
import { reveal, request, stream, type Doc, type Page } from "./api";
const sample = {
  doc_id: "sample",
  doc_name: "Tesla · Q3 2026",
  total_pages: 33,
};
const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));
function PageImage({ page }: { page: Page }) {
  const [url, set] = useState("");
  useEffect(() => {
    let active = true,
      src = "";
    request("pages/" + encodeURIComponent(page.doc_id) + "/" + page.page_num)
      .then((r) => r.blob())
      .then((blob) => {
        if (active) {
          src = URL.createObjectURL(blob);
          set(src);
        }
      })
      .catch(() => {
        if (active) set("failed");
      });
    return () => {
      active = false;
      URL.revokeObjectURL(src);
    };
  }, [page.doc_id, page.page_num]);
  return !url ? (
    "Loading page…"
  ) : url === "failed" ? (
    "Page unavailable"
  ) : (
    <img alt={page.doc_name + " page " + page.page_num} src={url} />
  );
}
function Audit({ id }: { id: string }) {
  const [result, set] = useState("Checking citations…");
  useEffect(() => {
    let active = true;
    async function poll() {
      for (let i = 0; i < 60 && active; i++) {
        await wait(1600);
        const a = await (await request("audits/" + id)).json();
        if (a.status !== "pending") {
          set(
            a.status === "done"
              ? "Model evaluation · " +
                  a.verdict +
                  " · " +
                  a.overall_score +
                  "/5"
              : "Evaluation unavailable",
          );
          return;
        }
      }
      set("Evaluation timed out");
    }
    poll().catch(() => set("Evaluation unavailable"));
    return () => {
      active = false;
    };
  }, [id]);
  return <small>{result}</small>;
}
type Turn = {
  q: string;
  text: string;
  pages: Page[];
  info?: string;
  pipeline?: {
    release: string;
    model: string;
    provider_version?: string;
    encoder: string;
    prompt_hash: string;
    pipeline_id: string;
    top_k: number;
  };
  audit?: string;
  verification?: { status: string; attempts: number; review_ms: number };
};
export function Workspace({
  demo,
  login,
}: {
  demo: boolean;
  login: () => void;
}) {
  const [identity, identify] = useState("");
  const [docs, setDocs] = useState<Doc[]>(demo ? [sample] : []),
    [scope, select] = useState(""),
    [page, open] = useState<Page | undefined>(
      demo ? { ...sample, page_num: 4 } : undefined,
    );
  const [zoom, size] = useState(100),
    [tab, switchTab] = useState(false),
    [input, type] = useState(""),
    [turns, update] = useState<Turn[]>([]),
    [status, set] = useState(""),
    [error, warn] = useState(""),
    [job, progress] = useState<UploadJob | null>(null);
  const abort = useRef<AbortController | null>(null),
    bottom = useRef<HTMLDivElement>(null);
  const [history, setHistory] = useState<Doc[]>([]);
  const [mode, setMode] = useState<"fast" | "verified">("fast");
  const [compare, setCompare] = useState("");
  const [asOf, setAsOf] = useState("");
  const requestId = useRef(0);
  const poll = useRef(0);
  async function refresh(date = "", id = "") {
    const current = ++requestId.current;
    const data = await (
      await request("documents" + (date ? "?as_of=" + date : ""))
    ).json();
    if (current !== requestId.current) return;
    setHistory(data.history || data.documents);
    setDocs(data.documents);
    setAsOf(date);
    setCompare("");
    const target = data.documents.find((d: Doc) => d.doc_id === id);
    select(target ? id : "");
    const first = target || data.documents[0];
    open(first ? { ...first, page_num: 1 } : undefined);
    size(100);
  }
  useEffect(() => {
    if (!demo) {
      request("auth/me")
        .then((r) => r.json())
        .then(({ user }) =>
          identify(user.full_name + " · " + user.department_id),
        )
        .catch((error) => {
          if (error.status !== 401)
            return warn("Could not verify your session. Please refresh.");
          sessionStorage.removeItem("bitlens-upload");
          sessionStorage.removeItem("token");
          location.hash = "";
        });
      refresh().catch((e) => warn(String(e)));
      const pending = sessionStorage.getItem("bitlens-upload");
      if (pending) void followUpload(pending);
    }
    return () => {
      poll.current++;
      abort.current?.abort();
    };
  }, []);
  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "nearest" });
  }, [turns, status]);
  const [focus, flash] = useState(0);
  function view(p: Page) {
    open(p);
    size(100);
    flash((i) => i + 1);
    switchTab(true);
  }
  async function upload(file: File, date: string, parent?: Doc) {
    const data = new FormData();
    data.append("file", file);
    data.append("valid_from", date);
    if (parent?.series_id) {
      data.append("series_id", parent.series_id);
      data.append("department_id", parent.department_id!);
    }
    progress({
      doc_name: file.name,
      stage: "uploading",
      message: "Uploading PDF",
    });
    warn("");
    try {
      const start = await (
        await request("upload", { method: "POST", body: data })
      ).json();
      sessionStorage.setItem("bitlens-upload", start.job_id);
      progress(start);
      await followUpload(start.job_id, start.joined);
    } catch (e) {
      progress(null);
      warn(String(e));
    }
  }
  async function followUpload(id: string, joined = false) {
    const generation = ++poll.current;
    let failures = 0;
    try {
      for (let i = 0; i < 1200; i++) {
        if (generation !== poll.current) return;
        let response: Response;
        try {
          response = await request("jobs/" + encodeURIComponent(id));
          failures = 0;
        } catch (error) {
          if (
            error instanceof Error &&
            "status" in error &&
            (error.status === 401 || error.status === 404)
          ) {
            sessionStorage.removeItem("bitlens-upload");
            throw error;
          }
          if (++failures >= 5) throw error;
          await wait(1000 * failures);
          continue;
        }
        const current = await response.json();
        if (generation !== poll.current) return;
        if (current.stage === "failed") {
          sessionStorage.removeItem("bitlens-upload");
          throw Error(current.message || "Indexing failed.");
        }
        if (current.stage === "ready") {
          sessionStorage.removeItem("bitlens-upload");
          await refresh(current.valid_from || "", current.doc_id);
          update([]);
          size(100);
          progress({ ...current, duplicate: current.duplicate || joined });
          return;
        }
        progress(current);
        await wait(i < 10 ? 750 : 2500);
      }
      throw Error(
        "Indexing is taking longer than expected. Refresh to resume.",
      );
    } catch (e) {
      if (generation !== poll.current) return;
      progress(null);
      warn(String(e));
    }
  }
  async function ask(q: string, index?: number) {
    if (status || !q.trim()) return;
    const control = new AbortController();
    abort.current = control;
    const turn: Turn = { q, text: "", pages: [] };
    function render() {
      if (!control.signal.aborted) update([...turns, { ...turn }]);
    }
    const writer = reveal(control.signal, (part) => {
      turn.text += part;
      render();
    });
    render();
    warn("");
    type("");
    set("Searching pages…");
    switchTab(false);
    try {
      if (index !== undefined) {
        const entry = reports[index],
          p = {
            ...sample,
            page_num: 4,
            is_matched: true,
          };
        open(p);
        size(100);
        await wait(1150);
        if (control.signal.aborted) return;
        turn.pages = [p];
        set("Reading the report…");
        for (const word of entry.answer.split(" ")) {
          await wait(75);
          if (control.signal.aborted) return;
          turn.text += word + " ";
          render();
        }
        turn.info =
          "Prewritten answer · Source · Tesla’s Q3 financial summary, page 4.";
      } else {
        let pending = "";
        for await (const ev of stream(
          q,
          scope,
          control.signal,
          asOf,
          compare,
          mode,
        )) {
          if (ev.type === "status" && mode === "verified")
            set(ev.message + "…");
          if (ev.type === "sources") {
            turn.pages = ev.pages;
            if (ev.pages.length) {
              open(
                [...ev.pages].sort(
                  (a, b) => (b.score || 0) - (a.score || 0),
                )[0],
              );
              size(100);
            }
            set("Reading the report…");
          }
          if (ev.type === "delta") {
            set(ev.cached ? "Replaying cached answer…" : "Writing answer…");
            if (mode === "verified") {
              pending += ev.text;
              set("Displaying result…");
            } else writer.push(ev.text);
          }
          if (ev.type === "done") {
            if (mode === "verified") {
              if (!ev.verification)
                throw Error("Verification unavailable. Please retry.");
              turn.text = pending;
            }
            turn.pipeline = ev.pipeline;
            turn.verification = ev.verification;
            await writer.finish();
            if (control.signal.aborted) return;
            turn.info = ev.cached
              ? "Cached answer"
              : ev.search_ms + " ms search · " + ev.total_ms + " ms total";
            turn.audit = ev.audit_id;
          }
          render();
        }
      }
      render();
    } catch (e) {
      await writer.finish();
      if (!control.signal.aborted) warn(String(e));
    } finally {
      if (!control.signal.aborted) set("");
    }
  }
  function navigate(to: number) {
    if (!page) return;
    const source = [...turns]
      .reverse()
      .flatMap((t) => t.pages)
      .find((p) => p.doc_id === page.doc_id && p.page_num === to);
    view(source ?? { ...page, page_num: to });
  }
  const num = page?.page_num || 1;
  return (
    <main className={"workspace " + (tab ? "showPage" : "")}>
      <div className="mobile">
        <button onClick={() => switchTab(false)}>Questions</button>
        <button onClick={() => switchTab(true)}>Evidence · {num}</button>
      </div>
      <section className="chat">
        <div className="toolbar row">
          <div className="inline">
            <Orb tone="prism" />
            {demo ? "Guided demo" : identity || "Workspace"}
          </div>
          <button
            title="Clear conversation"
            aria-label="Clear conversation"
            disabled={!!status}
            onClick={() => {
              update([]);
              warn("");
            }}
          >
            <RotateCcw />
          </button>
        </div>
        {!demo && (
          <div className="row library">
            <select
              aria-label="Document scope"
              value={scope}
              onChange={(e) => {
                const id = e.target.value;
                select(id);
                const doc = docs.find((d) => d.doc_id === id);
                if (doc) open({ ...doc, page_num: 1 });
              }}
            >
              <option value="">All reports ({docs.length})</option>
              {docs.map((d) => (
                <option key={d.doc_id} value={d.doc_id}>
                  {d.doc_name} {d.valid_from ? " · " + d.valid_from : ""}
                </option>
              ))}
            </select>
          </div>
        )}
        {!demo && (
          <Versions
            compare={compare}
            setCompare={(date) => {
              setCompare(date);
              update([]);
            }}
            history={history}
            asOf={asOf}
            disabled={!!status || (!!job && job.stage !== "ready")}
            upload={upload}
            change={(date, id) => {
              update([]);
              warn("");
              refresh(date, id).catch((e) => warn(String(e)));
            }}
          />
        )}
        {job && <Ingestion job={job} close={() => progress(null)} />}
        <div className="messages">
          {!turns.length && (
            <>
              <div className="eyebrow">
                {demo ? "Tesla · Q3 2026 update" : "Visual search"}
              </div>
              <h2>{demo ? "Explore the numbers." : "Ask your reports."}</h2>
              <p>
                {demo
                  ? "Choose a question and check the answer against Tesla’s financial summary."
                  : "Upload a PDF or select a report, then ask about a chart, table or footnote."}
              </p>
            </>
          )}
          {turns.map((t, i) => (
            <article key={i}>
              <div className="question">{t.q}</div>
              <div className="inline">
                <Orb tone="aurora" />
                BitLens
                {t.verification && (
                  <small className={"verdict " + t.verification.status}>
                    {t.verification.status === "passed"
                      ? "✓ Verified"
                      : t.verification.status === "unavailable"
                        ? "Review unavailable"
                        : t.verification.status === "no_evidence"
                          ? "No evidence"
                          : "Answer withheld"}
                  </small>
                )}
              </div>
              <Markdown
                remarkPlugins={[gfm]}
                allowedElements={[
                  "p",
                  "em",
                  "strong",
                  "ul",
                  "ol",
                  "li",
                  "h1",
                  "h2",
                  "h3",
                  "table",
                  "thead",
                  "tbody",
                  "tr",
                  "th",
                  "td",
                  "code",
                  "br",
                  "hr",
                  "a",
                ]}
                components={{
                  a: ({ href, children }) => {
                    const p = t.pages[Number(href?.replace("#source", "")) - 1];
                    return p && href?.startsWith("#source") ? (
                      <button className="cite" onClick={() => view(p)}>
                        {p.doc_name} · p. {p.page_num}
                        {p.evidence_date
                          ? " · as of " + p.evidence_date
                          : p.valid_from
                            ? " · " + p.valid_from
                            : ""}{" "}
                        ↗
                      </button>
                    ) : (
                      <>{children}</>
                    );
                  },
                }}
              >
                {t.text.replace(/\[S(\d+)\]/g, "[source](#source$1)")}
              </Markdown>
              {demo && t.text && (
                <button className="cite" onClick={() => view(t.pages[0])}>
                  <FileText />
                  Tesla Q3 · p. {t.pages[0].page_num}
                  <ArrowUpRight />
                </button>
              )}
              {t.info && (
                <details>
                  <summary>Behind this answer</summary>
                  <p>{t.info}</p>
                  {t.verification && (
                    <p>
                      Verified mode · {t.verification.review_ms} ms review ·{" "}
                      {t.verification.attempts} drafts
                    </p>
                  )}
                  {t.pipeline && (
                    <p style={{ overflowWrap: "anywhere" }}>
                      Release {t.pipeline.release} ·{" "}
                      {t.pipeline.provider_version || t.pipeline.model}
                      <br />
                      {t.pipeline.encoder} · Top {t.pipeline.top_k}
                      <br />
                      Prompts {t.pipeline.prompt_hash.slice(0, 10)} · Pipeline{" "}
                      {t.pipeline.pipeline_id.slice(0, 10)}
                    </p>
                  )}
                  {t.pages.map((p, j) => (
                    <button key={j} onClick={() => view(p)}>
                      S{j + 1} · {p.doc_name} · {p.page_num} ·{" "}
                      {p.is_matched ? "Match" : "Context"} {p.score?.toFixed(2)}
                    </button>
                  ))}
                  {t.audit && <Audit id={t.audit} />}
                </details>
              )}
            </article>
          ))}
          {status && (
            <p
              role="status"
              className={mode === "verified" ? "reviewProgress" : ""}
            >
              <span key={status}>{status}</span>
            </p>
          )}
          {error && <p role="alert">{error}</p>}
          <div ref={bottom} />
        </div>
        {demo ? (
          <div className="choices">
            <small>Tesla · Prewritten answers</small>
            {reports.map((r, i) => (
              <button
                key={i}
                disabled={!!status}
                onClick={() => ask(r.question, i)}
              >
                {r.question}
                <ArrowUpRight />
              </button>
            ))}
            <button onClick={login}>
              Use your own reports <ArrowUpRight />
            </button>
          </div>
        ) : (
          <>
            <div className="modeChoice" role="group" aria-label="Answer mode">
              {(["fast", "verified"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  disabled={!!status}
                  aria-pressed={mode === m}
                  onClick={() => setMode(m)}
                >
                  {m === "fast" ? "Fast" : "Verified"}
                </button>
              ))}
              <small>
                {mode === "fast"
                  ? "Stream as written"
                  : "Check before showing · slower"}
              </small>
            </div>
            <form
              className={"composer " + (status ? "active" : "")}
              onSubmit={(e) => {
                e.preventDefault();
                ask(input);
              }}
            >
              <input
                value={input}
                onChange={(e) => type(e.target.value)}
                placeholder="Ask about your reports…"
                maxLength={4000}
              />
              {status ? (
                <button
                  key="stop"
                  type="button"
                  aria-label="Stop"
                  onClick={() => {
                    abort.current?.abort();
                    set("");
                    warn("Generation stopped.");
                  }}
                >
                  <Square />
                </button>
              ) : (
                <button aria-label="Send" disabled={!input.trim()}>
                  <ArrowUp />
                </button>
              )}
            </form>
          </>
        )}
      </section>
      <section className="viewer">
        <div className="toolbar row">
          <span>
            <FileText /> {page?.doc_name || "Source evidence"}
          </span>
          <div className="inline">
            <button
              aria-label="Zoom out"
              disabled={zoom <= 60}
              onClick={() => size(zoom - 20)}
            >
              <Minus />
            </button>
            {zoom}%
            <button
              aria-label="Zoom in"
              disabled={zoom >= 220}
              onClick={() => size(zoom + 20)}
            >
              <Plus />
            </button>
          </div>
        </div>
        <div className="canvas">
          {page ? (
            <div
              key={page.doc_id + ":" + num + ":" + focus}
              className={"document " + (focus ? "focused" : "")}
              style={{
                width: zoom + "%",
              }}
            >
              <div className="evidence">
                {demo ? (
                  <>
                    <img
                      alt="Tesla Q3 2026 financial summary, page 4"
                      src={tesla}
                    />
                    {status === "Searching pages…" && <div className="scan" />}
                  </>
                ) : (
                  <PageImage page={page} />
                )}
              </div>
            </div>
          ) : (
            "Select a report to view evidence"
          )}
        </div>
        {demo ? (
          <div className="pages">
            Financial summary · Page 4 of 33 · Excerpt
          </div>
        ) : (
          page && (
            <div className="pages">
              <button
                aria-label="Previous page"
                disabled={num <= 1}
                onClick={() => navigate(num - 1)}
              >
                <ChevronLeft />
              </button>
              Page {num} of {page.total_pages}
              <button
                aria-label="Next page"
                disabled={num >= page.total_pages}
                onClick={() => navigate(num + 1)}
              >
                <ChevronRight />
              </button>
            </div>
          )
        )}
      </section>
    </main>
  );
}
