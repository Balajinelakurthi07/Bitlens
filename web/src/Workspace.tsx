import { useEffect, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  ArrowUpRight,
  ArrowUp,
  FileText,
  Upload,
  Square,
  Minus,
  Plus,
  RotateCcw,
} from "lucide-react";
import Markdown from "react-markdown";
import gfm from "remark-gfm";
import { Orb, Report, reports } from "./Visual";
import { request, stream, type Doc, type Page } from "./api";
const sample = {
  doc_id: "sample",
  doc_name: "Marlow · Q4 2026",
  total_pages: 3,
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
  audit?: string;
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
      demo ? { ...sample, page_num: 1 } : undefined,
    );
  const [zoom, size] = useState(100),
    [tab, switchTab] = useState(false),
    [input, type] = useState(""),
    [turns, update] = useState<Turn[]>([]),
    [status, set] = useState(""),
    [error, warn] = useState(""),
    [job, progress] = useState("");
  const abort = useRef<AbortController | null>(null),
    bottom = useRef<HTMLDivElement>(null);
  async function refresh() {
    const data = await (await request("documents")).json();
    setDocs(data.documents);
    if (data.documents.length) open({ ...data.documents[0], page_num: 1 });
  }
  useEffect(() => {
    if (!demo) {
      request("auth/me")
        .then((r) => r.json())
        .then(({ user }) =>
          identify(user.full_name + " · " + user.department_id),
        )
        .catch(() => {
          sessionStorage.removeItem("token");
          location.hash = "";
        });
      refresh().catch((e) => warn(String(e)));
    }
    return () => abort.current?.abort();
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
  async function upload(file: File) {
    const data = new FormData();
    data.append("file", file);
    progress("Uploading…");
    warn("");
    try {
      const { job_id } = await (
        await request("upload", { method: "POST", body: data })
      ).json();
      for (let i = 0; i < 600; i++) {
        await wait(1500);
        const job = await (await request("jobs/" + job_id)).json();
        if (job.stage === "ready") {
          await refresh();
          select(job.doc_id);
          open({ ...job, page_num: 1 });
          return;
        }
        if (job.stage === "failed") throw Error("Indexing failed.");
        progress(job.stage + " · " + job.total_pages + " pages");
      }
      throw Error("Indexing is taking longer than expected. Refresh later.");
    } catch (e) {
      warn(String(e));
    } finally {
      progress("");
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
    render();
    warn("");
    type("");
    set("Searching pages…");
    switchTab(false);
    try {
      if (index !== undefined) {
        const entry = reports[index],
          p = { ...sample, page_num: index + 1, is_matched: true };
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
          "Guided example · Prewritten answer and illustrative scan. No model request.";
      } else {
        for await (const ev of stream(q, scope, control.signal)) {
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
          if (ev.type === "delta") turn.text += ev.text;
          if (ev.type === "done") {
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
      if (!control.signal.aborted) warn(String(e));
    } finally {
      if (!control.signal.aborted) set("");
    }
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
                  {d.doc_name}
                </option>
              ))}
            </select>
            <label className="inline">
              <Upload />
              Upload
              <input
                type="file"
                disabled={!!job}
                accept=".pdf"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) upload(f);
                  e.target.value = "";
                }}
              />
            </label>
          </div>
        )}
        <div className="messages">
          {!turns.length && (
            <>
              <div className="eyebrow">
                {demo ? "Marlow · Fictional report" : "Visual search"}
              </div>
              <h2>{demo ? "Explore the numbers." : "Ask your reports."}</h2>
              <p>
                {demo
                  ? "Choose a question to see a sample answer and inspect the supporting page."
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
                        {p.doc_name} · p. {p.page_num} ↗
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
                  Marlow Q4 · p. {t.pages[0].page_num}
                  <ArrowUpRight />
                </button>
              )}
              {t.info && (
                <details>
                  <summary>Behind this answer</summary>
                  <p>{t.info}</p>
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
          {status && <p role="status">{status}</p>}
          {job && <p>{job}</p>}
          {error && <p role="alert">{error}</p>}
          <div ref={bottom} />
        </div>
        {demo ? (
          <div className="choices">
            <small>Sample questions · Prewritten answers</small>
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
                width: demo
                  ? "min(" + zoom + "%," + zoom * 0.53 + "vh)"
                  : zoom + "%",
              }}
            >
              {demo ? (
                <Report
                  page={num}
                  scan={!!status}
                  mark={
                    !status && turns.some((t) => t.pages[0]?.page_num === num)
                  }
                />
              ) : (
                <PageImage page={page} />
              )}
            </div>
          ) : (
            "Select a report to view evidence"
          )}
        </div>
        {page && (
          <div className="pages">
            <button
              aria-label="Previous page"
              disabled={num <= 1}
              onClick={() => view({ ...page, page_num: num - 1 })}
            >
              <ChevronLeft />
            </button>
            Page {num} of {page.total_pages}
            <button
              aria-label="Next page"
              disabled={num >= page.total_pages}
              onClick={() => view({ ...page, page_num: num + 1 })}
            >
              <ChevronRight />
            </button>
          </div>
        )}
      </section>
    </main>
  );
}
