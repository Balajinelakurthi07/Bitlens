import { createRoot } from "react-dom/client";
import { useState, useEffect, useRef } from "react";
import {
  ArrowRight,
  ArrowUpRight,
  Play,
  LockKeyhole,
  ChevronRight,
  X,
} from "lucide-react";
import { HeroArt, Orb } from "./Visual";
import { Workspace } from "./Workspace";
import { request, post } from "./api";
import "@fontsource-variable/geist/index.css";
import "@fontsource/instrument-serif/latin-400.css";
import "@fontsource/instrument-serif/latin-400-italic.css";
import "./style.css";
const repo = "https://github.com/Balajinelakurthi07/Bitlens";
const guide = [
  [
    "solar",
    "Keep the layout",
    "Render each PDF page as an image so columns, charts and footnotes stay together.",
  ],
  [
    "aurora",
    "Match the question",
    "ColQwen compares query tokens with visual patches. Qdrant ranks the pages and BitLens adds nearby context.",
  ],
  [
    "prism",
    "Check the answer",
    "Gemini reads the selected pages. Open a citation to compare the answer with the original report.",
  ],
];
function Login({ close }: { close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [signup, toggle] = useState(false),
    [error, fail] = useState(""),
    [busy, set] = useState(false);
  useEffect(() => {
    dialog.current?.showModal();
  }, []);
  return (
    <dialog ref={dialog} onClose={close}>
      <button className="close" aria-label="Close" onClick={close}>
        <X />
      </button>
      <Orb />
      <h2>{signup ? "Join workspace" : "Welcome back"}</h2>
      <form
        onSubmit={async (e) => {
          e.preventDefault();
          set(true);
          fail("");
          const body = Object.fromEntries(new FormData(e.currentTarget));
          try {
            const { token } = await (
              await request(signup ? "auth/signup" : "auth/login", post(body))
            ).json();
            sessionStorage.setItem("token", token);
            location.hash = "workspace";
            close();
          } catch (e) {
            fail(String(e));
          } finally {
            set(false);
          }
        }}
      >
        {signup && (
          <>
            <input
              required
              minLength={2}
              name="full_name"
              placeholder="Full name"
            />
            <input
              required
              name="invite"
              type="password"
              placeholder="Workspace invitation code"
            />
          </>
        )}
        <input required type="email" name="email" placeholder="Work email" />
        <input
          required
          minLength={6}
          type="password"
          name="password"
          placeholder="Password"
        />
        {error && <p role="alert">{error}</p>}
        <button disabled={busy} className="primary">
          {signup ? "Create account" : "Sign in"} <ArrowRight />
        </button>
      </form>
      <button
        onClick={() => {
          toggle(!signup);
          fail("");
        }}
      >
        {signup ? "Back to sign in" : "Have an invitation?"}
      </button>
    </dialog>
  );
}
function App() {
  const [route, go] = useState(location.hash),
    [login, show] = useState(false);
  useEffect(() => {
    function change() {
      go(location.hash);
      if (location.hash !== "#method") scrollTo(0, 0);
    }
    window.addEventListener("hashchange", change);
    return () => window.removeEventListener("hashchange", change);
  }, []);
  const live = route === "#workspace" && !!sessionStorage.token,
    demo = route === "#demo";
  return (
    <>
      <header>
        <nav className="row">
          <a href="#" className="brand">
            <Orb />
            BitLens
          </a>
          <div className="links">
            {!live && !demo && (
              <a href="#method" className="method">
                How it works
              </a>
            )}
            <a className="github" href={repo} target="_blank" rel="noreferrer">
              GitHub <ArrowUpRight />
            </a>
            {live ? (
              <button
                onClick={() => {
                  sessionStorage.removeItem("bitlens-upload");
                  sessionStorage.removeItem("token");
                  location.hash = "";
                }}
              >
                Sign out
              </button>
            ) : sessionStorage.token ? (
              <a href="#workspace">Workspace</a>
            ) : (
              <button className="login" onClick={() => show(true)}>
                Sign in <ArrowRight />
              </button>
            )}
          </div>
        </nav>
      </header>
      {demo || live ? (
        <Workspace
          key={route}
          demo={demo}
          login={() =>
            sessionStorage.token ? (location.hash = "workspace") : show(true)
          }
        />
      ) : (
        <main className="home">
          <section className="hero">
            <div className="intro">
              <div className="eyebrow">
                <span />
                Visual document intelligence
              </div>
              <h1>
                Ask the report.
                <br />
                <em>See the source.</em>
              </h1>
              <p>
                Search financial tables, charts and footnotes visually. Trace
                each answer back to the page it came from.
              </p>
              <div className="actions">
                <a href="#demo" className="primary">
                  <Play size={16} fill="currentColor" />
                  Try the demo
                </a>
                <a href="#method">
                  How it works <ChevronRight />
                </a>
              </div>
              <small className="inline">
                <LockKeyhole size={14} />
                No account needed · Sample report
              </small>
            </div>
            <HeroArt />
          </section>
          <section id="method">
            <div className="eyebrow">Under the hood</div>
            <h2>From pixels to proof.</h2>
            <div className="steps">
              {guide.map(([tone, title, text], i) => (
                <article key={tone}>
                  <div className="row">
                    <Orb tone={tone} />
                    <small>0{i + 1}</small>
                  </div>
                  <h3>{title}</h3>
                  <p>{text}</p>
                </article>
              ))}
            </div>
            <footer className="row">
              <span>Built by Balaji Nelakurthi</span>
              <a href={repo + "/blob/main/benchmarks/BENCHMARK_REPORT.md"}>
                Benchmarks <ArrowUpRight />
              </a>
            </footer>
          </section>
        </main>
      )}
      {login && <Login close={() => show(false)} />}
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
