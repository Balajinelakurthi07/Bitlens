import { useEffect, useRef } from "react";
import { ArrowUpRight, FileText } from "lucide-react";
export function Orb({ tone = "solar" }: { tone?: string }) {
  return (
    <span aria-hidden className={"orb " + tone}>
      {[0, 1, 2, 3].map((i) => (
        <i key={i} />
      ))}
    </span>
  );
}
const questions = [
  "How did operating margin change from Q2 to Q3 2026?",
  "How did Tesla total revenues change from Q2 to Q3 2026?",
  "What was Tesla free cash flow in Q3 2026?",
];
const answers = [
  "Tesla’s operating margin rose **1.2 percentage points**, from 1.4% in Q2 to 2.6% in Q3 2026.",
  "Total revenue fell **$190 million** (0.67%), from $28.236 billion in Q2 to $28.046 billion in Q3 2026.",
  "Tesla reported **$1.531 billion** of free cash flow in Q3 2026. Operating cash flow was $6.263 billion and capital expenditures were $4.732 billion.",
];
export const reports = questions.map((question, i) => ({
  question,
  answer: answers[i],
}));
function Report() {
  const values = [5.7, 4.2, 1.4, 2.6];
  const title = "Operating margin";
  return (
    <div className="paper">
      <div className="row">
        <b>◩ &nbsp; TESLA</b>
        <span>Q3 &nbsp; / &nbsp; 2026</span>
      </div>
      <h3>{title}</h3>
      <small>Quarterly results · Percent</small>
      <div className="bars">
        {values.map((v, i) => (
          <div key={i} style={{ height: (v / values[0]) * 75 + "%" }}>
            <b>{v}%</b>
            <span>{["Q4 ’25", "Q1 ’26", "Q2 ’26", "Q3 ’26"][i]}</span>
          </div>
        ))}
      </div>
      <div className="table marked">
        <span>{title}</span>
        <b>Q2 &nbsp; {values[2]}%</b>
        <b>Q3 &nbsp; {values[3]}%</b>
      </div>
      <footer className="row">
        <span>Tesla Q3 update · Redrawn</span>
        <span>04 / 33</span>
      </footer>
    </div>
  );
}
function Orbit() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!,
      ctx = canvas.getContext("2d")!;
    let id = 0;
    const reduced = matchMedia("(prefers-reduced-motion: reduce)");
    function draw(ms: number) {
      ctx.clearRect(0, 0, 1400, 1300);
      const t = ms * 0.00036;
      for (let i = 0; i < 42; i++) {
        const u = i / 41;
        ctx.beginPath();
        for (let k = 0; k <= 220; k++) {
          const a = (k * Math.PI) / 110;
          const r =
            1 + 0.08 * Math.cos(3 * a + t + u * 2) + 0.04 * Math.sin(4 * a - t);
          const x = (530 + u * 126) * Math.cos(a) * r,
            y = (206 + u * 164) * Math.sin(a) * r;
          const angle = -0.54 + 0.22 * Math.sin(t + u * 3);
          ctx.lineTo(
            710 + x * Math.cos(angle) - y * Math.sin(angle),
            665 + x * Math.sin(angle) + y * Math.cos(angle),
          );
        }
        ctx.strokeStyle = i % 7 === 0 ? "#ff916987" : "#ff713531";
        ctx.lineWidth = i % 7 === 0 ? 1.7 : 1;
        ctx.stroke();
      }
      if (!reduced.matches) id = requestAnimationFrame(draw);
    }
    draw(0);
    return () => cancelAnimationFrame(id);
  }, []);
  return <canvas ref={ref} width="1400" height="1300" aria-hidden />;
}
export function HeroArt() {
  return (
    <div className="art" aria-hidden>
      <Orbit />
      <div className="sheet">
        <Report />
      </div>
      <div className="glass">
        <div className="inline">
          <Orb tone="prism" />
          BitLens <small>Sample answer</small>
        </div>
        <p>
          Operating margin rose <strong>1.2 percentage points</strong> from Q2
          to Q3.
        </p>
        <span className="inline">
          <FileText size={14} /> Tesla Q3 · p. 4 <ArrowUpRight size={14} />
        </span>
      </div>
    </div>
  );
}
