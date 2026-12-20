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
export const reports = [
  {
    title: "Operating margin",
    unit: "%",
    values: [9, 11, 12, 15],
    question: "How did operating margin change?",
    answer:
      "Operating margin rose **3 percentage points**, from 12% in Q3 to 15% in Q4.",
  },
  {
    title: "Revenue",
    unit: "$M",
    values: [64, 72, 80, 90],
    question: "How fast did revenue grow?",
    answer:
      "Revenue rose from $80M to $90M, up **12.5%** quarter over quarter.",
  },
  {
    title: "Free cash flow",
    unit: "$M",
    values: [6, 8, 10, 14],
    question: "What was Q4 free cash flow?",
    answer: "Free cash flow reached **$14M** in Q4, up $4M from Q3.",
  },
];
export function Report({ page = 1, mark = false, scan = false }) {
  const { title, unit, values } = reports[page - 1];
  return (
    <div className="paper">
      <div className="row">
        <b>◩ &nbsp; MARLOW</b>
        <span>Q4 &nbsp; / &nbsp; 2026</span>
      </div>
      <h3>{title}</h3>
      <small>
        Quarterly results · {unit === "%" ? "Percent" : "USD millions"}
      </small>
      <div className="bars">
        {values.map((v, i) => (
          <div key={i} style={{ height: (v / values[3]) * 75 + "%" }}>
            <b>
              {v}
              {unit === "%" ? "%" : ""}
            </b>
            <span>Q{i + 1}</span>
          </div>
        ))}
      </div>
      <div className={"table " + (mark ? "marked" : "")}>
        <span>{title}</span>
        <b>
          Q3 &nbsp; {values[2]}
          {unit === "%" ? "%" : ""}
        </b>
        <b>
          Q4 &nbsp; {values[3]}
          {unit === "%" ? "%" : ""}
        </b>
      </div>
      <footer className="row">
        <span>Illustrative financial report</span>
        <span>0{page} / 03</span>
      </footer>
      {scan && <div className="scan" />}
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
        <Report mark />
      </div>
      <div className="glass">
        <div className="inline">
          <Orb tone="prism" />
          BitLens <small>Sample answer</small>
        </div>
        <p>
          Operating margin rose <strong>3 percentage points</strong> from Q3 to
          Q4.
        </p>
        <span className="inline">
          <FileText size={14} /> Marlow Q4 · p. 1 <ArrowUpRight size={14} />
        </span>
      </div>
    </div>
  );
}
