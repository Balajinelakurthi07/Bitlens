import { Check, CopyCheck, FileText, X } from "lucide-react";
import { Orb } from "./Visual";

const stages = [
  "uploading",
  "checking",
  "rendering",
  "storing",
  "encoding",
  "indexing",
  "ready",
] as const;
export type UploadJob = {
  doc_name: string;
  stage: (typeof stages)[number];
  message: string;
  duplicate?: boolean;
  completed_pages?: number;
  total_pages?: number;
};

export function Ingestion({
  job,
  close,
}: {
  job: UploadJob;
  close: () => void;
}) {
  const done = job.stage === "ready";
  const step = stages.indexOf(job.stage);
  const pages = job.total_pages || 0;
  return (
    <aside className="ingestion" aria-label="Document ingestion">
      <div className="row">
        {done ? (
          job.duplicate ? (
            <CopyCheck />
          ) : (
            <Check />
          )
        ) : (
          <Orb tone={step < 3 ? "solar" : step === 4 ? "aurora" : "prism"} />
        )}
        <div className="jobtext" role="status">
          <b>
            {done
              ? job.duplicate
                ? "Already indexed · Using existing report"
                : "Report ready"
              : job.message}
          </b>
          <small title={job.doc_name}>{job.doc_name}</small>
        </div>
        {done ? (
          <button aria-label="Dismiss upload status" onClick={close}>
            <X />
          </button>
        ) : (
          <FileText />
        )}
      </div>
      {!done && (
        <>
          <div className="pipeline" aria-hidden>
            {stages.slice(0, -1).map((s, i) => (
              <span
                key={s}
                className={i < step ? "complete" : i === step ? "running" : ""}
              />
            ))}
          </div>
          <div className="row">
            <small>Step {step + 1} of 6</small>
            <small>
              {pages > 0
                ? (job.completed_pages || 0) + " / " + pages + " pages"
                : "PDF"}
            </small>
          </div>
        </>
      )}
    </aside>
  );
}
