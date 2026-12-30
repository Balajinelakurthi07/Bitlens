import { useRef, useState } from "react";
import { History, X } from "lucide-react";
import type { Doc } from "./api";

export function Versions({
  compare,
  setCompare,
  history,
  asOf,
  change,
  upload,
  disabled,
}: {
  compare: string;
  setCompare: (date: string) => void;
  history: Doc[];
  asOf: string;
  change: (date: string, id?: string) => void;
  upload: (file: File, date: string, parent?: Doc) => void;
  disabled: boolean;
}) {
  const modal = useRef<HTMLDialogElement>(null);
  const [file, pick] = useState<File | null>(null);
  const [series, choose] = useState("");
  const [date, setDate] = useState("");
  const families = [...new Map(history.map((d) => [d.series_id, d])).values()];
  const parent = families.find((d) => d.series_id === series);
  const conflict =
    !!series &&
    history.some((d) => d.series_id === series && d.valid_from === date);
  return (
    <>
      <div className="versionbar">
        <label>
          As of
          <input
            aria-label="As of"
            type="date"
            disabled={disabled}
            key={asOf}
            defaultValue={asOf || new Date().toISOString().slice(0, 10)}
            onChange={(e) => {
              if (e.target.validity.valid) change(e.target.value);
            }}
          />
        </label>
        {asOf && (
          <button disabled={disabled} onClick={() => change("")}>
            Today
          </button>
        )}
        <button
          disabled={disabled}
          onClick={() => {
            pick(null);
            modal.current?.showModal();
          }}
        >
          <History />
          History
        </button>
        <label className="pick">
          Upload
          <input
            disabled={disabled}
            type="file"
            accept=".pdf"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (!f) return;
              pick(f);
              choose("");
              setDate(new Date().toISOString().slice(0, 10));
              modal.current?.showModal();
              e.target.value = "";
            }}
          />
        </label>
        <details className="compare">
          <summary>
            {compare ? "Comparing with " + compare : "Compare dates"}
          </summary>
          <label>
            Compare with{" "}
            <input
              type="date"
              disabled={disabled}
              value={compare}
              onChange={(e) => setCompare(e.target.value)}
            />
          </label>
          {compare && (
            <button disabled={disabled} onClick={() => setCompare("")}>
              Clear
            </button>
          )}
        </details>
      </div>
      <dialog ref={modal} className="versions">
        <button
          className="close"
          aria-label="Close versions"
          onClick={() => modal.current?.close()}
        >
          <X />
        </button>
        <h2>{file ? "Upload PDF" : "Version history"}</h2>
        {file ? (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              if (!date || conflict) return;
              modal.current?.close();
              upload(file, date, parent);
            }}
          >
            <b>{file.name}</b>
            <label>
              Document
              <select value={series} onChange={(e) => choose(e.target.value)}>
                <option value="">New document</option>
                {families.map((d) => (
                  <option key={d.doc_id} value={d.series_id}>
                    Revision of {d.doc_name} · {d.department_id} ·{" "}
                    {d.series_id?.slice(0, 8)}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Effective from (UTC)
              <input
                required
                type="date"
                value={date}
                onChange={(e) => setDate(e.target.value)}
              />
            </label>
            {parent ? (
              <p>
                Updates {parent.doc_name} from this date. Earlier versions stay
                available.
              </p>
            ) : (
              <p>
                Choose an existing document above if this PDF updates a policy.
              </p>
            )}
            {conflict && (
              <p role="alert">
                This document already has a version on that date.
              </p>
            )}
            <button disabled={disabled || conflict} className="primary">
              Index PDF
            </button>
          </form>
        ) : (
          <>
            <p>
              Dates include the start and exclude the end. Choose a version to
              search it.
            </p>
            {!history.length && <p>No reports yet.</p>}
            {families.map((d) => (
              <section key={d.doc_id}>
                <small>
                  {d.department_id} · {d.series_id?.slice(0, 8)}
                </small>
                {history
                  .filter((h) => h.series_id === d.series_id)
                  .map((h) => (
                    <button
                      key={h.doc_id}
                      onClick={() => {
                        const beforeEnd = h.valid_to
                          ? new Date(Date.parse(h.valid_to) - 86400000)
                              .toISOString()
                              .slice(0, 10)
                          : "";
                        change(h.valid_from || beforeEnd, h.doc_id);
                        modal.current?.close();
                      }}
                    >
                      {h.doc_name}
                      <small>
                        {h.valid_from || "Unknown start"} →{" "}
                        {h.valid_to || "Open end"}{" "}
                        {h.effective ? " · In effect" : ""}
                      </small>
                    </button>
                  ))}
              </section>
            ))}
          </>
        )}
      </dialog>
    </>
  );
}
