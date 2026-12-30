export type Doc = {
  series_id?: string;
  department_id?: string;
  valid_from?: string | null;
  valid_to?: string | null;
  effective?: boolean;
  doc_name: string;
  doc_id: string;
  total_pages: number;
};
export type Page = Doc & {
  evidence_date?: string;
  page_num: number;
  is_matched?: boolean;
  score?: number;
};
export async function request(path: string, options: RequestInit = {}) {
  const token = sessionStorage.getItem("token");
  const res = await fetch("/api/" + path, {
    ...options,
    headers: {
      ...(token ? { Authorization: "Bearer " + token } : {}),
      ...options.headers,
    },
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw Object.assign(
      new Error(
        typeof data.detail === "string"
          ? data.detail
          : "Request failed (" + res.status + "). Please try again.",
      ),
      { status: res.status },
    );
  }
  return res;
}
export function post(body: unknown) {
  return {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}
export async function* stream(
  query: string,
  doc_id: string,
  signal: AbortSignal,
  asOf: string,
  compare: string,
  mode: "fast" | "verified",
) {
  const response = await request("query/stream", {
    ...post({
      query,
      mode,
      compare_to: compare || null,
      as_of: asOf || null,
      doc_id: doc_id || null,
    }),
    signal,
  });
  const reader = response
    .body!.pipeThrough(new TextDecoderStream())
    .getReader();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) throw Error("Stream interrupted. Please retry.");
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop()!;
      for (const line of lines) {
        const event = JSON.parse(line);
        if (event.type === "error") throw Error(event.message);
        yield event;
        if (event.type === "done") return;
      }
    }
  } finally {
    await reader.cancel();
  }
}

// The provider and proxies can coalesce many words into one network chunk.
// Read independently of painting, limiting the remaining animation to ~1 second.
export function reveal(signal: AbortSignal, paint: (part: string) => void) {
  let buffer = "",
    timer: number | undefined;
  const instant = matchMedia("(prefers-reduced-motion: reduce)").matches;
  function tick() {
    timer = undefined;
    if (signal.aborted) return;
    const size = Math.max(5, Math.ceil(buffer.length / 10));
    const end = buffer.indexOf(" ", size - 1);
    const cut = end >= 0 && end < size + 18 ? end + 1 : size;
    paint(buffer.slice(0, cut));
    buffer = buffer.slice(cut);
    if (buffer) timer = window.setTimeout(tick, 32);
  }
  return {
    push(text: string) {
      if (signal.aborted) return;
      if (instant) {
        paint(text);
        return;
      }
      buffer += text;
      if (timer === undefined) tick();
    },
    async finish() {
      while (timer !== undefined && !signal.aborted)
        await new Promise((r) => setTimeout(r, 32));
    },
  };
}
