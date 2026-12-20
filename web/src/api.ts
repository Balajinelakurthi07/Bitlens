export type Doc = { doc_name: string; doc_id: string; total_pages: number };
export type Page = Doc & {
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
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : "Request failed (" + res.status + "). Please try again.",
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
) {
  const response = await request("query/stream", {
    ...post({ query, doc_id: doc_id || null }),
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
