# BitLens X thread

Attach [the 29-second video](media/BitLens-X-1080p.mp4) to post 1 and [the BitLens architecture diagram](../Bitlens.png) to post 2. Replace @USERNAME in post 6 with the recipient’s X handle.

## 1 · The problem

Most PDF chatbots can read text.

But what happens when the answer is buried in a chart, a complex table or a tiny footnote?

I built BitLens to search financial reports as images.

No OCR. No text chunking. Clickable source pages.

Demo ↓

## 2 · The architecture

How does BitLens find the right page?

ColQwen2.5 encodes each PDF page as visual patches. Qdrant ranks pages by how well those patches match the question. BitLens fetches the strongest matches and nearby pages for Gemini to read.

BitLens architecture ↓

## 3 · The paper

The paper behind this approach is “ColPali: Efficient Document Retrieval with Vision Language Models” by Manuel Faysse et al. (ICLR 2025).

I used its late-interaction approach with ColQwen2.5 in BitLens.

https://arxiv.org/abs/2407.01449

## 4 · The experiment

How much ranking quality would I lose by compressing the page vectors?

I compared FP32 with 1-bit indexing and full-precision rescoring on FinanceBench, ViDoRe TAT-DQA and ViDoRe v3 Finance.

The largest drop in NDCG@5 was 0.0006.

## 5 · Try it

Tesla’s operating margin went from 1.4% to 2.6%. Want to check the numbers?

Open the guided demo, pick the margin question and click the citation to see page 4. No sign-in needed.

https://bitlens.onrender.com/#demo

https://github.com/Balajinelakurthi07/Bitlens

## 6 · Thanks

A special thanks to @USERNAME for giving me access to Codex!

I’d already built the retrieval pipeline. Codex helped me turn it into an interface where you can watch the answer stream in and check the source page alongside it.

Really appreciate the support 🙌

## Recording notes

The video shows a signed-in query with the search wait shortened. The intro, pointer, close-ups, orange column outlines and soundtrack were added in editing. The browser-only guest demo uses prewritten answers.
