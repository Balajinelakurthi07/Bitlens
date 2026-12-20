# BitLens launch

Attach [the 29-second video](media/BitLens-X-1080p.mp4) directly to the post. [Cover image](media/BitLens-cover.jpg) · [Short guided demo](media/bitlens-launch.mp4)

## X post

33 pages. One question.

How did Tesla’s operating margin change from Q2 to Q3?

I built BitLens to search PDFs visually. It found the table on page 4, streamed the answer and let me check both numbers in the original report.

https://github.com/Balajinelakurthi07/Bitlens

## First reply

I used ColQwen2.5 to encode page images, Qdrant for MaxSim retrieval and Gemini to read the matches.

I also compared FP32 with 1-bit indexing plus rescoring. Across three datasets, the largest change in NDCG@5 was 0.0006.

https://github.com/Balajinelakurthi07/Bitlens/blob/main/benchmarks/BENCHMARK_REPORT.md

## Recording notes

The video shows a real signed-in query. The search wait is shortened for pacing. The intro, pointer, close-ups, orange column outlines and soundtrack are editorial additions. The browser-only guest demo uses prewritten answers.

Before posting, check the GitHub link while signed out and make sure the code you want people to evaluate is on the linked branch. Only add a hosted demo URL once it works outside your machine.
