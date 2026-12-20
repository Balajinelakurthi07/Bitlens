# BitLens launch

Attach [the actual guided demo recording](media/bitlens-launch.mp4). The first frame also works as a [cover image](media/home.png).

## X post

Text extraction can keep every number and still lose which bar it belongs to.

I built BitLens to search financial reports as images. Ask about a chart, then open the source page to check the answer.

Guided demo below 👇

https://github.com/Balajinelakurthi07/Bitlens

## Follow-up

BitLens uses ColQwen2.5 for visual retrieval and Qdrant for MaxSim search. I compared FP32 with binary indexing plus rescoring on three datasets. The largest NDCG@5 change was 0.0006.

https://github.com/Balajinelakurthi07/Bitlens/blob/main/benchmarks/BENCHMARK_REPORT.md

## Before publishing

- Push the reviewed changes and confirm the repository and media are visible while signed out.
- If sharing a deployment, open it in a fresh browser, run the guest example and verify that private reports stay hidden. Link directly to the deployed /#demo.
- Use a non-sensitive PDF to validate live upload, generation, citations, and evaluation with the intended providers. The video shows the guided sample only.
