# ChronoTrace

A buyer returns an item. Can a reviewer tell whether it matches the item packed by the seller? ChronoTrace compares two videos and produces an evidence card, a JSON report and a reason for each decision.

**Validation scope** · The offline demo uses generated clips and simulated tracks. Real footage and the live model integration still need evaluation.

## Try the three cases

Use Python 3.12 from the repository root.

```sh
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m chronotrace bench --synthetic
python -m chronotrace serve
```

Open `http://127.0.0.1:8000`. Select the genuine return, item swap and seller-at-fault cases. Compare the evidence frames with each reason. These precomputed cases work without model credentials.

## From frames to evidence

1. The [pipeline](chronotrace/pipeline.py) reads a packing clip and a return clip. Tracking and QR observations establish when the item was visible and which identifiers were observed.
2. The [decision rules](chronotrace/verdict.py) first check the packing evidence. When it is sufficient, they compare identity and condition. Missing QR codes and inconclusive visual evidence can lead to `NEEDS_REVIEW`.
3. The [report writer](chronotrace/evidence.py) saves the reasoning, selected frames and file hashes. A hash can identify a file change after capture. It cannot establish that the original scene was authentic.

Python and OpenCV handle video processing. FastAPI serves the [review interface](chronotrace/web/app.py). The [test suite](tests/) exercises parsing, tracking interruptions, verdict branches and web responses.

## API and live inputs

Open `/docs` on the local server. `GET /api/cases` lists saved cases, `GET /api/cases/{case_id}` opens one and `GET /api/status` reports availability. `POST /api/verify` is the live processing path and may incur provider charges.

For live processing, review [the configuration](chronotrace/config.py) and supply provider credentials privately. Use only footage you have permission to process. Follow the [clip manifest guide](data/clips/README.md) to prepare labeled pairs. Keep the camera fixed, keep the box in view and show the QR code clearly in both videos.

## What the benchmark measures

The synthetic benchmark supplies ground-truth tracks to a mock tracker. It checks how the pipeline interprets evidence. It cannot estimate real-world detection accuracy. The next evaluation should include real pairs with occlusion, lighting changes and unreadable codes, reporting false swap flags and the fraction sent for manual review.
