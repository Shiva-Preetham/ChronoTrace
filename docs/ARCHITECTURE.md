# ChronoTrace: architecture and plan

The full blueprint of what ChronoTrace is, how each part works, what is proven so far, and
the plan to the submission deadline (Nov 4, 2026, 9:00 PM ET = Nov 5, 7:30 AM IST).

---

## 1. What it does

**Question:** did the item that came back match the item that left?

| | |
|---|---|
| **Input** | Seller's packing video, buyer's return-unboxing video, order id, item noun phrase |
| **Output** | Verdict, the named checks behind it with timestamps, QR codes read, visual differences, SHA-256 of both files, `report.json`, `evidence_card.png`, best crops |
| **Users** | Indian marketplace sellers disputing a return; whoever reviews the claim |
| **Track / theme** | Indie developer / Build for Your World |

Three demo scenarios it must get right:

1. **Genuine return**: same unit back → `GENUINE_RETURN`
2. **Swap fraud**: different unit (different QR, visible mark) → `SWAP_DETECTED`
3. **Seller at fault**: box taped without the item → `PACKING_NOT_PROVEN` (shows the tool is neutral)

### Design principles

1. **Models gather evidence; fixed rules decide.** No model output is ever the verdict or a
   "confidence %". Every verdict traces to named checks.
2. **Seller's evidence is checked first.** If the packing video doesn't prove packing, the
   verdict says so, whatever the return shows.
3. **Real frames only.** The evidence card and crops come from the actual videos. No
   generative imagery.
4. **Every API call is cached** by file hash and prompt: reproducible demos, no double billing.
5. **Edit detection only asks for review.** It catches hard cuts, not deepfakes.
6. **No invented numbers.** Accuracy is reported only from `bench` on real labelled clips.

---

## 2. System context

```mermaid
flowchart LR
  Seller([Seller]) -- packing video --> CT
  Buyer([Buyer]) -- return-unboxing video --> CT
  CT[ChronoTrace<br/>CLI / web demo] -- report.json<br/>evidence card --> Seller
  CT <-- "SAM 3.1<br/>Muse Spark<br/>Muse Voice Transcribe" --> META[(Meta Model API<br/>api.meta.ai/v1)]
  CT <--> CACHE[(cache/<br/>per file hash + prompt)]
  Seller -. attaches to claim .-> Platform([Marketplace / OMS<br/>EasyEcom, Unicommerce])
```

---

## 3. Pipeline

```mermaid
flowchart TB
  subgraph IN[Inputs]
    P[Packing video]
    R[Return video]
    O[Order id + item prompt]
  end
  P & R --> VID["video.py<br/>apply rotation flag,<br/>sequential frame reads"]
  VID --> SAM["sam.py: SAM 3.1<br/>3 prompts x 2 videos =<br/>6 cached requests"]
  SAM --> TR["tracks.py<br/>Det / Track per frame"]
  TR --> EV["events.py<br/>inserted, sealed,<br/>seal on arrival, removed<br/>+ named Checks"]
  TR --> KF["identity.py<br/>sharpest, unoccluded<br/>item crops"]
  KF --> QR["OpenCV QR decode<br/>(deterministic identity)"]
  KF --> SP["Muse Spark<br/>strict JSON comparison"]
  P --> AU["voice.py<br/>ffmpeg to 16 kHz WAV"] --> VT["Muse Voice Transcribe<br/>order id normaliser"]
  P & R --> IN2["integrity.py<br/>hard cuts, box gaps,<br/>SHA-256"]
  EV & QR & SP & VT & IN2 --> VD{"verdict.py<br/>deterministic rules"}
  VD --> EVD["evidence.py<br/>report.json, evidence_card.png,<br/>crops"]
  EVD --> CLI[CLI output]
  EVD --> WEB[Web demo]
  EVD --> BEN[bench scoring]
```

### Sequence of one `verify` run

```mermaid
sequenceDiagram
  participant U as User
  participant PL as pipeline.run
  participant C as CachedSam
  participant API as Meta Model API
  participant V as verdict.decide
  U->>PL: packing.mp4, return.mp4, order, item
  loop 2 videos x 3 prompts (box, item, tape)
    PL->>C: track(video, prompt)
    alt cached
      C-->>PL: saved deltas
    else not cached
      C->>C: budget check (stop before $10)
      C->>API: upload once, stream sam-3.1
      API-->>C: one line per frame
      C->>C: write cache only on success
      C-->>PL: deltas
    end
  end
  PL->>PL: events, integrity warnings
  PL->>API: transcribe packing audio (cached)
  PL->>PL: keyframes, QR decode
  PL->>API: Muse Spark on best crops (cached)
  PL->>V: findings + QR + Spark
  V-->>PL: Verdict(status, reasons, review notes)
  PL-->>U: report.json, evidence_card.png
```

---

## 4. Module map

| Module | Responsibility | Key facts |
|---|---|---|
| `config.py` | All prompts, thresholds, prices, budget, `.env` loader | Only place to tune |
| `api.py` | Client, retries, plain error messages, budget, Spark model pick | 5 tries, 2 s doubling backoff on 429/5xx/network; $10 per process |
| `video.py` | Frame reading, rotation | Turns OpenCV auto-rotate off and applies the flag itself |
| `sam.py` | SAM upload + streaming, wire-format parser, cache | Failed calls never cached; `--refresh-prompt` per prompt |
| `tracks.py` | `Det` / `Track` model, overlap geometry | `main_object()` picks the id seen on most frames |
| `events.py` | Packing and return event rules → `Check`s | Insertion = last seen inside, never outside again |
| `identity.py` | Keyframes, QR decode, `SparkComparator` | Strict JSON schema; falls back to newest `muse-spark-*` on 404 |
| `voice.py` | Audio extract, transcription, spoken-id normaliser | ENDPOINTING mode for turn timestamps; mismatch = review note |
| `integrity.py` | Hard-cut detection, box visibility gaps, SHA-256 | Warnings only |
| `verdict.py` | `decide()` → `Verdict` | The only place a verdict is made |
| `evidence.py` | `report.json`, evidence card, crops | Built from real frames with OpenCV |
| `pipeline.py` | Wires everything for one case | |
| `bench.py` | Runs a manifest, writes `results.csv` + `summary.md` | `--synthetic` runs offline |
| `synthetic.py` | Generated clips + mock SAM | Mock is not billed ($0) |
| `web/app.py` | FastAPI endpoints | Preloaded cases need no key |
| `web/demo.py` | Packages cases for the page, H.264 re-encode | `prepare-demo --real` uses bench output, no API calls |
| `web/static/index.html` | The single page | Plain HTML/CSS/JS, no build step |
| `__main__.py` | CLI: `check`, `verify`, `bench`, `serve`, `prepare-demo` | |

---

## 5. How each decision is made

### 5.1 Tracking (SAM 3.1)

- One concept per request: `"cardboard box"`, the item phrase (e.g. `"earbuds case"`),
  `"packing tape"`. Lists return zero matches, so never combine.
- Output is one line per frame with boxes (and masks, currently unused). Frames with nothing
  visible are skipped, so gaps in frame numbers are normal.
- SAM object ids are **not reliable across occlusion**, which is exactly what happens when
  an item goes into a box. So the rules never follow an id through the box.

### 5.2 Packing video events

| Check | Rule | Threshold (`config.py`) |
|---|---|---|
| `box_detected` | Container track exists (main object) | |
| `item_inserted` | After the item's last sighting **outside** the box, it is seen **inside** for long enough, or it vanishes while inside and the box stays visible | inside = 60% of item box within container; 0.4 s minimum |
| `box_sealed` | Tape overlaps the box for long enough | 50% of tape on box; 0.4 s; gaps up to 0.25 s tolerated |
| `inserted_before_sealed` | Insertion time < seal time | |
| `not_removed_after_seal` | Item never seen outside the box after sealing | |
| `order_id_spoken` | Order id said aloud matches `--order` | review note only |

A hand hiding the box briefly is tolerated: the nearest box within 0.5 s is used.

### 5.3 Return video events

| Check | Rule | Threshold |
|---|---|---|
| `seal_on_arrival` | Tape seen on the box in the first seconds | within 1.5 s, at least 0.3 s of frames |
| `item_from_box` | Item first seen inside the box, then outside | inside = 60% overlap |

### 5.4 Identity

1. **Keyframes:** frames where the item is at least 70% of its largest observed size (not
   hidden by a hand), ranked by Laplacian sharpness on a fixed 384 px crop. Packing:
   before insertion. Return: after the item is first seen in the box.
2. **QR:** OpenCV `QRCodeDetector` on each crop at 1x and 2x. Deterministic.
3. **Muse Spark:** the 3 best crops from each side, strict JSON:
   `same_unit` (yes/no/uncertain), `visible_differences`, conditions, `new_damage_on_return`,
   `explanation`. Told to say "uncertain" rather than guess.

### 5.5 Verdict rules (`verdict.py`)

```mermaid
flowchart TB
  A{Packing check failed?<br/>item_inserted /<br/>inserted_before_sealed /<br/>not_removed_after_seal} -- yes --> PNP[PACKING_NOT_PROVEN]
  A -- no --> B{QR read on<br/>both sides?}
  B -- yes --> C{Any code<br/>in common?}
  C -- no --> SD[SWAP_DETECTED]
  C -- yes --> D{Spark: new damage?}
  D -- yes --> RWD[RETURNED_WITH_DAMAGE]
  D -- no --> GR[GENUINE_RETURN]
  B -- "shipped only" --> E{Spark: same_unit = no?}
  E -- yes --> SL[SWAP_LIKELY]
  E -- no --> NR[NEEDS_REVIEW]
  B -- "neither / returned only" --> F{Spark same_unit}
  F -- no --> SL2[SWAP_LIKELY]
  F -- "yes + damage" --> RWD2[RETURNED_WITH_DAMAGE]
  F -- "yes, uncertain,<br/>or not run" --> NR2[NEEDS_REVIEW]
```

Always added as **review notes** (never change the verdict): box not sealed, seal missing on
arrival, item not seen coming out of the box, spoken order id mismatch, possible edits, box
not visible for a stretch, and "QR matches but Spark saw differences".

### 5.6 Integrity and evidence

- **Hard cuts:** HSV histogram correlation between consecutive frames below 0.5 → "possible
  edit, needs review".
- **Box gaps:** box missing for more than 0.5 s mid-clip → "needs review".
- **SHA-256** of both original files go in the report.
- **`report.json`**: status, headline, reasons, review notes, per-video events / checks /
  warnings with frame and seconds, QR codes, Spark output (with model id), keyframe
  frames, hashes, video info (fps, duration, size, rotation), crop files, estimated cost.

---

## 6. Reliability layer

| Concern | Handling |
|---|---|
| Re-billing / non-reproducible SAM output | Cache per (file SHA-256, prompt); Spark per file pair; transcripts per file |
| Rate limits, 5xx, network | Retry 5 times with 2, 4, 8, 16 s waits |
| 400 / 401 / 404 | Not retried; plain message saying what to do |
| Mid-stream failure | Error event raises; nothing partial is cached |
| Expired uploaded file | On 404, re-upload once |
| Spark model missing | Fallback to newest `muse-spark-*` the key lists |
| Overspend | Refuse the next call if estimated spend would pass $10 |
| Phone rotation flags | Applied explicitly; crops fall back to SAM's aspect if no flag |
| Demo-day network failure | Preloaded cases served from saved reports, no API call |

---

## 7. Web demo

```mermaid
flowchart LR
  B[Browser<br/>index.html] -- GET /api/cases --> APP[FastAPI app.py]
  B -- "GET /api/cases/{id}" --> APP
  B -- POST /api/verify --> APP
  APP --> DEMO[(web/demo/<br/>synthetic/ or real/)]
  APP --> RUN[pipeline.run<br/>needs MODEL_API_KEY]
  RUN --> UP[(out/web/&lt;job&gt;/)]
  B -- /demo/... /uploads/... --> FILES[videos, cards, crops]
```

| Endpoint | Purpose |
|---|---|
| `GET /api/cases` | Real cases if packaged, otherwise the 3 synthetic ones |
| `GET /api/cases/{id}` | Report + URLs of videos, card, crops |
| `GET /api/status` | Whether a key is set (to enable uploads) |
| `POST /api/verify` | Two videos + order + item → full run; 503 if no key |

Page, top to bottom: scenario buttons + upload; verdict banner; two players with clickable
timelines (events, warnings, failed checks); identity panel (crops, QR, Spark or "not run");
checks list with jump-to-time; review notes; hashes and downloads.

---

## 8. Testing and measurement

| Layer | What | Where |
|---|---|---|
| Unit | Wire parser, every verdict branch, normaliser, model pick, `.env` | `tests/` |
| Reliability | Retries, no caching on failure, per-prompt refresh, budget, stream errors | `test_api.py` |
| Video | Real ffmpeg-flagged rotated clip; crop fallback | `test_api.py` |
| End to end | 3 scenarios on generated clips with mock SAM | `test_pipeline.py` |
| Bench | Manifest parsing, `--synthetic` 3 of 3 at $0 | `test_bench.py` |
| Web | Cases load with no key; 503 upload without key | `test_web.py` |
| Visual | Playwright screenshots at 1280 px and 390 px | `tools/screenshots.py` |
| **Real accuracy** | `bench` on real labelled clips | **not yet measured** |

---

## 9. Cost model

SAM: $0.20 per 1,000 frames, minimum 50 frames per request. A 15 s clip at 30 fps is 450
frames.

| Item | Per case (two 15 s clips) |
|---|---|
| SAM: 450 frames x 3 prompts x 2 videos | about $0.54 |
| Muse Spark: 6 crops | a few cents at most (budget guard uses its own rough token estimate) |
| Voice Transcribe: 15 s of audio at $0.18/hour | under $0.001 |
| **Total** | **about $0.55**, paid once thanks to the cache |

Eight real cases is roughly $4.50 of the $150 credit. Use `--refresh-prompt` only for the
prompt you're retuning.

---

## 10. Status

| Area | Built | Verified offline | Verified live |
|---|---|---|---|
| SAM tracking + cache + retries | Yes | Yes (mock, fake stream) | **No** |
| Event rules + verdict | Yes | Yes (synthetic, jitter, drops) | **No real footage** |
| QR identity | Yes | Yes (generated QR) | **No real footage** |
| Muse Spark comparison | Yes | Fallback + schema only | **No** |
| Spoken order id | Yes | Yes (normaliser, caching) | **No** |
| Rotation handling | Yes | Yes (real flagged clip) | Phone clip pending |
| Bench | Yes | Yes (synthetic) | Needs clips |
| Web demo | Yes | Yes (browser + Playwright) | Upload path needs key |
| Submission docs | Yes | Matches public rules | Official Rules need your login |

---

## 11. Plan to the deadline

| When (IST) | Who | Step | Done when |
|---|---|---|---|
| Oct 31 – Nov 1 | You | Set `MODEL_API_KEY`, run `python -m chronotrace check`, print QR stickers | Models listed |
| Nov 1 | You | Film **one** test pair (genuine) per `data/clips/README.md` | Two files in `data/clips/` |
| Nov 1 | Claude | `tools/sam_test.py` on the pair; fix anything the live API does differently from the docs; check frame timing | Tracks look right in the overlay |
| Nov 1 – 2 | Claude | Tune `config.py` on the pair; record each change in `PROGRESS.md` | Correct verdict on the pair |
| Nov 2 | You | Film the rest: 2+ per scenario; fill `manifest.csv` | Manifest complete |
| Nov 2 – 3 | Claude | `bench`; fix misses by tuning only; `prepare-demo --real`; screenshots; fill README Results from `summary.md` | Real numbers in README |
| Nov 3 | You | Read Official Rules (4 points); record the 2-minute video (`docs/DEMO_SCRIPT.md`) | Video recorded |
| Nov 4 | Both | Buffer only: final fresh-install check, submit (`docs/SUBMISSION.md`) | Submitted by Nov 4 night IST |
| **Nov 5, 7:30 AM IST** | | **Hard deadline** (Nov 4, 9:00 PM ET) | |

**Cut order if time runs short:** spoken order id first (it never changes verdicts), then
Spark (QR still decides), then the upload form (preloaded cases still demo).

---

## 12. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Live API differs from docs (event names, fields) | Runs fail | Test pair first; adapt code to what's observed; record it |
| SAM noisier on real footage | Wrong events | Filming guide (top-down, contrasting tape); tune thresholds; simpler prompts like `"box"` |
| Variable frame rate on phones | Times or crops drift | Check SAM frame count vs OpenCV on the first clip; fix mapping if needed |
| QR unreadable on real crops | Falls back to Spark: `SWAP_LIKELY` / `NEEDS_REVIEW` instead of a firm verdict | 3–4 cm matte stickers, hold still 1 s |
| Network down during judging | Demo breaks | Preloaded cases need no API |
| Overspend | Credits gone | Cache + $10 per-process stop |
| Rules conflict (prior code, tools, format) | Disqualification | Read Official Rules from the dashboard |

---

## 13. Repository layout

```
chronotrace/
  __main__.py      CLI: check | verify | bench | serve | prepare-demo
  config.py        prompts, thresholds, prices, budget
  api.py           client, retries, errors, budget, Spark model pick
  video.py         frames + rotation
  sam.py           SAM 3.1 client, parser, cache
  tracks.py        Det / Track model
  events.py        packing / return events -> Checks
  identity.py      keyframes, QR, Muse Spark
  voice.py         audio, transcription, spoken order id
  integrity.py     cuts, box gaps, SHA-256
  verdict.py       deterministic decide()
  evidence.py      report.json, evidence card, crops
  pipeline.py      one case end to end
  bench.py         manifest runner + scoring
  synthetic.py     generated clips + mock SAM
  web/
    app.py         FastAPI
    demo.py        demo case packaging, H.264 re-encode
    static/index.html
    demo/synthetic/{genuine,swap,fault}/   preloaded cases (shipped)
data/clips/        your real clips (videos gitignored), manifest.csv, README.md
docs/              ARCHITECTURE.md, DEMO_SCRIPT.md, SUBMISSION.md, screenshots/
tests/             42 offline tests
tools/             sam_test.py (first contact), screenshots.py (Playwright)
```
