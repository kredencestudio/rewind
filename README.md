# Rewind

Find incidents in hours of CCTV, privately, on your own machine. Ask a question in plain words and
get the times that match.

**Status: stage 1 of 6, the baseline.** It samples one frame per second, embeds each frame with
CLIP, and returns the 5 best separate moments. It runs from the command line. Upload, object
tracking, the agent and the web interface come in later stages.

## Run it

You need Docker and Python 3.12 or newer.

```bash
docker compose up -d --wait              # PostgreSQL with pgvector, on localhost only
python -m venv .venv
source .venv/bin/activate                # Windows: .venv\Scripts\activate
pip install -e "backend[dev]"

rewind ingest entrance.mp4 --camera "front entrance" --started-at 2026-12-29T14:00
rewind search "a person in a red jacket"
```

The first run downloads the CLIP weights (about 600 MB). After that, nothing needs the internet and
no footage leaves the machine. Each result shows the time in the video, the clock time if you gave
`--started-at`, and the path of a thumbnail.

Run the tests with `cd backend && pytest`. They use a throwaway database, never your footage records.

## Measure it

1. Ingest your test videos.
2. Copy `eval/queries.example.jsonl` to `eval/queries.jsonl` and write your own questions. Do this
   before looking at any search results, or you will drift towards questions that already work.
3. Run `python eval/run_eval.py eval/queries.jsonl --split tune`. Use `--split test` only for the
   figures you report.

| Field | Meaning |
| --- | --- |
| `video` | File name of an ingested video |
| `type` | `appearance`, `event` or `order` |
| `split` | `tune` for choosing settings, `test` for reporting |
| `ranges` | Start and end seconds of every correct moment. Empty if the footage has no answer |

A question is a hit when one of the 5 returned times falls inside a labelled range, allowing 2
seconds either side. Each run saves its result in `eval/results/`, with these figures beside it:

- **95% interval:** the range of true accuracies the score is consistent with. It is wide for small
  question sets.
- **Unmerged:** the score if neighbouring frames were left in the top 5.
- **Chance:** the score of 5 random times. On short videos this is high, so compare against it.

### Results

None yet. They need labelled CCTV footage.

## How it works

```text
ingest   video -> decode -> keep 1 frame a second -> CLIP image vector -> PostgreSQL
search   question -> CLIP text vector -> nearest frames -> drop neighbours -> top 5 moments
```

| File | Job |
| --- | --- |
| `backend/rewind/video/decode.py` | Frames with their real timestamps |
| `backend/rewind/video/sampling.py` | Which frames to keep |
| `backend/rewind/vision/embedder.py` | Images and text to vectors |
| `backend/rewind/pipeline.py` | Runs ingest from start to finish |
| `backend/rewind/search/frames.py` | Ranking and merging |
| `backend/migrations/` | Database schema |
| `eval/run_eval.py` | Accuracy and processing time |

## Design choices

**One frame per second.** Most things worth finding last longer than a second. It cuts 25 fps footage
to 4% of its frames, and it is simple enough to be a fair baseline for smarter sampling.

**Real timestamps, not frame number ÷ fps.** Recorders often vary their frame rate. A test video
that switches between 30 and 5 fps shows why: assuming 30 fps would place a 10-second scene in under
2 seconds.

**CLIP.** It was trained to place an image and its caption close together, so a question can be
compared with a frame directly, with no training on our footage.

**Exact search first.** There is no approximate index (HNSW). One hour of video is 3,600 vectors,
which PostgreSQL compares in full. Exact search never misses the closest frame, so a wrong answer is
CLIP's fault and not the index's. An index is worth adding when measured search time gets too slow.

**Merging neighbours.** Frames a second apart look alike, so one scene could fill all 5 places. Any
frame less than 5 seconds from a better one is dropped. Each frame is compared with the kept peaks,
not with its neighbour, because chaining neighbours could join a whole video into one moment.

**One transaction per ingest.** If ingest fails halfway, the video keeps its previous frames. Running
it twice replaces frames and never duplicates them.

**The model name is stored with each vector.** Vectors from two CLIP models cannot be compared, so
search only looks at vectors from the current model.

## Known limits

- **One frame has no before or after.** CLIP can find a bag near a door, but not someone leaving it
  there. Stage 4 adds tracking and events for this.
- **It always returns 5 moments,** even when nothing matches. Scores are only good for ranking. The
  "no match found" cut-off is in stage 3.
- **Small or distant objects are easily missed,** because CLIP sees each frame shrunk to 224 pixels.

## Privacy

Use footage recorded with consent, or a dataset whose licence allows it. Videos, thumbnails and
evaluation results are ignored by git. Rewind does not identify faces.
