# Rewind

Find incidents in hours of CCTV, privately, on your own machine. Ask a question in plain words and
get the clip that answers it, or a clear "no match found".

- **Looks:** "a person with a pink umbrella"
- **Events:** "when did someone leave a bag?"
- **Order:** "who walked past after the bag was left?"

The Insights tab charts what happened in every recording, and when.

## Run it

You need Docker.

```bash
docker compose up -d --build
```

Open http://localhost:8000 and add a recording. The image is large (about 8 GB) because PyTorch brings its GPU libraries. The first run downloads the CLIP and YOLO weights
(about 650 MB). After that, nothing needs the internet and no footage leaves the machine.

Before and after questions use a small language model that also runs locally (2.5 GB). Without it,
they fall back to plain search:

```bash
docker compose --profile agent up -d
docker compose exec ollama ollama pull qwen3:4b-instruct
```

### For development

You need Python 3.12 or newer and Node 22.

```bash
docker compose up -d --wait db
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e "backend[dev]"

uvicorn rewind.api.app:app                             # terminal 1
python -m rewind.worker.main                           # terminal 2
cd frontend && npm install && npm run dev              # terminal 3, then open the link it prints
```

`rewind ingest`, `rewind search` and `rewind ask` do the same from the command line. Run the tests
with `cd backend && pytest`. They use a throwaway database, never your footage records.

## Results

Measured on 12 public clips (22 minutes) with 62 questions. The table is the
38 questions on the 8 test clips. An answer is right when the **first** result falls in a labelled range
(2 seconds of slack), or when it says "no match found" and nothing is there.

| Test questions | Random | Plain CLIP | CLIP with cut-off | Rewind |
| --- | --- | --- | --- | --- |
| Looks | 29% | 9 of 11 | 5 of 11 | 6 of 11 |
| Events | 12% | 7 of 11 | 4 of 11 | 7 of 11 |
| Before and after | 19% | 3 of 6 | 1 of 6 | 6 of 6 |
| Not in the footage |  | 0 of 10 | 4 of 10 | 5 of 10 |
| **All** |  | 19 of 38 | 14 of 38 | 24 of 38 |

What this says:

- **The gain is in order and in saying no.** The agent got all 6 before and after questions right. Two
  of those were partly luck: a false bag alarm happened close to the right time.
- **The bag detector found 9 of 11 bags left, with 6 false alarms,** checked by looking at every report
  on all 12 clips. Three false alarms came from the crowded station hall and two from a meeting room as
  its light changed.
- **Events did not beat CLIP on event questions here.** Both got 7 of 11. On the tuning clips they did. Events
  are still what the agent reads, and what lets it say that nothing happened.
- **The cut-off is too strict on new cameras.** It hid a right answer 5 times. The next step is more
  labelled cameras to tune it on, not adjusting it to these test clips.
- **Top 5:** plain CLIP has the right moment in its first 5 for 24 of 28 questions. Random scores 57%.

| Cost, on 4 CPU cores with no GPU | |
| --- | --- |
| Processing one hour of video | 18 minutes |
| of which tracking and events | 13 minutes |
| of which copies that browsers can play | 3 minutes |
| of which CLIP | 40 seconds, against 73 without skipping |
| Frames kept after skipping | 57% |
| First CLIP result right, all clips | 28 of 46 with skipping, 27 of 46 without |
| Video that YOLO slept through | 38% |
| One before or after question | 22 seconds |

Footage: the [ABODA](https://github.com/kevinlin311tw/aboda) abandoned-object dataset (11 clips) and
the pedestrian sample from OpenCV (1 clip). Neither is included here.

### Read these with care

- **The set is small.** One question more or less moves a score by several points. The 95% intervals
  are in [eval/report.json](eval/report.json).
- **Claude wrote the questions and marked the right times** by looking at the clips, before running
  any search. A person should check [eval/queries.jsonl](eval/queries.jsonl).
- **Settings were chosen on 4 tuning clips only.** Four of the 8 test clips were looked at once while
  the left-bag detector was being written.
- **Top 5 says little on short clips.** Five random times often hit something in a one-minute clip.
  That is why the first result and the random score are shown.
- **CLIP weights:** these runs used OpenCLIP's `ViT-B-32-quickgelu` trained on LAION-400M. The
  default in the code, `ViT-B-32` trained on LAION-2B, was not tested here.
- **A hosted AI model was not compared.** It needs a paid key.

### Measure it yourself

1. Add your videos.
2. Write your questions in `eval/queries.jsonl` before looking at any search results, or you will
   drift towards questions that already work.
3. Run `python eval/run_eval.py eval/queries.jsonl --split tune`. Use `--split test` only for the
   figures you report. Add `--agent` to include the agent.

| Field | Meaning |
| --- | --- |
| `video` | File name of an added video |
| `type` | `appearance`, `event` or `order` |
| `split` | `tune` for choosing settings, `test` for reporting |
| `ranges` | Start and end seconds of every correct moment. Empty if the footage has no answer |

## How it works

```text
upload -> file on disk + job in PostgreSQL
worker -> decode -> keep frames that changed -> CLIP vector per frame   -> frames table
                 -> YOLOv8 + ByteTrack while something moves -> tracks  -> events table
                 -> compare with the empty scene -> bags left and taken -> events table
question -> about an event?            -> events table
         -> about looks?               -> nearest CLIP vectors, or "no match found"
         -> about before, after, order -> local language model that reads both
```

| Folder | Job |
| --- | --- |
| `backend/rewind/api/` | Upload, video playback, search and zones over HTTP |
| `backend/rewind/worker/` | Job queue and background worker |
| `backend/rewind/video/` | Decoding, choosing frames, browser copies |
| `backend/rewind/vision/` | CLIP and YOLOv8 |
| `backend/rewind/events/` | Tracks, left objects, zones |
| `backend/rewind/search/` | Ranking, "no match found", questions about events |
| `backend/rewind/agent/` | Before and after questions |
| `backend/migrations/` | Database schema |
| `frontend/` | React interface |
| `eval/` | Labelled questions and scoring |

## Design choices

### Processing

**The database is also the job queue.** Workers claim a row with `FOR UPDATE SKIP LOCKED`, so two
workers never take the same job or wait for each other. The video and its job are saved in one
transaction, so neither can exist without the other. Redis with Celery would be one more service to
run and would lose that. It becomes worth it at thousands of jobs a second.

**A lease, so crashes heal.** A worker renews its claim every 2 seconds. If it dies, the claim runs out
after 60 seconds and another worker starts the job again. Three crashes on one video mark it as
failed, so a bad file cannot block the queue for ever.

**Results are replaced, never added to.** Each part is written in one transaction after deleting the old
rows, so running a job twice gives the same result as once.

**The upload is the raw request body.** It goes to disk in small pieces and is named by its SHA-256.
A 10 GB file needs no more memory than a small one, the same file twice is stored once, and a user's
file name can never choose where we write.

**Real timestamps, not frame number ÷ fps.** Recorders often vary their frame rate. A test video that
switches between 30 and 5 fps shows why: assuming 30 fps would place a 10-second scene in under 2
seconds.

### Skipping frames

**Compare with the last frame kept, not the previous frame.** Someone moving slowly changes little
from one frame to the next, and would never be noticed.

**Use the part of the picture that changed most, not the average.** A person far from the camera
changes under 1% of the picture. The average hides that.

**Keep one frame every 10 seconds anyway,** in case the comparison misses something. Each kept frame also
stores how long it stands for, so no part of the video goes missing.

**YOLO sleeps too.** It runs at 5 frames a second while something moves or a person is present, and for
2 seconds after.

### Search

**CLIP.** It was trained to place an image and its caption close together, so a question can be
compared with a frame directly, with no training on our footage.

**"No match found" uses a margin, not a score.** On one test clip, a wrong match for "bicycle" scored
0.21 while a right match for "red jacket" scored 0.15, so no single cut-off works. Rewind subtracts
how much the camera's usual view matches the same question. What is left is how much this moment
stands out.

**Events decide questions about events.** If the log has no "bag left", the answer is "no match
found", even if some frame looks like it. The closest frames are shown separately and are never
called an answer.

**Exact search, no index.** One hour is at most 3,600 vectors, which PostgreSQL compares in full. An
approximate index such as HNSW can miss the best frame, so it should wait until search is measured
to be slow.

### Events

**YOLOv8 finds people well here, and bags badly.** Seen from above, bags were often missed or called
something else, and some things people leave have no YOLO class at all. So a left object is found
another way: something new is in the picture, it stays still, and a person was beside it when it
appeared and then walked off. YOLO is only asked what to call it.

**Rules, not a trained event model.** There is no labelled data to train on, and a rule can be explained
to the person asking why it fired.

**Doors are drawn, not detected.** The usual YOLO classes have no "door". You draw the zone once per
camera. Tracks are stored, so a new zone also works on old footage without processing it again.

### Agent

**It reads records, not video.** The language model can list events, get the events just before or after
one, and look for pictures. That works with a 4B model on a normal processor.

**It must name its evidence.** An answer is refused unless it cites records that a lookup returned.
The times and clips on screen come from those records. The sentence is still the model's own, so
trust the clip over the words.

**"Before" and "after" are worked out in code.** At first the model was given time filters and had to
fill in the seconds. It chose the wrong range or never finished. One lookup that returns the closest
events fixed that.

**It runs only when order matters.** Everything else is answered by search in well under a second.

## Known limits

- **Track numbers are not identities.** Someone who leaves and returns gets a new number.
- **Left objects are missed** in crowds, at the edge of the picture, when they look like the floor, or
  just after the lighting changes.
- **Small or distant things are easily missed,** because CLIP sees each frame shrunk to 224 pixels.
- **There is no login.** It listens on localhost only. Do not put it on a network as it is.

## Privacy and licence

Use footage recorded with consent, or a dataset whose terms allow it. Videos, thumbnails and
evaluation runs are ignored by git. Rewind does not recognise faces.

The code is under the [AGPL-3.0](LICENSE), because YOLOv8 from Ultralytics is. If you let others use a
changed version over a network, you must offer them its source code.
