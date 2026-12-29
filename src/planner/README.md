# Planner: one sentence to a whole assembly

![A road bike, planned and built on the website](assets/planner_bike.gif)

An open language model (Qwen3.5-4B, in the visitor's browser) breaks an object into parts, decides where they
meet, makes each part and reviews the result. The C++ engine checks every step, does the arithmetic the model is
bad at, and sends what is wrong back. No server, no API key. The GIF replays recorded model answers on the real
page; every C++ step in it runs live.

## Design

```
 "A road bike"
      │
 1 BREAK DOWN      LLM   parts: kind, colour, size, rough place and height
      │            C++   do the sizes agree with each other? (height, ground, wheels, flat parts)   ─┐
 2 KEY POINTS      LLM   side-view points where parts meet, and which parts join there               │ feedback,
      │            C++   all parts connected? wheels apart? stands without tipping? near its place?  ├ then the
 3 PARTS           LLM   one spec per part, from a brief with its points, distances and neighbours   │ model
      │            C++   builds it: gaps, collisions, planned size, unsupported tubes                │ tries again
 4 ASSEMBLE        C++   everything together; each problem goes to the part that causes it          ─┘
      │
 5 REVIEW          LLM   reads the measured sizes, may ask for changes
                   C++   keeps a change only if the measured result does not get worse
```

| Decision | Why |
|---|---|
| Key points **and** joins, not joins alone | Two parts that share a point fit by construction, and a gap can be measured. |
| Eight general building blocks (tubes, bent bar, wheel, disc, belt, block, turned, ball) | Nothing is specific to bikes; the prompt examples are a hand truck and a garden bench. |
| The model says *single* or *pair*, C++ computes the left/right spacing | Asked for the spacing itself, the model copied numbers from the example. |
| Positions in words ("front, 350 mm high"), turned into x, y by C++ | Asked for x ranges, the model started nearly every part at 0. |
| Names in the JSON schema are limited to this plan's parts and points | The model cannot refer to something that does not exist. |
| Failed key points: one repair, then fresh samples | A repair tends to repeat its mistake; the checker picks the best attempt. |

**Memory.** One model on the GPU at a time (about 3.9 GB, freed after 3 idle minutes or on request). Each call is
independent and short, so the longest context in the tests was about 2,200 of 4,096 tokens. The bike's mesh takes 13 MB.

## Results

Measured with `evaluate.py` on simulated 4-bit weights in llama.cpp. *Clean* means no open joint and no collision.
*Looks right* is a judgement by eye from the renders, not a benchmark.

| Objects | Clean | Looks right |
|---|---|---|
| Bikes, 8 phrasings ("A bicycle", "A racing bike", ...) | 6 of 8 | 8 of 8 recognisable |
| 10 objects used while writing the prompts | 5 of 10 | about 3: bike, table, stroller frame |
| 6 objects never used before (tricycle, bar stool, bunk bed, garden cart, bookshelf, park swing) | 6 of 6 | about 2: garden cart, swing |

![Eight phrasings of "a bike"](assets/bikes.png)

What this shows:

- **Fitting together is not the same as looking right.** The engine measures gaps, collisions and sizes. A bookshelf
  with one shelf passes all of them. A vision model as a second judge is the obvious next step.
- **Bikes work best**, and they were also the object used most while developing. Lamps, fans, telescopes and chairs often fail.
- **The review step rarely helps.** The 4B model mostly repeats the planned sizes, and most of its requests are skipped or rejected.
- Results vary a little between runs of the same prompt. The recorded bike is a typical good run, not a guaranteed one.
- Qwen3-4B, used by the part demo, cannot do step 2: it put both wheels at one point. That is why the planner has its own model.
- Not measured: speed on a visitor's GPU through WebGPU. The page was tested in Chrome with the same model behind a local server.

## Run it

```bash
uv pip install --python sdf_venv/bin/python ./src/geometry_engine      # the C++ engine
llama-server -m <Qwen3.5-4B Q4 GGUF> --port 8123 --jinja --reasoning-budget 0
python src/planner/planner.py "A road bike" --out bike.json            # one object
python src/planner/evaluate.py --out results/planner                   # the test objects and a contact sheet
```

| File | |
|---|---|
| `prompts.json` | prompts, examples and schemas, shared by Python and the website |
| `planner.py`, `evaluate.py` | the pipeline and its evaluation in Python |
| `recorded.json` | a real run, replayed on the website for visitors without WebGPU |
| `../geometry_engine/src/plan.cpp` | checks, briefs, spacing, meshes (tests: `tests/test_plan.cpp`) |
| `../../website/src/scripts/planner/pipeline.ts` | the same pipeline in the browser; page: `components/Planner.astro` |
