"""Plan first, then build: an LLM turns "a road bike" into parts, key points and part specs, and the
C++ engine (vibecad::plan) checks every step. Same prompts and same steps as the website, which runs
them in the browser (website/src/scripts/planner/pipeline.ts).

    python src/planner/planner.py "A road bike" --server http://127.0.0.1:8123 --out bike.json

--server is any OpenAI-compatible server that supports JSON schemas (llama.cpp's llama-server).
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

import vibecad_geom as vg

PROMPTS = json.loads((Path(__file__).parent / "prompts.json").read_text())
BREAKDOWNS, SKELETONS, RETRIES, ROUNDS = 3, 5, 2, 2


def fill(schema, **lists):
    """Replaces "$POINTS", "$IDS", ... in a schema with the names that exist in this plan."""
    if isinstance(schema, str) and schema.startswith("$"):
        return lists[schema[1:]]
    if isinstance(schema, dict):
        return {k: fill(v, **lists) for k, v in schema.items()}
    if isinstance(schema, list):
        return [fill(v, **lists) for v in schema]
    return schema


def server(url):
    def complete(messages, schema, max_tokens, temperature=0):
        body = {"messages": messages, "temperature": temperature, "seed": 1, "max_tokens": max_tokens,
                "response_format": {"type": "json_schema", "json_schema": {"schema": schema}},
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            answer = json.load(r)
        return answer["choices"][0]["message"]["content"], answer["usage"]
    return complete


def chat(system, examples, request, extra=()):
    shots = [m for ask, answer in examples for m in ({"role": "user", "content": ask}, {"role": "assistant", "content": json.dumps(answer, separators=(",", ":"))})]
    return [{"role": "system", "content": system}, *shots, {"role": "user", "content": request}, *extra]


def plan_text(b):
    return vg.plan_text(json.dumps(b))


class Planner:
    def __init__(self, complete, log=print):
        self.complete, self.log, self.trace, self.max_context = complete, log, [], 0

    def ask(self, step, messages, schema, max_tokens=900, temperature=0):
        t = time.time()
        text, usage = self.complete(messages, schema, max_tokens, temperature)
        self.max_context = max(self.max_context, usage["total_tokens"])
        entry = {"step": step, "answer": None, "tokens": usage["completion_tokens"], "seconds": round(time.time() - t, 1)}
        try:
            entry["answer"] = json.loads(text)
        except json.JSONDecodeError:  # ran into the token limit
            entry["error"] = "cut off"
        self.trace.append(entry)
        return entry["answer"], text

    def plan(self, request):
        P = PROMPTS
        kinds = "\n".join(f"- {k}: {v}" for k, v in P["kinds"].items())
        ex = P["breakdown"]["example"]
        messages = chat(P["breakdown"]["system"].replace("{{KINDS}}", kinds), [(e["request"], e["answer"]) for e in (ex, P["breakdown"]["example2"])], request)
        schema = fill(P["schemas"]["breakdown"], KINDS=list(P["kinds"]), COLORS=P["colors"])
        b, extra = None, []
        for attempt in range(BREAKDOWNS):  # the last usable answer wins: a repair is not always complete, but rarely worse
            answer, text = self.ask("breakdown", messages + extra, schema, 1400)
            if not answer:
                continue
            seen = set()
            answer["parts"] = [p for p in answer["parts"] if not (p["id"] in seen or seen.add(p["id"]))]
            b, problems = answer, vg.check_breakdown(json.dumps(answer))
            self.trace[-1]["problems"] = problems.split("\n- ")[1:]
            if not problems:
                break
            self.log("  breakdown:", problems)
            extra = [{"role": "assistant", "content": text}, {"role": "user", "content": problems}]
        if not b:
            raise RuntimeError("no usable breakdown")
        self.log(plan_text(b))
        schema = fill(P["schemas"]["skeleton"], IDS=[p["id"] for p in b["parts"]])
        ex2 = P["skeleton"]["example2"]
        shots = [(plan_text(ex["answer"]), P["skeleton"]["example"]["answer"]), (plan_text(P["breakdown"]["example2"]["answer"]), ex2["answer"])]
        extra, best = [], None
        for attempt in range(SKELETONS):
            k, text = self.ask("skeleton", chat(P["skeleton"]["system"], shots, plan_text(b), extra), schema, 1100, 0 if attempt < 2 else 0.7)
            if not k:
                break
            check = vg.check_plan(json.dumps({**b, **k}))
            self.trace[-1].update(problems=check["problems"], notes=check["notes"])
            self.log(f"  key points, attempt {attempt + 1}: {len(check['problems'])} problems", *check["problems"], sep="\n    ")
            if best is None or len(check["problems"]) < best[0]:
                best = (len(check["problems"]), json.loads(check["points"]))
            if check["ok"]:
                break
            # first a repair with the feedback; if that does not settle it, fresh attempts (the checker picks the best)
            extra = [{"role": "assistant", "content": text}, {"role": "user", "content": check["feedback"]}] if attempt == 0 else []
        if not best:
            raise RuntimeError("no usable key points")
        return {**b, "points": best[1]}

    def part(self, plan, specs, pid, why=None, temperature=0):
        """One part, given what is already built. `why`: a complaint about its current spec."""
        P = PROMPTS["part"]
        kind = next(p["kind"] for p in plan["parts"] if p["id"] == pid)
        K = P["kinds"][kind]
        others = {k: v for k, v in specs.items() if k != pid}
        points = [p["name"] for p in plan["points"] if pid in p["joins"]] or [p["name"] for p in plan["points"]]
        extra = []
        if why:
            extra = [{"role": "assistant", "content": json.dumps(specs[pid], separators=(",", ":"))}, {"role": "user", "content": why}]
        spec, _ = self.ask(pid, chat(P["system"].replace("{{KIND}}", kind).replace("{{HOW}}", K["how"]), [(K["example"]["brief"], K["example"]["answer"])],
                                     vg.part_brief(json.dumps(plan), json.dumps(others), pid), extra), fill(K["schema"], POINTS=points), temperature=temperature)
        return spec

    @staticmethod
    def build(plan, specs, resolution=0):
        return vg.build_plan(json.dumps(plan), json.dumps(specs), resolution)

    @staticmethod
    def score(r):
        return r["open_joints"] + r["collisions"] + len(r["problems"])

    def run(self, request):
        P = PROMPTS["part"]
        plan = self.plan(request)
        specs = {}
        order = sorted(plan["parts"], key=lambda p: P["order"].index(p["kind"]))
        for p in order:
            pid, best = p["id"], None
            why = None
            for attempt in range(RETRIES + 1):
                spec = self.part(plan, {**specs, **({pid: best[1]} if best else {})}, pid, why, 0.7 if attempt > 1 else 0)
                if spec is None:
                    continue
                r = self.build(plan, {**specs, pid: spec})
                problem = r["problems"].get(pid, "")
                self.trace[-1].update(problems=[problem] if problem else [], notes=r["notes"])
                self.log(f"  {pid}: {problem or 'fits'}")
                if best is None or self.score(r) < best[0]:
                    best = (self.score(r), spec)
                if not problem:
                    break
                why = P["retry"].replace("{{PROBLEM}}", problem)
            if best:
                specs[pid] = best[1]

        def size(r, pid, dim):
            p = next(p for p in r["parts"] if p["id"] == pid)
            i = ("long", "high", "wide").index(dim)
            return p["hi"][i] - p["lo"][i]

        def improve(pid, why, step, closer=None, temperature=0):
            """Accepts a change only when the measured result does not get worse."""
            nonlocal specs, r
            spec = self.part(plan, specs, pid, why, temperature)
            if spec is None or spec == specs[pid]:
                return
            trial = {**specs, pid: spec}
            t = self.build(plan, trial)
            keep = self.score(t) < self.score(r) if closer is None else self.score(t) <= self.score(r) and closer(t)
            self.trace[-1].update(why=why, kept=keep)
            self.log(f"  {step} {pid}: {self.score(r)} -> {self.score(t)} {'kept' if keep else 'rejected'}")
            if keep:
                specs, r = trial, t

        r = self.build(plan, specs)
        self.log(f"assembly: {r['open_joints']} open joints, {r['collisions']} collisions")
        for round_ in range(ROUNDS):
            if not r["problems"]:
                break
            for pid in [p["id"] for p in order]:
                problem = r["problems"].get(pid)  # an earlier fix may have solved it
                if problem and pid in specs:
                    improve(pid, P["retry"].replace("{{PROBLEM}}", problem), "assemble", temperature=0.7 * round_)
        J = PROMPTS["judge"]
        judged = [p["id"] for p in plan["parts"] if p["id"] in specs and p["kind"] != "tubes"] or list(specs)  # tubes follow the key points
        verdict, _ = self.ask("judge", [{"role": "system", "content": J["system"]},
                                        {"role": "user", "content": J["user"].replace("{{PLAN}}", plan_text(plan)).replace("{{FACTS}}", r["facts"])}],
                              fill(PROMPTS["schemas"]["judge"], IDS=judged), 400)
        self.log("judge:", verdict)
        for f in (verdict or {}).get("fixes", []):
            pid, dim, want = f["part"], f["dimension"], f["should_be"]
            if not any(p["id"] == pid for p in r["parts"]):
                continue
            now = size(r, pid, dim)
            if want <= 0 or 0.8 < want / now < 1.25:  # not a clear mistake
                continue
            why = P["judge_retry"].replace("{{IS}}", f"{now:.0f}").replace("{{DIM}}", dim).replace("{{SHOULD}}", str(want))
            improve(pid, why, "judge", lambda t: abs(size(t, pid, dim) - want) < abs(now - want))
        return {"request": request, "plan": plan, "specs": specs, "trace": self.trace, "problems": r["problems"], "notes": r["notes"],
                "joints": r["joints"], "open_joints": r["open_joints"], "collisions": r["collisions"], "facts": r["facts"],
                "missing": [p["id"] for p in plan["parts"] if p["id"] not in specs], "max_context": self.max_context}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("request")
    ap.add_argument("--server", default="http://127.0.0.1:8123")
    ap.add_argument("--out")
    a = ap.parse_args()
    result = Planner(server(a.server)).run(a.request)
    print(result["facts"], f'{len(result["specs"])} parts, {result["open_joints"]} open joints, {result["collisions"]} collisions; '
          f'{len(result["trace"])} model calls, {sum(t["tokens"] for t in result["trace"])} tokens, longest context {result["max_context"]}')
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1))
