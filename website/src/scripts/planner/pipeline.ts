// The planner: one open LLM in the browser breaks an object into parts, places the key points,
// makes every part and reviews the result; the C++ engine (WebAssembly) checks each step and
// sends what is wrong back to the model.
//   breakdown -> check -> key points -> check -> one spec per part -> assembly checks -> review
// Same prompts, limits and order of steps as src/planner/planner.py. Design: src/planner/README.md.
import prompts from "../../../../src/planner/prompts.json";
import type { Engine } from "../live-cad";

export const LIMITS = { breakdowns: 3, skeletons: 5, retries: 2, rounds: 2 };

type Msg = { role: "system" | "user" | "assistant"; content: string };
type Json = Record<string, unknown>;
export interface MeshData { positions?: Float32Array; indices?: Uint32Array; colors?: Float32Array }
export interface PlanCheck extends MeshData { ok: boolean; problems: string[]; notes: string[]; feedback: string; points: string }
export interface PlanBuild extends MeshData {
  parts: { id: string; size: number[]; triangles: number }[];
  problems: Record<string, string>; notes: string[]; facts: string;
  joints: number; openJoints: number; collisions: number; triangles: number; ms: number;
}
export interface PlannerEngine extends Engine {
  checkBreakdown(plan: string): string;
  planText(plan: string): string;
  checkPlan(plan: string): PlanCheck;
  partBrief(plan: string, specs: string, id: string): string;
  buildPlan(plan: string, specs: string, resolution: number): PlanBuild;
  planStl(): Uint8Array;
}
export interface PartPlan { id: string; kind: string; color: string; what: string; position: string; above_ground: number }
export interface Breakdown { object: string; length: number; height: number; width: number; parts: PartPlan[] }
export interface Point { name: string; x: number; y: number; joins: string[] }
export type Plan = Breakdown & { points: Point[] };
export type Specs = Record<string, Json>;
export type StepName = "breakdown" | "skeleton" | "parts" | "assemble" | "judge";

// One model call. `step` is "breakdown", "skeleton", "judge" or the id of a part.
export type Ask = (step: string, messages: Msg[], schema: object, maxTokens: number, temperature: number) => Promise<string>;
export interface Hooks {
  onStep(step: StepName, detail: string): void;
  onNote(step: StepName, text: string, bad: boolean): void;
  onBreakdown(b: Breakdown): void;
  onSkeleton(check: PlanCheck, plan: Plan): void;
  onPart(id: string, state: "working" | "fits" | "open", problem: string): void;
  onBuild(plan: Plan, specs: Specs): void;
}
export interface Result { plan: Plan; specs: Specs; build: PlanBuild; calls: number; missing: string[] }

// Replaces "$POINTS", "$IDS", ... in a schema with the names that exist in this plan, so the model cannot write others.
function fill(schema: unknown, lists: Record<string, string[]>): unknown {
  if (typeof schema === "string" && schema.startsWith("$")) return lists[schema.slice(1)];
  if (Array.isArray(schema)) return schema.map((v) => fill(v, lists));
  if (schema && typeof schema === "object") return Object.fromEntries(Object.entries(schema).map(([k, v]) => [k, fill(v, lists)]));
  return schema;
}
const put = (text: string, values: Record<string, string>) =>
  Object.entries(values).reduce((t, [k, v]) => t.replace(`{{${k}}}`, () => v), text);
const chat = (system: string, examples: [string, unknown][], request: string, extra: Msg[] = []): Msg[] => [
  { role: "system", content: system },
  ...examples.flatMap(([ask, answer]): Msg[] => [{ role: "user", content: ask }, { role: "assistant", content: JSON.stringify(answer) }]),
  { role: "user", content: request }, ...extra,
];
const retry = (text: string, feedback: string): Msg[] => [{ role: "assistant", content: text }, { role: "user", content: feedback }];
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
const score = (r: PlanBuild) => r.openJoints + r.collisions + Object.keys(r.problems).length;

export async function runPlanner(engine: PlannerEngine, request: string, askText: Ask, hooks: Hooks): Promise<Result> {
  let calls = 0;
  async function ask<T>(step: string, messages: Msg[], schema: object, maxTokens = 900, temperature = 0): Promise<[T | null, string]> {
    calls++;
    const text = await askText(step, messages, schema, maxTokens, temperature);
    try { return [JSON.parse(text) as T, text]; } catch { return [null, text]; }  // cut off at the token limit
  }

  // 1. which parts, how large, roughly where
  const B = prompts.breakdown;
  const examples: [string, unknown][] = [B.example, B.example2].map((e) => [e.request, e.answer]);
  const kinds = Object.entries(prompts.kinds).map(([k, v]) => `- ${k}: ${v}`).join("\n");
  const breakdownSchema = fill(prompts.schemas.breakdown, { KINDS: Object.keys(prompts.kinds), COLORS: prompts.colors }) as object;
  let breakdown: Breakdown | null = null;
  let extra: Msg[] = [];
  for (let n = 1; n <= LIMITS.breakdowns; n++) {
    hooks.onStep("breakdown", n === 1 ? "listing the parts" : "correcting the list");
    const [answer, text] = await ask<Breakdown>("breakdown", chat(put(B.system, { KINDS: kinds }), examples, request, extra), breakdownSchema, 1400);
    if (!answer) continue;
    answer.parts = answer.parts.filter((p, i) => answer.parts.findIndex((q) => q.id === p.id) === i);
    breakdown = answer;
    const problems = engine.checkBreakdown(JSON.stringify(answer));
    hooks.onBreakdown(answer);
    if (!problems) break;
    problems.split("\n- ").slice(1).forEach((p) => hooks.onNote("breakdown", p, true));
    extra = retry(text, problems);
  }
  if (!breakdown) throw new Error("the model gave no usable list of parts");

  // 2. the key points where parts meet; the checker picks the best attempt
  const K = prompts.skeleton;
  const text = engine.planText(JSON.stringify(breakdown));
  const shots: [string, unknown][] = [
    [engine.planText(JSON.stringify(B.example.answer)), K.example.answer],
    [engine.planText(JSON.stringify(B.example2.answer)), K.example2.answer],
  ];
  const skeletonSchema = fill(prompts.schemas.skeleton, { IDS: breakdown.parts.map((p) => p.id) }) as object;
  let best: { problems: number; check: PlanCheck; plan: Plan } | null = null;
  extra = [];
  for (let n = 0; n < LIMITS.skeletons; n++) {
    hooks.onStep("skeleton", n === 0 ? "placing the points where parts meet" : `attempt ${n + 1}`);
    const [answer, raw] = await ask<{ points: Point[] }>("skeleton", chat(K.system, shots, text, extra), skeletonSchema, 1100, n < 2 ? 0 : 0.7);
    if (!answer) break;
    const check = engine.checkPlan(JSON.stringify({ ...breakdown, ...answer }));
    if (!best || check.problems.length < best.problems) {
      best = { problems: check.problems.length, check, plan: { ...breakdown, points: JSON.parse(check.points) } };
      hooks.onSkeleton(check, best.plan);
    }
    if (check.ok) break;
    check.problems.forEach((p) => hooks.onNote("skeleton", p, true));
    extra = n === 0 ? retry(raw, check.feedback) : [];
  }
  if (!best) throw new Error("the model gave no usable key points");
  const plan = best.plan;
  const planJson = JSON.stringify(plan);

  // 3. one part at a time, each told what it has to connect to
  const P = prompts.part;
  const check = (s: Specs) => engine.buildPlan(planJson, JSON.stringify(s), 0);
  async function makePart(specs: Specs, id: string, why = "", temperature = 0): Promise<Json | null> {
    const kind = plan.parts.find((p) => p.id === id)!.kind as keyof typeof P.kinds;
    const spec = P.kinds[kind];
    const others = Object.fromEntries(Object.entries(specs).filter(([k]) => k !== id));
    const own = plan.points.filter((p) => p.joins.includes(id));
    const names = (own.length ? own : plan.points).map((p) => p.name);
    const messages = chat(put(P.system, { KIND: kind, HOW: spec.how }), [[spec.example.brief, spec.example.answer]],
      engine.partBrief(planJson, JSON.stringify(others), id), why ? retry(JSON.stringify(specs[id]), why) : []);
    return (await ask<Json>(id, messages, fill(spec.schema, { POINTS: names }) as object, 900, temperature))[0];
  }
  let specs: Specs = {};
  const order = [...plan.parts].sort((a, b) => P.order.indexOf(a.kind) - P.order.indexOf(b.kind));
  for (const { id } of order) {
    hooks.onStep("parts", id);
    hooks.onPart(id, "working", "");
    let kept: { score: number; spec: Json } | null = null;
    let why = "", problem = "";
    for (let n = 0; n <= LIMITS.retries; n++) {
      const spec = await makePart(kept ? { ...specs, [id]: kept.spec } : specs, id, why, n > 1 ? 0.7 : 0);
      if (!spec) continue;
      const r = check({ ...specs, [id]: spec });
      problem = r.problems[id] ?? "";
      if (!kept || score(r) < kept.score) kept = { score: score(r), spec };
      if (!problem) break;
      hooks.onPart(id, "working", problem);
      why = put(P.retry, { PROBLEM: problem });
    }
    if (kept) {
      specs = { ...specs, [id]: kept.spec };
      hooks.onBuild(plan, specs);
    }
    hooks.onPart(id, kept && !problem ? "fits" : "open", problem);
  }

  // 4. everything together; a change is kept only if the measured result improves
  let r = check(specs);
  async function improve(id: string, why: string, step: StepName, closer?: (t: PlanBuild) => boolean, temperature = 0) {
    const spec = await makePart(specs, id, why, temperature);
    if (!spec || same(spec, specs[id])) return;
    const trial = { ...specs, [id]: spec };
    const t = check(trial);
    const keep = closer ? score(t) <= score(r) && closer(t) : score(t) < score(r);
    hooks.onNote(step, `${id}: change ${keep ? "kept" : "rejected, it does not fit better"}`, !keep);
    if (!keep) return;
    specs = trial;
    r = t;
    hooks.onBuild(plan, specs);
  }
  hooks.onStep("assemble", `${r.openJoints} gaps, ${r.collisions} collisions`);
  for (let round = 0; round < LIMITS.rounds && Object.keys(r.problems).length; round++) {
    for (const p of order) {
      const problem = r.problems[p.id];
      if (!problem || !specs[p.id]) continue;
      hooks.onStep("assemble", `fixing ${p.id}`);
      await improve(p.id, put(P.retry, { PROBLEM: problem }), "assemble", undefined, 0.7 * round);
    }
  }
  hooks.onStep("assemble", `${r.joints - r.openJoints} of ${r.joints} joints closed, ${r.collisions} collisions`);

  // 5. the same model reviews the measured sizes; the engine checks that a change really moves that way
  const J = prompts.judge;
  hooks.onStep("judge", "reviewing the measured sizes");
  const solid = plan.parts.filter((p) => specs[p.id] && p.kind !== "tubes").map((p) => p.id);
  const [verdict] = await ask<{ looks_right: boolean; fixes: { part: string; dimension: string; should_be: number }[] }>("judge",
    [{ role: "system", content: J.system }, { role: "user", content: put(J.user, { PLAN: engine.planText(planJson), FACTS: r.facts }) }],
    fill(prompts.schemas.judge, { IDS: solid.length ? solid : Object.keys(specs) }) as object, 400);
  const sizeOf = (b: PlanBuild, id: string, dim: string) => b.parts.find((p) => p.id === id)?.size[["long", "high", "wide"].indexOf(dim)] ?? 0;
  let changes = 0;
  for (const f of verdict?.fixes ?? []) {
    const now = sizeOf(r, f.part, f.dimension);
    if (now <= 0 || f.should_be <= 0 || (f.should_be / now > 0.8 && f.should_be / now < 1.25)) continue;  // not a clear mistake
    changes++;
    hooks.onStep("judge", `${f.part} should be ${f.should_be} mm ${f.dimension}`);
    await improve(f.part, put(P.judge_retry, { IS: now.toFixed(0), SHOULD: String(f.should_be) }).replaceAll("{{DIM}}", f.dimension),
      "judge", (t) => Math.abs(sizeOf(t, f.part, f.dimension) - f.should_be) < Math.abs(now - f.should_be));
  }
  hooks.onStep("judge", changes ? `${changes} changes asked for` : "no size is clearly wrong");
  return { plan, specs, build: r, calls, missing: plan.parts.filter((p) => !specs[p.id]).map((p) => p.id) };
}
