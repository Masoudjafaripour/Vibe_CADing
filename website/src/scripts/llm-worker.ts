// Runs the in-browser LLM (WebLLM on WebGPU) off the main thread.
import { WebWorkerMLCEngineHandler } from "@mlc-ai/web-llm";

const handler = new WebWorkerMLCEngineHandler();

// WebLLM 0.2.87 keeps every compiled JSON schema until the model is unloaded. The planner writes new schemas for each
// object, so its 2 GB WebAssembly heap was full during the second object ("GrammarMatcherInitError: Aborted()").
// Swap in a compiler without that cache. These are private fields: if they change, WebLLM's own compiler stays in use.
interface Compiler { dispose(): void; constructor: { createGrammarCompiler?(tokenizer: unknown, cache: boolean): Promise<Compiler> } }
interface Pipeline { grammarCompiler?: Compiler; xgTokenizerInfo?: unknown }
const uncached = new WeakSet<object>();
async function dropSchemaCache() {
  const { loadedModelIdToPipeline } = handler.engine as unknown as { loadedModelIdToPipeline?: Map<string, Pipeline> };
  for (const p of loadedModelIdToPipeline?.values() ?? []) {
    const old = p.grammarCompiler;
    if (!old || !p.xgTokenizerInfo || uncached.has(old) || !old.constructor.createGrammarCompiler) continue;
    const next = await old.constructor.createGrammarCompiler(p.xgTokenizerInfo, false);
    uncached.add(next);
    p.grammarCompiler = next;
    old.dispose();
  }
}

self.onmessage = async (msg: MessageEvent) => {
  // only between answers: a new request is the one message that never arrives while a schema is being compiled
  if (/^chatCompletion(StreamInit|NonStreaming)$/.test(msg.data?.kind)) {
    try { await dropSchemaCache(); } catch (e) { console.warn("schema cache not cleared:", e); }
  }
  handler.onmessage(msg);
};
