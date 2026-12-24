import init, { Flare, FlareError, FlareEngine, ModelManager, assertLoadable, type ChatMessage, type ToolCall, type ToolDefinition, type CachedModel, type ModelInspection, type SupportLevel } from '@sauravpanda/flare';
import { FlareTokenizer } from '@sauravpanda/flare/wasm';
import '@sauravpanda/flare/worker';

const messages: ChatMessage[] = [{ role: 'user', content: 'Hello' }];
async function consume() {
  const engine = await Flare.init({ tokenizerUrl: '/tokenizer.json' });
  await engine.loadModel('/model.gguf', { signal: new AbortController().signal });
  const { text, tokenIds } = await engine.chat({ messages, onToken: (text, id) => console.log(text, id) });
  const result: string = text;
  const ids: number[] = tokenIds;
  engine.cancel(); engine.dispose();
  return { result, ids, init, FlareError, FlareEngine, FlareTokenizer };
}
void consume;

async function decisionTypes(flare: Flare) {
const decision = await flare.decide({state:'Charged twice',question:'Queue?',choices:['billing','other'] as const});
const selected: 'billing' | 'other' = decision.choice;
const scoreChoice: 'billing' | 'other' = decision.scores[0].choice;
void selected; void scoreChoice;
// @ts-expect-error structured state is outside the text-only contract
await flare.decide({state:{ticket:'x'},question:'Queue?',choices:['a','b']});

}
void decisionTypes;

async function preflightTypes() {
  const report = await Flare.inspectModel('/model.gguf', { contextLength: 2048, budgetBytes: 2 ** 31 });
  const cpu: SupportLevel = report.compatibility.cpu.status;
  const context: number | undefined = report.recommendation?.contextLength ?? undefined;
  const peak: number | undefined = report.memory?.peakBytes;
  const models = new ModelManager();
  const { blob, model, fromCache } = await models.download('/model.gguf', { sha256: 'a'.repeat(64), size: 1, evict: true });
  const cached: CachedModel = model;
  await models.evict({ maxBytes: 0 }); await models.delete('/model.gguf');
  const error = new FlareError('LOAD', 'x', 'QUOTA');
  return { cpu, context, peak, blob, cached, fromCache, error, assertLoadable, report: report satisfies ModelInspection };
}
void preflightTypes;

async function sdkPolishTypes() {
  const flare = await Flare.init({ cache: true, offline: true, tokenizerSha256: 'a'.repeat(64), cancelTimeoutMs: 500,
    onProgress: (loaded, total, info) => { const source: 'cache' | 'network' = info.source; const asset: 'wasm' | 'tokenizer' | 'model' = info.asset; void source; void asset; } });
  const loaded = await flare.loadModel('/model.gguf');
  const window: number = loaded.contextLength;
  const context: number | undefined = flare.contextLength;
  const count: number = await flare.countTokens('hello') + await flare.countTokens({ messages: [{ role: 'user', content: 'hi' }] });
  const { timings } = await flare.generate({ prompt: 'x', reuseContext: false });
  const saved: number = timings.promptTokens - timings.prefillTokens - timings.reusedTokens; void saved;
  const rate: number | null = timings.decodeTokensPerSecond;
  const ttft: number | null = timings.ttftMs;
  await flare.cancel();
  const { modules, wasm } = Flare.assetUrls();
  return { window, context, count, rate, ttft, modules, wasm, loadMs: timings.loadMs + timings.prefillMs + timings.totalMs };
}
void sdkPolishTypes;

async function toolTypes(flare: Flare) {
  const tools: ToolDefinition[] = [{ type: 'function', function: { name: 'get_weather',
    parameters: { type: 'object', properties: { city: { type: 'string' } }, required: ['city'] } } }];
  const history: ChatMessage[] = [{ role: 'user', content: 'Weather in Oslo?' }];
  const first = await flare.chat({ messages: history, tools, toolChoice: 'required', parallelToolCalls: false });
  const calls: ToolCall[] = first.toolCalls ?? [];
  history.push({ role: 'assistant', content: first.text, toolCalls: calls });
  for (const call of calls) history.push({ role: 'tool', toolCallId: call.id, content: JSON.stringify(call.arguments) });
  await flare.chat({ messages: history, tools, toolChoice: { name: 'get_weather' } });
  const counted: number = await flare.countTokens({ messages: history, tools });
  // @ts-expect-error unknown tool choice
  await flare.chat({ messages: history, tools, toolChoice: 'sometimes' });
  return counted;
}
void toolTypes;
