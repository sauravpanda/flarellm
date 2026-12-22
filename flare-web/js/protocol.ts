import type { ChatOptions, FlareConfig, GenerateOptions, DecisionOptions, ProgressAsset } from './index.js';
import type { InspectOptions, ProgressSource } from './models.js';

export type GenerateArgs = Omit<GenerateOptions, 'signal' | 'onToken' | 'prompt'> &
  Partial<Pick<GenerateOptions, 'prompt'>> & Pick<ChatOptions, 'message' | 'messages' | 'system' | 'tools' | 'toolChoice' | 'parallelToolCalls'>;
/** Text to count, or a prompt/chat request rendered exactly as `generate`/`chat` would. */
export type CountArgs = { text?: string } & Pick<GenerateArgs, 'prompt' | 'message' | 'messages' | 'system' | 'tools' | 'toolChoice' | 'parallelToolCalls'>;
type AssetArgs = Pick<FlareConfig, 'cache' | 'offline'>;
export type WorkerRequest = { id: number } & (
  | { type: 'init'; args: Pick<FlareConfig, 'wasmUrl'> & AssetArgs }
  | { type: 'load'; args: Pick<FlareConfig, 'backend' | 'tokenizerUrl' | 'tokenizerSha256' | 'contextLength' | 'preflight' | 'manifest' | 'evict'> & AssetArgs & { modelUrl: string } }
  | { type: 'inspect'; args: InspectOptions & { modelUrl: string; cache?: boolean } }
  | { type: 'generate'; args: GenerateArgs }
  | { type: 'count'; args: CountArgs }
  | { type: 'decide'; args: Omit<DecisionOptions, 'signal'> }
  | { type: 'reset'; args: Record<string, never> }
  /** Cooperative cancellation of request `id`. Never answered: the target
   * request settles (normally with `ABORTED`) instead. */
  | { type: 'cancel'; args: Record<string, never> }
);
export type WorkerResponse = { id: number } & (
  | { type: 'progress'; loaded: number; total: number; asset: ProgressAsset; source: ProgressSource }
  | { type: 'token'; text: string; tokenId: number }
  | { type: 'result'; value: unknown }
  /** `recoverable`: the engine is intact (e.g. invalid options), so the
   * worker and loaded model can be kept. */
  | { type: 'error'; code: string; message: string; reason?: string; recoverable?: boolean }
);
