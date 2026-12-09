// Cost and energy per token, built on the serving lower bound in serve-core.
import type { ModelConfig } from './registry.ts';
import { serve, type ServeIn } from './serve-core.ts';

export type CostIn = ServeIn & {
  pricePerGpuHour: number;  // dollars
  busy: number;             // share of hours spent serving at this rate
  gpuKW: number;            // average draw per GPU including its share of the server
  pue: number;
  tokensPerAnswer: number;
};

export function tokenCost(c: ModelConfig, p: CostIn) {
  const s = serve(c, p);
  const tokensPerHour = s.total * 3600 * p.busy;          // whole server, all GPUs
  const dollarsPerHour = p.pricePerGpuHour * p.gpus;
  const perMillion = (dollarsPerHour / tokensPerHour) * 1e6;
  const joulesPerToken = (p.gpus * p.gpuKW * 1000 * p.pue * s.stepS) / p.batch; // while serving
  const whPerAnswer = (joulesPerToken * p.tokensPerAnswer) / 3600;
  return { ...s, tokensPerHour, dollarsPerHour, perMillion, joulesPerToken, whPerAnswer };
}
