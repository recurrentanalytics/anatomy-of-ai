// Registry of explorers and their named presets. Pure data: imported by the content build
// (to validate embeds and lint captions) and by the app (to mount explorers).
import type { ExplorerDef } from './types.ts';

export const explorers: Record<string, ExplorerDef<any>> = {};
