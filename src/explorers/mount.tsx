import { render, type ComponentType } from 'preact';
import { useEffect, useState } from 'preact/hooks';
import { index } from '../content.ts';

/** Explorer definitions as built: every prose string also has a rendered <key>Html sibling. */
export type BuiltDef = Record<string, any>;
const explorers = (index as unknown as { explorers: Record<string, BuiltDef> }).explorers;

export type ExplorerProps = { def: BuiltDef; presetId: string };

// Explorer components load on demand so a chapter only pays for the explorers it embeds.
const components: Record<string, () => Promise<{ default: ComponentType<ExplorerProps> }>> = {
  'number-format': () => import('./NumberFormat.tsx'),
  'magnitude-ladder': () => import('./MagnitudeLadder.tsx'),
  'token-journey': () => import('./TokenJourney.tsx'),
  'tiny-network': () => import('./TinyNetwork.tsx'),
  descent: () => import('./Descent.tsx'),
  backprop: () => import('./Backprop.tsx'),
  memory: () => import('./MemoryCalc.tsx'),
  tokenizer: () => import('./Tokenizer.tsx'),
  attention: () => import('./Attention.tsx'),
  sampling: () => import('./Sampling.tsx'),
  scaling: () => import('./Scaling.tsx'),
  preference: () => import('./Preference.tsx'),
  evalnoise: () => import('./EvalNoise.tsx'),
  roofline: () => import('./Roofline.tsx'),
  power: () => import('./PowerBudget.tsx'),
  parallel: () => import('./Parallel.tsx'),
  serving: () => import('./Serving.tsx'),
  speculative: () => import('./Speculative.tsx'),
  tokencost: () => import('./TokenCost.tsx'),
  answerenergy: () => import('./TokenCost.tsx'),
  superposition: () => import('./Superposition.tsx'),
};

function Frame({ name, presetId }: { name: string; presetId: string }) {
  const def = explorers[name];
  const [C, setC] = useState<ComponentType<ExplorerProps> | null>(null);
  useEffect(() => {
    components[name]?.().then((m) => setC(() => m.default));
  }, [name]);
  if (!def) return <p>Unknown explorer {name}</p>;
  const preset = def.presets[presetId];
  return (
    <figure class="explorer" aria-label={`Explorer: ${def.title}`}>
      <div class="explorer-head">
        <span class="explorer-kind">Explorer</span>
        <span class="explorer-title">{def.title}</span>
      </div>
      <div class="explorer-body">{C ? <C def={def} presetId={presetId} /> : <p class="loading">Loading the explorer</p>}</div>
      <figcaption>
        <span dangerouslySetInnerHTML={{ __html: preset?.captionHtml ?? preset?.caption ?? '' }} />
        <details class="leaves-out">
          <summary>What this explorer leaves out</summary>
          <p dangerouslySetInnerHTML={{ __html: def.leavesOutHtml }} />
        </details>
      </figcaption>
    </figure>
  );
}

export function mountExplorers(root: HTMLElement) {
  const mounts = [...root.querySelectorAll<HTMLElement>('.explorer-mount')];
  mounts.forEach((el) => render(<Frame name={el.dataset.explorer!} presetId={el.dataset.preset!} />, el));
  return () => mounts.forEach((el) => render(null, el));
}

