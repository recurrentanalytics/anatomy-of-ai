import { render, type ComponentType } from 'preact';
import { useEffect, useState } from 'preact/hooks';
import { explorers } from './registry.ts';
import type { ExplorerDef } from './types.ts';

export type ExplorerProps = { def: ExplorerDef<any>; presetId: string };

// Explorer components load on demand so a chapter only pays for the explorers it embeds.
const components: Record<string, () => Promise<{ default: ComponentType<ExplorerProps> }>> = {};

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
        {preset?.caption}
        <details class="leaves-out">
          <summary>What this explorer leaves out</summary>
          <p>{def.leavesOut}</p>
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

export function registerExplorer(name: string, load: () => Promise<{ default: ComponentType<ExplorerProps> }>) {
  components[name] = load;
}
