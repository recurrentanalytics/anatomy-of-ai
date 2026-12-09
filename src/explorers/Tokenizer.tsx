import { useMemo, useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Presets } from './ui.tsx';
import { CORPUS, SAMPLES, encode, train } from './bpe-core.ts';

type P = { merges: number; sample: string };
const show = (t: string) => t.replace(/ /g, '·').replace(/\n/g, '⏎');

export default function Tokenizer({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [p, setP] = useState<P>(def.presets[presetId].params);
  const [text, setText] = useState(SAMPLES[p.sample]?.text ?? '');
  const full = useMemo(() => train(CORPUS, 1000), []);
  const merges = full.merges.slice(0, p.merges);
  const tokens = encode(text, merges);
  const corpusTokens = useMemo(() => encode(CORPUS, merges).length, [p.merges]);
  const vocab = full.alphabet.length + merges.length;
  const pick = (id: string) => {
    const q = def.presets[id].params as P;
    setPreset(id); setP(q); setText(SAMPLES[q.sample]?.text ?? '');
  };
  const chars = [...text].length;
  return (
    <div class="tokenizer">
      <Presets def={def} active={preset} onPick={pick} />
      <div class="controls">
        <label>Merges learned: {merges.length}
          <input type="range" min={0} max={full.merges.length} value={p.merges} onInput={(e) => setP({ ...p, merges: +(e.target as HTMLInputElement).value })} />
        </label>
        <label>Example
          <select value={p.sample} onChange={(e) => { const s = (e.target as HTMLSelectElement).value; setP({ ...p, sample: s }); setText(SAMPLES[s].text); }}>
            {Object.entries(SAMPLES).map(([k, s]) => <option value={k}>{s.label}</option>)}
          </select>
        </label>
      </div>
      <label class="tok-input">Text to split, which you can edit
        <textarea rows={2} value={text} onInput={(e) => setText((e.target as HTMLTextAreaElement).value)} />
      </label>
      <ol class="tokens" aria-label={`${tokens.length} tokens`}>
        {tokens.map((t, i) => <li class={`tok tok-${i % 4}`}>{show(t)}</li>)}
      </ol>
      <dl class="stats">
        <div class="stat"><dt>Characters</dt><dd>{chars}</dd></div>
        <div class="stat"><dt>Tokens</dt><dd>{tokens.length}</dd></div>
        <div class="stat"><dt>Characters per token</dt><dd>{tokens.length ? (chars / tokens.length).toFixed(2) : 'none'}</dd></div>
        <div class="stat"><dt>Vocabulary: characters plus merges</dt><dd>{full.alphabet.length} + {merges.length} = {vocab}</dd></div>
        <div class="stat"><dt>Training text, in tokens</dt><dd>{corpusTokens} (from {CORPUS.length} characters)</dd></div>
      </dl>
      <details>
        <summary>The merges, in the order they were learned</summary>
        {merges.length === 0 ? <p class="small">No merges yet: every character is its own token.</p> : (
          <ol class="merge-list mono small">
            {merges.map((m) => <li>{show(m.a)} + {show(m.b)} → {show(m.a + m.b)} <span class="muted">({m.count} times)</span></li>)}
          </ol>
        )}
      </details>
      <details>
        <summary>The training text</summary>
        <p class="small">{CORPUS}</p>
      </details>
      <p class="small muted">A dot · marks a space. Spaces belong to the start of the following word, so “·river” is one token.</p>
    </div>
  );
}
