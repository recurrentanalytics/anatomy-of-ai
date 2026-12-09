import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Presets } from './ui.tsx';
import { FORMATS, encode, type FloatFormat } from './numformat-core.ts';

function show(v: number) {
  if (!isFinite(v)) return v > 0 ? 'infinity' : 'minus infinity';
  if (v === 0) return '0';
  const a = Math.abs(v);
  return a >= 1e6 || a < 1e-4 ? v.toExponential(7) : String(Number(v.toPrecision(9)));
}

function relErr(x: number, v: number) {
  if (x === 0) return v === 0 ? '0' : 'n/a';
  if (!isFinite(v)) return 'infinite';
  const r = Math.abs(v - x) / Math.abs(x);
  if (r === 0) return 'none';
  return r < 1e-3 ? `${r.toExponential(1)}` : `${(r * 100).toPrecision(2)}%`;
}

export default function NumberFormat({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const p = def.presets[preset].params;
  const [text, setText] = useState<string>(p.input);
  const [range, setRange] = useState<number>(p.intRange ?? 1);
  const pick = (id: string) => {
    setPreset(id);
    setText(def.presets[id].params.input);
    setRange(def.presets[id].params.intRange ?? 1);
  };
  const x = Number(text);
  const valid = text.trim() !== '' && !Number.isNaN(x);
  return (
    <div class="nf">
      <Presets def={def} active={preset} onPick={pick} />
      <div class="controls">
        <label>Number <input type="text" inputMode="decimal" value={text} onInput={(e) => setText((e.target as HTMLInputElement).value)} /></label>
        <label>Integer range (largest value in the tensor) <input type="number" min="0.0001" step="any" value={range} onInput={(e) => setRange(Number((e.target as HTMLInputElement).value) || 1)} /></label>
      </div>
      {!valid ? <p role="alert">Type a number, for example 3.14 or 1e-8.</p> : (
        <div class="table-wrap" tabindex={0} role="region" aria-label={`Encodings of ${text}`}>
          <table class="nf-table">
            <caption class="sr-only">How {text} is stored in each format</caption>
            <thead><tr><th scope="col">Format</th><th scope="col">Bits stored</th><th scope="col">Value you get back</th><th scope="col">Relative error</th></tr></thead>
            <tbody>
              {FORMATS.map((f) => {
                const enc = encode(x, f, range);
                const label = f.kind === 'float' ? `${(f as FloatFormat).label}: 1 sign, ${(f as FloatFormat).e} exponent, ${(f as FloatFormat).m} mantissa bits` : `${f.label}: ${f.bits}-bit integer`;
                return (
                  <tr class={`st-${enc.status}`}>
                    <th scope="row" title={label}>{f.label}</th>
                    <td class="bits" aria-label={`bits ${enc.bits}`}>
                      {enc.parts.int !== undefined ? <span class="b-int">{enc.parts.int}</span> : (
                        <><span class="b-sign">{enc.parts.sign}</span><span class="b-exp">{enc.parts.exponent}</span><span class="b-man">{enc.parts.mantissa}</span></>
                      )}
                    </td>
                    <td>{show(enc.value)}{enc.note && <div class="nf-note">{enc.note}</div>}</td>
                    <td>{relErr(x, enc.value)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      <p class="legend"><span class="b-sign">sign</span> <span class="b-exp">exponent</span> <span class="b-man">mantissa</span> <span class="b-int">integer</span>. Float value = sign × 2<sup>exponent − bias</sup> × 1.mantissa. Integer value = integer × range ÷ largest integer.</p>
    </div>
  );
}
