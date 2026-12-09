import { useState } from 'preact/hooks';

// Reading depth: main text always shows; "+ Engineer" and "+ In code" are independent switches.
type Depth = { engineer: boolean; code: boolean };
const KEY = 'aoa-depth';

export function getDepth(): Depth {
  try {
    return { engineer: false, code: false, ...JSON.parse(localStorage.getItem(KEY) ?? '{}') };
  } catch {
    return { engineer: false, code: false };
  }
}

export function applyDepth(d = getDepth()) {
  document.body.classList.toggle('show-engineer', d.engineer);
  document.body.classList.toggle('show-code', d.code);
}

export function DepthControls() {
  const [d, setD] = useState(getDepth);
  const set = (k: keyof Depth, v: boolean) => {
    const n = { ...d, [k]: v };
    setD(n);
    localStorage.setItem(KEY, JSON.stringify(n));
    applyDepth(n);
  };
  return (
    <fieldset class="depth">
      <legend>Reading depth</legend>
      <label><input type="checkbox" checked={d.engineer} onChange={(e) => set('engineer', (e.target as HTMLInputElement).checked)} /> + Engineer</label>
      <label><input type="checkbox" checked={d.code} onChange={(e) => set('code', (e.target as HTMLInputElement).checked)} /> + In code</label>
    </fieldset>
  );
}
