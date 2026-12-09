// Byte pair encoding, character-level, as in Sennrich et al. (2016) section 3.2:
// start from single characters and repeatedly merge the most frequent adjacent pair.
// Text is first split into chunks (a word with its leading space, a run of digits,
// punctuation) so that merges never cross a word boundary, as GPT-style tokenizers do.

export type Merge = { a: string; b: string; count: number };

const CHUNK = / ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
export const pretokenize = (text: string): string[] => text.match(CHUNK) ?? [];

/** Learn up to n merges from a corpus. Ties break on the alphabetically first pair so results are reproducible. */
export function train(corpus: string, n: number): { merges: Merge[]; alphabet: string[] } {
  const freq = new Map<string, number>();
  for (const w of pretokenize(corpus)) freq.set(w, (freq.get(w) ?? 0) + 1);
  const words = [...freq].map(([w, c]) => ({ sym: [...w], c }));
  const alphabet = [...new Set([...corpus])].sort();
  const merges: Merge[] = [];
  for (let i = 0; i < n; i++) {
    const pc = new Map<string, number>();
    for (const { sym, c } of words) for (let j = 0; j < sym.length - 1; j++) {
      const k = sym[j] + '\u0000' + sym[j + 1];
      pc.set(k, (pc.get(k) ?? 0) + c);
    }
    let best = '', bc = 1; // a pair seen only once is not worth a vocabulary entry
    for (const [k, v] of pc) if (v > bc || (v === bc && v > 1 && k < best)) { best = k; bc = v; }
    if (!best) break;
    const [a, b] = best.split('\u0000');
    merges.push({ a, b, count: bc });
    for (const w of words) w.sym = applyMerge(w.sym, a, b);
  }
  return { merges, alphabet };
}

function applyMerge(sym: string[], a: string, b: string): string[] {
  const out: string[] = [];
  for (let j = 0; j < sym.length; j++) {
    if (j < sym.length - 1 && sym[j] === a && sym[j + 1] === b) { out.push(a + b); j++; } else out.push(sym[j]);
  }
  return out;
}

/** Split text into tokens by replaying the merges in the order they were learned. */
export function encode(text: string, merges: Merge[]): string[] {
  const out: string[] = [];
  for (const chunk of pretokenize(text)) {
    let sym = [...chunk];
    for (const m of merges) { if (sym.length < 2) break; sym = applyMerge(sym, m.a, m.b); }
    out.push(...sym);
  }
  return out;
}

/** Original text written for this explorer; the tokenizer is trained on it. */
export const CORPUS = `The river runs past the old mill and under the stone bridge. In the morning the water is clear and cold, and the fishermen stand on the bank with their lines in the water. In the evening the light turns gold, and the swallows dip and turn above the surface. The miller used to grind the grain that the farmers brought down from the hills. The wheel turned with the river, and the river turned with the seasons. In the spring the water rose and the wheel turned faster; in the summer the water fell and the wheel turned slower. Now the mill is a house, and the wheel is still. The people who live there say that on quiet nights they can still hear the water working, turning and turning, as it always has. The children of the village walk along the river on their way to school. They throw sticks from the bridge and run to the other side to see whose stick comes out first. The winner is the one whose stick the water carries fastest. The loser has to carry the bags. Nobody remembers who started the game, but everybody plays it, and the river does not seem to mind. There are other rivers, longer and wider, that carry ships and cities and the trade of whole countries. This is not one of them. It is a small river, and it carries sticks and leaves and the reflections of the people who walk beside it. That is enough. The baker on the corner opens her shop before the sun comes up. She bakes bread in the old oven at the back, and the smell of it drifts down the street and over the river. People come in on their way to work and buy a loaf, or a roll, or a slice of cake if it has been a hard week. She knows most of them by name, and she knows what they will ask for before they ask. When the bread is gone she closes the shop, cleans the oven, and walks along the river to her house on the hill. In the winter the river freezes at the edges, and the children slide on the ice where the water is shallow. Their parents shout at them to come back to the bank, and they come back, slowly, and then slide out again as soon as their parents turn away. The ice cracks and sings under them. Nobody falls in, or nobody has yet, and the children say that the river would never let them. The old people of the village tell stories about the river. They say that it once flooded the whole valley, and that the water reached the windows of the church. They say that a man once caught a fish so large that it pulled him into the water, and that he swam home holding on to it. Some of the stories are true and some are not, and after enough telling it does not matter which is which.`;

export const SAMPLES: Record<string, { label: string; text: string }> = {
  english: { label: 'English, like the training text', text: 'The children walk along the river and throw sticks from the old bridge.' },
  unusual: { label: 'English, unusual words', text: 'Photosynthesis rearranges carbon dioxide and water into sugar, quietly.' },
  german: { label: 'German', text: 'Die Kinder gehen am Fluss entlang und werfen Stöcke von der alten Brücke.' },
  numbers: { label: 'Numbers', text: 'Order 1234567 shipped on 2024-03-15 with 42 boxes at 9.99 each.' },
  code: { label: 'Code', text: 'for (let i = 0; i < rivers.length; i++) { total += rivers[i].flow; }' },
};
