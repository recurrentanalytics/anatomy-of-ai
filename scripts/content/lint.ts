// Citation and style lint for atlas content.
// Rule: every sentence that contains a digit carries a citation [@key], [@derived] or [@assume]
// in the same sentence. Applies to prose, headings, list items, table rows, box titles,
// front matter strings, glossary definitions and explorer preset captions.

export type Issue = { file: string; rule: string; message: string; snippet: string; level: 'error' | 'warn' };

/** Names that contain digits but are not numeric claims. Reviewed by hand; keep it short. */
export const DIGIT_ALLOWLIST: RegExp[] = [
  /\b(?:FP|BF|TF|INT|UINT|MX|NVFP)\d+\b/g, // number formats: FP32, BF16, INT4, MXFP4
  /\bE\dM\d\b/g, // FP8 variants: E4M3, E5M2
  /\bfloat\d+\b|\bint\d+\b|\bbfloat\d+\b/g, // dtype names in prose
  /\b(?:A100|A800|H100|H200|H800|H20|B100|B200|B300|GB200|GB300|MI250X|MI300X|MI325X|MI355X|V100|P100|TPU ?v\d[a-z]?)\b/g,
  /\b(?:Llama ?\d(?:\.\d)?|GPT-\d|Gopher|Chinchilla|Qwen\d?(?:\.\d)?) \d+(?:\.\d+)?B\b/g, // model names with their size: Llama 3 8B
  /\b(?:GPT-\d(?:\.\d)?|Llama ?\d(?:\.\d)?|DeepSeek-(?:V\d|R\d)|Qwen\d?(?:\.\d)?|o\d|R1|V3)\b/g,
  /\b(?:NVLink|PCIe|HBM|DDR|GDDR|LPDDR)\s?\d[a-zA-Z]?\b/g, // HBM3e, NVLink 4, PCIe 5
  /\b(?:IEEE|ISO) ?\d+\b/g, // standard names: IEEE 754
  /\b[Cc]hapters? \d+(?:(?:\s*(?:,|and|to|or)\s*)\d+)*\b/g, // cross references
  /\b(?:[Ss]teps?|[Ss]tages?|[Ss]tops?|[Pp]hases?|[Ll]evel|[Bb]ox) \d+(?:\s*(?:to|and|,)\s*\d+)*\b/g, // labels: stop 4, stops 4 to 7
  /\b[123]D\b/g, // 2D, 3D
  /\b(?:CUDA|cuBLAS|SM)_?\d+\b/g,
  /\bUTF-(?:8|16|32)\b/g,
  /\bpass@(?:\d+|k)\b/g,
];

const ABBREV = ['e.g.', 'i.e.', 'et al.', 'vs.', 'Fig.', 'approx.', 'cf.', 'U.S.', 'Mr.', 'Dr.', 'No.', 'p.', 'pp.', 'ch.'];
const CITE_RE = /\[(@[^\]]+)\]/g;
const TIME_WORDS = /\b(today|today's|currently|nowadays|latest|at the time of writing|state[- ]of[- ]the[- ]art|right now|these days)\b/i;
const SUPERLATIVE = /\b(largest|biggest|fastest|most powerful|most capable|leading|best)\b/i;
const WORLD_NOUN = /\b(models?|chips?|GPUs?|clusters?|datacentres?|data centers?|compan(y|ies)|labs?|supercomputers?|systems?)\b/i;
const MARKETING_QUALIFIER = /\b(specif(?:y|ies|ied|ication|ications)|rated|nominal|peak|sparse|sparsity|vendor|claims?|claimed|advertised|marketing|theoretical|up to)\b/i;

export function parseCitations(text: string): { keys: string[]; locators: string[] } {
  const keys: string[] = [];
  const locators: string[] = [];
  for (const m of text.matchAll(CITE_RE)) {
    for (const part of m[1].split(';')) {
      const mm = part.trim().match(/^@([\w.-]+)(?:,\s*(.+))?$/);
      if (mm) {
        keys.push(mm[1]);
        locators.push(mm[2] ?? '');
      }
    }
  }
  return { keys, locators };
}

/** Reduce a markdown inline string to plain text for linting, keeping citations. */
export function plainForLint(s: string): string {
  return s
    .replace(/`[^`]*`/g, ' CODE ') // inline code exempt
    .replace(/\{as of [^}]+\}/g, ' ASOF ') // dates handled by their own rule
    .replace(/\[\[([^|\]]+)\|([^\]]+)\]\]/g, '$2') // glossary link: keep text only
    .replace(/\[\[([^\]]+)\]\]/g, '$1')
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1') // links: urls contain digits that are not claims
    .replace(/<[^>]+>/g, ' ')
    .replace(/[_^]\{[^}]*\}|[_^]\d/g, ' ') // math subscripts and superscripts like x_{1}, x_1
    .replace(/\bMATHPH[a-z]+\b/g, ' ');
}

export function splitSentences(s: string): string[] {
  let t = s;
  ABBREV.forEach((a, i) => (t = t.split(a).join(`ABBR${'x'.repeat(i + 1)}Z`)));
  const parts = t.split(/(?<=[.!?])\s+(?=[A-Z"(\[“])/);
  return parts.map((p) => {
    let r = p;
    ABBREV.forEach((a, i) => (r = r.split(`ABBR${'x'.repeat(i + 1)}Z`).join(a)));
    return r.trim();
  }).filter(Boolean);
}

export function digitsAfterAllowlist(sentence: string): boolean {
  let t = sentence.replace(CITE_RE, ' ');
  for (const re of DIGIT_ALLOWLIST) t = t.replace(re, ' ');
  return /\d/.test(t);
}

export type LintCtx = {
  file: string;
  sources: Map<string, { kind: string; status: string }>;
  issues: Issue[];
  citedKeys: Set<string>;
};

/** Lint one unit of inline text (a paragraph, heading, list item, caption, table row...). */
export function lintText(raw: string, ctx: LintCtx, where = 'text') {
  if (!raw || !raw.trim()) return;
  if (/[–—]/.test(raw)) {
    ctx.issues.push({ file: ctx.file, rule: 'no-dash', level: 'error', message: `em or en dash in ${where}`, snippet: clip(raw) });
  }
  const plain = plainForLint(raw);
  for (const sentence of splitSentences(plain)) {
    const { keys } = parseCitations(sentence);
    for (const k of keys) {
      ctx.citedKeys.add(k);
      if (k === 'derived' || k === 'assume') continue;
      const src = ctx.sources.get(k);
      if (!src) {
        ctx.issues.push({ file: ctx.file, rule: 'unknown-source', level: 'error', message: `unknown citation key @${k} in ${where}`, snippet: clip(sentence) });
      } else if (src.kind === 'marketing' && !MARKETING_QUALIFIER.test(sentence.replace(CITE_RE, ' '))) {
        ctx.issues.push({ file: ctx.file, rule: 'marketing-qualifier', level: 'error', message: `@${k} is vendor marketing: say "peak", "sparse", "claimed" or similar in the sentence`, snippet: clip(sentence) });
      }
    }
    if (keys.length === 0 && digitsAfterAllowlist(sentence)) {
      ctx.issues.push({ file: ctx.file, rule: 'uncited-number', level: 'error', message: `sentence with a number has no citation (${where})`, snippet: clip(sentence) });
    }
    if (TIME_WORDS.test(sentence) && !/ASOF/.test(sentence)) {
      ctx.issues.push({ file: ctx.file, rule: 'undated-claim', level: 'error', message: `time-sensitive wording without {as of YYYY-MM} (${where})`, snippet: clip(sentence) });
    }
    if (SUPERLATIVE.test(sentence) && WORLD_NOUN.test(sentence) && !/ASOF/.test(sentence) && keys.length === 0) {
      ctx.issues.push({ file: ctx.file, rule: 'undated-superlative', level: 'warn', message: `superlative without date or citation; check it is timeless (${where})`, snippet: clip(sentence) });
    }
  }
}

function clip(s: string) {
  const t = s.replace(/\s+/g, ' ').trim();
  return t.length > 160 ? t.slice(0, 157) + '...' : t;
}
