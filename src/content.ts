// Access to compiled content. index.json is small and bundled; page bodies load on demand.
import indexJson from './generated/index.json';

export type Heading = { id: string; text: string; level: number };
export type PageMeta = {
  id: string; kind: 'chapter' | 'case' | 'deep' | 'page'; title: string; summary?: string;
  number?: number; part?: string; asOf?: string; order?: number; related?: string[]; chapters?: string[];
  headings: Heading[]; links?: string[]; terms?: string[];
};
export type Ref = { kind: string; id: string; title: string };
export type Source = {
  key: string; title: string; authors?: string[]; year?: number; publisher?: string; url?: string;
  kind: string; status: 'checked' | 'excerpt' | 'corroborated' | 'to-check'; note?: string; accessed?: string; usedBy: Ref[];
};
export type Term = { id: string; term: string; aka?: string[]; short: string; shortHtml: string; see?: string[]; home?: string; usedBy: Ref[] };
export type Page = { meta: PageMeta; html: string; headings: Heading[]; citeOrder: string[]; terms: string[]; explorers: { name: string; preset: string }[] };

export const index = indexJson as unknown as { built: string; pages: PageMeta[]; glossary: Term[]; sources: Source[]; stats: { statusCount: Record<string, number> } };
export const termById = new Map(index.glossary.map((t) => [t.id, t]));
export const sourceByKey = new Map(index.sources.map((s) => [s.key, s]));

const loaders = import.meta.glob<Page>('./generated/pages/*.json', { import: 'default' });
export function pageExists(kind: string, id: string) {
  return `./generated/pages/${kind}-${id}.json` in loaders;
}
export async function loadPage(kind: string, id: string): Promise<Page | null> {
  const l = loaders[`./generated/pages/${kind}-${id}.json`];
  return l ? l() : null;
}
export const routeFor = (r: { kind: string; id: string }) =>
  r.kind === 'chapter' ? `#/chapters/${r.id}` : r.kind === 'case' ? `#/cases/${r.id}` : r.kind === 'deep' ? `#/deep/${r.id}` : `#/${r.id}`;

export const STATUS_LABEL: Record<string, string> = {
  checked: 'Checked: read in the original',
  corroborated: 'Corroborated: confirmed by independent sources',
  excerpt: 'Excerpt: only a summary or excerpt was read',
  'to-check': 'To check: not yet verified',
};
