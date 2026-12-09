// Pure data types shared by the app and the content build. No DOM, no Preact here.

export type PresetDef<P = Record<string, unknown>> = {
  /** Short name shown on the preset button. */
  label: string;
  /** One or two sentences shown under the explorer when this preset is embedded. Linted like prose. */
  caption: string;
  params: P;
};

export type ExplorerDef<P = Record<string, unknown>> = {
  title: string;
  /** Page id of the chapter that owns this explorer. */
  chapter: string;
  /** What the explorer shows, in one or two sentences. Linted. */
  summary: string;
  /** What the simplification leaves out. Linted. Required: scope honesty. */
  leavesOut: string;
  presets: Record<string, PresetDef<P>>;
};
