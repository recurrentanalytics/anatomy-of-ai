import { render } from 'preact';
import { useEffect, useState } from 'preact/hooks';
import 'katex/dist/katex.min.css';
import './styles/main.css';
import { Home } from './routes/Home.tsx';
import { Reader } from './routes/Reader.tsx';
import { GlossaryIndex, TermPage } from './routes/Glossary.tsx';
import { SourcesIndex, SourcePage } from './routes/Sources.tsx';
import { Collection, Planned } from './routes/Collections.tsx';
import { DepthControls, applyDepth } from './components/Depth.tsx';

type Route = { path: string[] };
const parse = (): Route => ({ path: location.hash.replace(/^#\/?/, '').split('/').filter(Boolean).map(decodeURIComponent) });

function useRoute() {
  const [r, setR] = useState(parse);
  useEffect(() => {
    const on = () => setR(parse());
    addEventListener('hashchange', on);
    return () => removeEventListener('hashchange', on);
  }, []);
  return r;
}

function View({ path }: Route) {
  const [a, b, c] = path;
  switch (a) {
    case undefined: return <Home />;
    case 'story': return <Reader kind="page" id="story" section={b} />;
    case 'chapters': return b ? <Reader kind="chapter" id={b} section={c} /> : <Home />;
    case 'cases': return b ? <Reader kind="case" id={b} section={c} /> : <Collection kind="case" title="Case studies" intro="Real, documented events, each told as a timeline and tied back to the chapters that explain it." />;
    case 'deep': return b ? <Reader kind="deep" id={b} section={c} /> : <Collection kind="deep" title="Hard ideas, slowly" intro="One long text per idea that people half-understand for years." />;
    case 'glossary': return b ? <TermPage id={b} /> : <GlossaryIndex />;
    case 'sources': return b ? <SourcePage id={b} /> : <SourcesIndex />;
    case 'map': return <Reader kind="page" id="map" section={b} fallback={<Planned title="A geography of compute" />} />;
    case 'concepts': return <Planned title="Concept map" />;
    case 'about': return <Reader kind="page" id="about" section={b} />;
    default: return <NotFound />;
  }
}

function NotFound() {
  return (
    <div class="page narrow">
      <h1 tabindex={-1}>Page not found</h1>
      <p>There is nothing at this address. <a href="#/">Go to the contents.</a></p>
    </div>
  );
}

function App() {
  const route = useRoute();
  const top = route.path[0] ?? '';
  useEffect(() => applyDepth(), []);
  // Move focus to the new page heading for screen reader and keyboard users, unless a section is targeted.
  useEffect(() => {
    if (route.path.length < 3 && !(route.path[0] === 'story' && route.path[1])) {
      window.scrollTo(0, 0);
      requestAnimationFrame(() => document.querySelector<HTMLElement>('main h1')?.focus({ preventScroll: true }));
    }
  }, [route.path.join('/')]);
  const nav: [string, string][] = [['story', 'The whole story'], ['', 'Contents'], ['cases', 'Cases'], ['deep', 'Hard ideas'], ['map', 'Map'], ['glossary', 'Glossary'], ['sources', 'Sources']];
  return (
    <>
      <a class="skip" href="#main" onClick={(e) => { e.preventDefault(); document.getElementById('main')?.focus(); }}>Skip to content</a>
      <header class="site-header">
        <a class="brand" href="#/">Anatomy <span>of</span> AI</a>
        <nav aria-label="Main">
          <ul>
            {nav.map(([p, label]) => (
              <li><a href={`#/${p}`} aria-current={top === p ? 'page' : undefined}>{label}</a></li>
            ))}
          </ul>
        </nav>
        <DepthControls />
      </header>
      <main id="main" tabindex={-1}>
        <View path={route.path} />
      </main>
      <footer class="site-footer">
        <p>
          Every number in this atlas carries a source, a calculation or a stated assumption. Sources are marked by how well they were checked.
          {' '}<a href="#/about">How this atlas is made</a>.
        </p>
      </footer>
    </>
  );
}

render(<App />, document.getElementById('app')!);
