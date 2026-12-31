import { StrictMode, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { ArrowUpRight, BookOpen, Box, CircleHelp, Code2, Cpu, GitBranch, Github, Images, Layers3, List, Menu, Network, Package, ScanLine, Shapes, X, Zap } from 'lucide-react'
import '@nvidia/foundations-css/base.css'
import '@nvidia/foundations-css/theme-only-dark.css'
import '@nvidia/foundations-css/components/button.css'
import { BrandMark, SearchButton, SearchDialog } from './components.jsx'
import { Anari, FirstFrame, Gallery, Haystack, Installation, Native, Overview, Quickstart } from './pages.jsx'
import { Backends, Frames, Geometry, Parallel, TechnicalDocs, Volumes } from './technical.jsx'
import { haystackPath, haystackReadme, href, pages, readRoute, sections, source, upstream } from './content.js'
import './styles.css'

const navigation = [
  { label: 'Getting started', items: [['/', Box], ['/quickstart', Zap], ['/installation', Package]] },
  { label: 'Technical documentation', items: [
    ['/docs', BookOpen], ['/docs/backends', Cpu], ['/docs/geometry', Shapes],
    ['/docs/volumes', Layers3], ['/docs/frames', ScanLine], ['/docs/parallel', Network],
  ] },
  { label: 'Tutorials', items: [['/tutorials/first-frame', BookOpen], [haystackPath, Layers3]] },
  { label: 'Examples', items: [['/examples', Images]] },
  { label: 'API reference', items: [['/reference/anari', Code2], ['/reference/native', Cpu]] },
]

const views = {
  '/': Overview, '/quickstart': Quickstart, '/installation': Installation,
  '/docs': TechnicalDocs, '/docs/backends': Backends, '/docs/geometry': Geometry,
  '/docs/volumes': Volumes, '/docs/frames': Frames, '/docs/parallel': Parallel,
  '/tutorials/first-frame': FirstFrame, [haystackPath]: Haystack,
  '/examples': Gallery,
  '/reference/anari': Anari, '/reference/native': Native,
}
const tabs = [['Documentation', '/docs', 'Documentation'], ['Tutorials', '/tutorials/first-frame', 'Tutorials'], ['Examples', '/examples', 'Examples'], ['API Reference', '/reference/anari', 'Reference']]

function Sidebar({ path, open, close }) {
  return <>
    {open && <button type="button" aria-label="Close navigation" className="menu-scrim" onClick={close} />}
    <aside id="site-sidebar" className={`sidebar${open ? ' sidebar-open' : ''}`}>
      <nav className="sidebar-nav" aria-label="Docs navigation">
        {navigation.map(({ label, items }) => <div key={label} className="sidebar-group">
          <h2 className="rail-label">{label}</h2>
          {items.map(([to, Icon]) => <a key={to} href={href(to)} aria-current={path === to ? 'page' : undefined} onClick={close}>
            <Icon size={16} /><span>{to === haystackPath ? 'Multi-GPU with hayStack' : pages[to].title}</span>
          </a>)}
        </div>)}
      </nav>
      <div className="sidebar-bottom"><a href={`${upstream}/tree/main`} className="branch-link"><GitBranch size={16} /> <span><strong>main</strong><small>Source branch</small></span><ArrowUpRight size={14} /></a></div>
    </aside>
  </>
}

function Toc({ path, activeSection, mode }) {
  const upstreamPath = {
    '/reference/native': 'doc/BarneyNative.md',
    '/reference/anari': 'doc/ANARI.md',
    '/docs/backends': 'CMakeLists.txt',
    '/docs/geometry': 'barney/anari/Geometry.cpp',
    '/docs/volumes': 'tests/README.nanovdb.md',
    '/docs/frames': 'barney/anari/Frame.cpp',
    '/docs/parallel': 'barney/anari/Device.cpp',
  }[path]
  return <aside className="toc">
    <nav aria-label="On this page">
      <div className="rail-label"><List size={15} /> ON THIS PAGE</div>
      <div className="toc-list">
        {sections[path].map(([id, title]) => <a key={id} href={href(path, id, mode)} aria-current={activeSection === id ? 'location' : undefined}>{title}</a>)}
      </div>
    </nav>
    <div className="toc-meta">
      <a href={path === haystackPath ? haystackReadme : source(upstreamPath || 'README.md')}><Github size={15} /> {upstreamPath?.endsWith('.cpp') || upstreamPath === 'CMakeLists.txt' ? 'Upstream source' : 'Upstream docs'} <ArrowUpRight size={12} /></a>
      <a href={`${upstream}/issues`}><CircleHelp size={15} /> Report an issue <ArrowUpRight size={12} /></a>
    </div>
  </aside>
}

function Footer() {
  return <footer className="footer"><span><Box size={17} /> <strong>Barney</strong><span className="footer-dot">·</span>Open Source</span><div><a href={`${upstream}/blob/main/LICENSE`}>License</a><a href={upstream}>GitHub <ArrowUpRight size={13} /></a></div></footer>
}

function App() {
  const [{ path, section, mode }, setRoute] = useState(() => readRoute(window.location.hash))
  const [activeSection, setActiveSection] = useState(sections[path][0]?.[0])
  const [search, setSearch] = useState(false)
  const [mobileNav, setMobileNav] = useState(false)
  const previousPath = useRef(path)
  const View = views[path]
  useEffect(() => {
    function hashChange() {
      setRoute(readRoute(window.location.hash))
      setMobileNav(false)
    }
    function hotkey(event) {
      const editable = event.target instanceof HTMLElement && (event.target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(event.target.tagName))
      if (((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') || (!editable && !event.metaKey && !event.ctrlKey && event.key === '/')) {
        event.preventDefault()
        setSearch(true)
      }
      if (event.key === 'Escape') setMobileNav(false)
    }
    window.addEventListener('hashchange', hashChange)
    window.addEventListener('keydown', hotkey)
    return () => { window.removeEventListener('hashchange', hashChange); window.removeEventListener('keydown', hotkey) }
  }, [])

  useLayoutEffect(() => {
    document.title = path === '/' ? 'Barney Documentation' : `${pages[path].title} | Barney Documentation`
    if (path !== previousPath.current) {
      document.getElementById('main-content').focus({ preventScroll: true })
      previousPath.current = path
    }
    const target = section && document.getElementById(section)
    if (target && sections[path].some(([id]) => id === section)) target.scrollIntoView()
    else window.scrollTo(0, 0)
  }, [path, section])

  useEffect(() => {
    let frame = 0
    const update = () => {
      cancelAnimationFrame(frame)
      frame = requestAnimationFrame(() => {
        const list = sections[path]
        let active = list[0]?.[0]
        for (const [id] of list) {
          if (document.getElementById(id)?.getBoundingClientRect().top <= 155) active = id
        }
        if (window.scrollY > 0 && Math.ceil(window.scrollY + window.innerHeight) >= document.documentElement.scrollHeight - 2) active = list.at(-1)?.[0]
        setActiveSection(active)
      })
    }
    update()
    window.addEventListener('scroll', update, { passive: true })
    window.addEventListener('resize', update)
    return () => { cancelAnimationFrame(frame); window.removeEventListener('scroll', update); window.removeEventListener('resize', update) }
  }, [path, section])

  return <>
    <a className="skip-link" href="#main-content" onClick={event => { event.preventDefault(); document.getElementById('main-content').focus(); document.getElementById('main-content').scrollIntoView() }}>Skip to content</a>
    <header className="site-header">
      <div className="header-brand">
        <button type="button" className="icon-button menu-toggle" aria-label={mobileNav ? 'Close navigation' : 'Open navigation'} aria-expanded={mobileNav} aria-controls="site-sidebar" onClick={() => setMobileNav(!mobileNav)}>{mobileNav ? <X size={21} /> : <Menu size={21} />}</button>
        <a className="site-brand" href={href()} aria-label="Barney documentation home"><BrandMark /><span className="brand-divider" /><span className="brand-title">Barney<span> Docs</span></span></a>
      </div>
      <nav className="header-nav" aria-label="Top navigation">
        {tabs.map(([label, to, group]) => <a key={label} href={href(to)} aria-current={pages[path].group === group ? 'true' : undefined}>{label}</a>)}
      </nav>
      <div className="header-actions"><SearchButton onClick={() => setSearch(true)} /><a className="github-link" href={upstream}><Github size={19} /><span>GitHub</span><ArrowUpRight size={12} /></a></div>
    </header>
    <div className="site-layout">
      <Sidebar path={path} open={mobileNav} close={() => setMobileNav(false)} />
      <div className="content-layout">
        <main tabIndex={-1} id="main-content" className={path === '/' ? 'main-content home-content' : 'main-content doc-content'}>
          <View key={path} mode={mode} />
          <Footer />
        </main>
        <Toc path={path} activeSection={activeSection} mode={mode} />
      </div>
    </div>
    <SearchDialog open={search} close={() => setSearch(false)} />
  </>
}

createRoot(document.getElementById('root')).render(<StrictMode><App /></StrictMode>)
