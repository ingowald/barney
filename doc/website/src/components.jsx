import { useEffect, useId, useRef, useState } from 'react'
import { Button } from '@nvidia/foundations-react-core/button'
import { ArrowDown, ArrowRight, ArrowUp, ArrowUpRight, Check, ChevronRight, Clipboard, Command, FileText, Search, Terminal, X } from 'lucide-react'
import { buildRecipe, href, recipes, searchDocs } from './content.js'

export function BrandMark() {
  return <span className="brand-mark"><svg aria-hidden="true" viewBox="0 3.5 24 17" fill="currentColor">
    <path d="M8.948 8.798v-1.43a6.7 6.7 0 0 1 .424-.018c3.922-.124 6.493 3.374 6.493 3.374s-2.774 3.851-5.75 3.851c-.398 0-.787-.062-1.158-.185v-4.346c1.528.185 1.837.857 2.747 2.385l2.04-1.714s-1.492-1.952-4-1.952a6.016 6.016 0 0 0-.796.035m0-4.735v2.138l.424-.027c5.45-.185 9.01 4.47 9.01 4.47s-4.08 4.964-8.33 4.964c-.37 0-.733-.035-1.095-.097v1.325c.3.035.61.062.91.062 3.957 0 6.82-2.023 9.593-4.408.459.371 2.34 1.263 2.73 1.652-2.633 2.208-8.772 3.984-12.253 3.984-.335 0-.653-.018-.971-.053v1.864H24V4.063zm0 10.326v1.131c-3.657-.654-4.673-4.46-4.673-4.46s1.758-1.944 4.673-2.262v1.237H8.94c-1.528-.186-2.73 1.245-2.73 1.245s.68 2.412 2.739 3.11M2.456 10.9s2.164-3.197 6.5-3.533V6.201C4.153 6.59 0 10.653 0 10.653s2.35 6.802 8.948 7.42v-1.237c-4.84-.6-6.492-5.936-6.492-5.936z"/>
  </svg></span>
}

export function Cta({ to, children, primary = false, external = false }) {
  return <Button asChild className="cta" size="large" kind={primary ? 'primary' : 'secondary'} color={primary ? 'brand' : 'neutral'}>
    <a href={to} className={primary ? 'cta-primary' : 'cta-secondary'}>{children}{external ? <ArrowUpRight /> : <ArrowRight />}</a>
  </Button>
}

const tokens = /(\/\/[^]*|^#[^i][^]*|"(?:[^"\\]|\\.)*"|\b(?:cmake|git|export|return|const|auto|int|if|nullptr|false|true)\b|(?:--|-D)[\w-]+)/g

function highlight(line) {
  return line.split(tokens).map((token, i) => i % 2
    ? <span key={i} className={token.startsWith('//') || token.startsWith('#') ? 'syntax-comment' : token.startsWith('"') ? 'syntax-string' : 'syntax-accent'}>{token}</span>
    : token)
}

export function CodeBlock({ code, label = 'Terminal', lineNumbers = false, panel, children }) {
  const [feedback, setFeedback] = useState('')
  const timer = useRef(null)
  useEffect(() => () => clearTimeout(timer.current), [])
  async function copy() {
    try {
      await navigator.clipboard.writeText(code)
      setFeedback('Copied')
    } catch {
      const range = document.createRange()
      range.selectNodeContents(codeElement.current)
      const selection = window.getSelection()
      selection.removeAllRanges()
      selection.addRange(range)
      setFeedback('Selected · press Ctrl/Cmd+C')
    }
    clearTimeout(timer.current)
    timer.current = setTimeout(() => setFeedback(''), 2300)
  }
  const codeElement = useRef(null)
  return <div className="code-block">
    <div className="code-toolbar">
      {children || <span className="code-label"><Terminal size={15} />{label}</span>}
      <button className="copy-button" aria-label={`Copy ${label} code`} onClick={copy}>
        {feedback === 'Copied' ? <Check size={15} /> : <Clipboard size={15} />}
        <span aria-live="polite">{feedback || 'Copy'}</span>
      </button>
    </div>
    <pre tabIndex={0} aria-label={panel ? undefined : label} {...panel} className={lineNumbers ? 'numbered' : ''}>
      <code ref={codeElement}>{code.split('\n').map((line, i, all) =>
        <span className="code-line" key={i}>{highlight(line)}{i !== all.length - 1 ? '\n' : ''}</span>)}</code>
    </pre>
  </div>
}

export function TabStrip({ id, items, selected, onSelect, label }) {
  function keydown(event, index) {
    const key = event.key
    if (!['ArrowRight', 'ArrowLeft', 'Home', 'End'].includes(key)) return
    event.preventDefault()
    const next = key === 'Home' ? 0 : key === 'End' ? items.length - 1 : (index + (key === 'ArrowRight' ? 1 : -1) + items.length) % items.length
    onSelect(items[next][0])
    document.getElementById(`${id}-${items[next][0]}`).focus()
  }
  return <div className="tabs" role="tablist" aria-label={label}>
    {items.map(([key, title], index) => <button type="button" role="tab" aria-selected={key === selected} tabIndex={key === selected ? 0 : -1}
      key={key} id={`${id}-${key}`} aria-controls={`${id}-panel`} onKeyDown={event => keydown(event, index)} onClick={() => onSelect(key)}>{title}</button>)}
  </div>
}

export function BuildTabs({ preview = false }) {
  const items = Object.entries(recipes).map(([title, { key }]) => [key, title])
  const [selected, setSelected] = useState(items[0][0])
  const name = items.find(([key]) => key === selected)[1]
  const id = useId()
  return <div className="build-tabs">
    <CodeBlock code={buildRecipe(name, preview)} label={name}
      panel={{ role: 'tabpanel', id: `${id}-panel`, 'aria-labelledby': `${id}-${selected}` }}>
      <TabStrip id={id} items={items} selected={selected} onSelect={setSelected} label="Build backend" />
    </CodeBlock>
    <p className="backend-note">{recipes[name].note}</p>
  </div>
}

export function SearchDialog({ open, close }) {
  const root = useRef(null)
  const input = useRef(null)
  const [value, setValue] = useState('')
  const [active, setActive] = useState(0)
  const results = searchDocs(value)
  useEffect(() => {
    const dialog = root.current
    if (open && !dialog.open) {
      dialog.showModal()
      input.current.focus()
    } else if (!open && dialog.open) dialog.close()
  }, [open])
  function dismiss() {
    setValue('')
    setActive(0)
    close()
  }
  function navigate(event) {
    if (!results.length) return
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault()
      const next = (active + (event.key === 'ArrowDown' ? 1 : -1) + results.length) % results.length
      setActive(next)
      document.getElementById(`search-result-${next}`)?.scrollIntoView({ block: 'nearest' })
    } else if (event.key === 'Enter') {
      event.preventDefault()
      window.location.hash = href(results[active].path, results[active].id, results[active].mode)
      dismiss()
    }
  }
  return <dialog ref={root} className="search-dialog" aria-label="Search documentation"
    onCancel={event => { event.preventDefault(); dismiss() }}
    onClick={event => { if (event.target === root.current) dismiss() }}>
    <div className="search-dialog-inner">
      <div className="dialog-input">
        <Search size={20} />
        <input ref={input} placeholder="Search documentation…" aria-label="Search documentation" role="combobox"
          aria-expanded={Boolean(results.length)} aria-controls="search-results" aria-autocomplete="list"
          aria-activedescendant={results.length ? `search-result-${active}` : undefined}
          value={value} onChange={event => { setValue(event.target.value); setActive(0) }} onKeyDown={navigate} />
        <button className="icon-button" type="button" aria-label="Close search" onClick={dismiss}><X size={18} /></button>
      </div>
      <div className="search-list">
        <p className="rail-label">{value.trim() ? 'SEARCH RESULTS' : 'SUGGESTED PAGES'}</p>
        <div role="listbox" id="search-results" aria-label="Matching documentation">
          {results.map((result, i) => <div role="option" aria-selected={active === i} key={`${result.path}-${result.id || ''}-${result.mode || ''}`} id={`search-result-${i}`} className={active === i ? 'selected' : ''}>
            <a tabIndex={-1} href={href(result.path, result.id, result.mode)} onClick={dismiss}>
              <FileText size={17} /><span><strong>{result.title}</strong><small>{result.group}</small></span><ChevronRight size={16} />
            </a>
          </div>)}
        </div>
        {!results.length && <p className="empty-search" role="status">No matching pages. Try “CUDA”, “triangle”, or “MPI”.</p>}
      </div>
      <div className="search-help"><span><kbd><ArrowUp size={12} /></kbd> <kbd><ArrowDown size={12} /></kbd> Navigate</span><span><kbd>↵</kbd> Open</span><span><kbd>Esc</kbd> Close</span></div>
    </div>
  </dialog>
}

export function SearchButton({ onClick }) {
  const isMac = /Mac|iPhone|iPad/.test(navigator.platform)
  return <button type="button" className="search-trigger" aria-label="Open documentation search" onClick={onClick}>
    <Search size={16} /><span>Search docs...</span><kbd>{isMac ? <Command size={11} /> : 'Ctrl '}K</kbd>
  </button>
}
