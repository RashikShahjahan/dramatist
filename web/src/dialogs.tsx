import { useRef, useEffect, useState, type ReactNode } from 'react'
import { Check, Search, Trash2, X } from 'lucide-react'
import { backend, defaults, title, type Model, type Settings, type Chat } from './chat'

export function Modal({name, close, children}: {name: string, close: () => void, children: ReactNode}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => { ref.current?.showModal() }, [])
  return <dialog ref={ref} onCancel={close} aria-label={name}>
    <h2>{name}<button aria-label="Close" onClick={close}><X /></button></h2>
    {children}
  </dialog>
}

export function Picker({catalog, selected, apply}: {
  catalog: Model[], selected: Model[], apply: (models: Model[]) => void
}) {
  const [models, set] = useState(selected)
  const [query, search] = useState('')
  const rl = catalog.filter(m => m.source === 'Modal' && m.stage === 'rl')
  const pairs = rl.map(model => catalog.filter(m => m.size === model.size && m.source === 'Modal'))
  const filtered = catalog.filter(m => [title(m), m.source, m.label, m.id].join(' ').toLowerCase().includes(query.toLowerCase()))
  return <>
    <p>Choose up to three variants. Changing the selection starts a new chat.</p>
    {rl.length === 3 && pairs.every(pair => pair.length === 2) &&
      <div className="presets" role="group" aria-label="Quick comparisons">
        <button onClick={() => {search(''); set(rl)}}>All RL</button>
        {pairs.map(([a, b]) => <button key={a.size} onClick={() => {search(''); set([b, a])}}>
          {a.size} pair
        </button>)}
      </div>}
    <div className="search"><Search/><input aria-label="Search models" placeholder="Search models or checkpoints" value={query}
      onChange={e => search(e.target.value)} /></div>
    <div className="list">{!filtered.length && <p>No matching models.</p>}
      {filtered.map(m => {
        const active = models.some(v => v.id === m.id)
        return <button className="option" key={m.id} aria-pressed={active} disabled={!active && models.length === 3}
          onClick={() => set(active ? models.filter(v => v.id !== m.id) : [...models, m])}>
          <span className="box">{active && <Check/>}</span>
          <span>{title(m)}<small>{m.stage === 'api' ? m.source : m.label}</small></span>
          <em>{backend(m)}</em>
        </button>
      })}
    </div>
    <footer><span>{models.length} of 3 selected</span>
      <button disabled={!models.length} className="primary" onClick={() => apply(models)}>Apply selection</button>
    </footer>
  </>
}

export function Parameters({value, save}: {value: Settings, save: (s: Settings) => void}) {
  const [draft, set] = useState(value)
  const fields = [
    ['temperature', 'Temperature', 0, 2, 0.05],
    ['presence_penalty', 'Presence penalty', -2, 2, 0.05],
    ['max_tokens', 'Max reply tokens', 1, 1024, 1],
    ['seed', 'Seed', 0, 4294967295, 1],
  ] as const
  return <form onSubmit={e => {e.preventDefault(); save(draft)}}>
    <p>Shared across all selected models. Leave the seed blank for random sampling. API support varies by server.</p>
    {fields.map(([key, label, min, max, step]) =>
      <label key={key}>{label}
        <input type="number" min={min} max={max} step={step} required={key !== 'seed'}
          value={draft[key] ?? ''} placeholder="Random"
          onChange={e => set({...draft, [key]: e.target.value === '' ? null : e.target.valueAsNumber})} />
      </label>)}
    <footer><button type="button" onClick={() => set(defaults)}>Reset defaults</button>
      <button className="primary">Save settings</button></footer>
  </form>
}

export function History({items, catalog, open, remove}: {
  items: Chat[], catalog: Model[], open: (c: Chat) => void, remove: (c: Chat) => void
}) {
  return <>
    <p>{items.length ? 'Chats are saved only in this browser.' : 'Your chats will appear here.'}</p>
    <div className="list">{items.map(c => {
      const available = c.models.every(m => catalog.some(v => v.id === m.id))
      return <div className="saved" key={c.id}>
        <button disabled={!available} onClick={() => open(c)}><span>{c.turns[0].prompt}</span>
          <small>{c.models.map(title).join(' · ')}</small>
          <small>{available ? new Date(c.time).toLocaleString() : 'Model unavailable'}</small>
        </button>
        <button aria-label="Delete chat" onClick={() => {if (confirm('Delete this chat?')) remove(c)}}><Trash2 /></button>
      </div>
    })}</div>
  </>
}
