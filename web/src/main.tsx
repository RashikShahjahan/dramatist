import { useState, useRef, useEffect } from 'react'
import { createRoot } from 'react-dom/client'
import { ArrowUp, Columns2, Download, History as Clock, Plus, RotateCcw, SlidersHorizontal, Sparkles, Square } from 'lucide-react'
import { defaults, fresh, generate, title, type Chat, type Model, type Turn } from './chat'
import { History, Modal, Parameters, Picker } from './dialogs'
import { Panel } from './Panel'
import './style.css'

const historyKey = 'zero-playground:chats:v1'
const prompts = ['Who are you?', 'Why did you choose the box?', 'What do you remember about November 5th?']

function App() {
  const [catalog, setCatalog] = useState<Model[]>([])
  const [chat, setChat] = useState<Chat>(() => fresh([]))
  const [history, setHistory] = useState<Chat[]>([])
  const [draft, setDraft] = useState('')
  const [settings, setSettings] = useState(defaults)
  const [target, setTarget] = useState('all')
  const [active, activate] = useState(0)
  const [focused, focus] = useState(false)
  const [modal, show] = useState('')
  const [error, warn] = useState('')
  const [busy, running] = useState(false)
  const abort = useRef<AbortController | null>(null)
  const input = useRef<HTMLTextAreaElement>(null)
  const {models, turns} = chat
  const single = models.length === 1
  const disabled = busy || !models.length

  useEffect(() => {
    fetch('/models').then(async res => {
      if (!res.ok) throw Error()
      const list: Model[] = await res.json()
      if (!list.length) throw Error()
      setCatalog(list)
      // External calls require an explicit choice when local checkpoints exist.
      const local = list.filter(m => m.stage !== 'api' && m.stage !== 'base')
      const order = {sft: 0, rl: 1, api: 2, base: 3}
      const initial = list[0].source === 'Modal'
        ? list.filter(m => m.stage === 'rl').slice(0, 3)
        : local.sort((a,b) => order[a.stage] - order[b.stage]).slice(0, 3)
      setChat(fresh(initial.length ? initial : list.slice(0, 1)))
      try { setHistory(JSON.parse(localStorage.getItem(historyKey) || '[]')) }
      catch { warn('Chat history is unavailable in this browser.') }
    }).catch(() => warn('Cannot reach the playground backend. Check the server and reload.'))
  }, [])

  function store(next: Chat[]) {
    setHistory(next)
    try { localStorage.setItem(historyKey, JSON.stringify(next)) }
    catch { warn('Browser storage is full or unavailable. This session will stay in memory.') }
  }

  function open(next: Chat) {
    setChat(next)
    setTarget('all')
    focus(false)
    activate(0)
    setDraft('')
    show('')
    warn('')
    if (next.turns.length) setSettings(next.turns.at(-1)!.settings)
    input.current?.focus()
  }

  async function send(text: string, retry = false) {
    if (disabled || !text || abort.current) return
    const controller = new AbortController()
    abort.current = controller
    running(true)
    warn('')
    if (!retry) setDraft('')
    const dest = retry ? turns.at(-1)!.target : target
    const chosen = models.filter(m => dest === 'all' || m.id === dest)
    if (dest !== 'all') activate(models.indexOf(chosen[0]))
    const previous = retry ? {...chat, turns: turns.slice(0, -1)} : chat
    const turn: Turn = {
      prompt: text, settings, target: dest,
      replies: Object.fromEntries(chosen.map(m => [m.id, {text: ''}])),
    }
    function snapshot() {
      return {...previous, time: Date.now(), turns: [...previous.turns, {...turn, replies: {...turn.replies}}]}
    }
    setChat(snapshot())
    try {
      await generate(previous, turn, controller.signal, () => setChat(snapshot()))
    } catch (err) {
      if (!controller.signal.aborted) {
        setChat(chat)
        if (!retry) setDraft(current => current || text)
        warn(err instanceof Error ? err.message : 'Failed to generate replies.')
        return
      }
      for (const reply of Object.values(turn.replies)) reply.finish ||= 'stopped'
    } finally {
      abort.current = null
      running(false)
    }
    const next = snapshot()
    setChat(next)
    store([next, ...history.filter(c => c.id !== next.id)])
  }

  function download() {
    const url = URL.createObjectURL(new Blob([JSON.stringify(chat, null, 2)], {type: 'application/json'}))
    const link = document.createElement('a')
    link.href = url
    link.download = `zero-${chat.time}.json`
    link.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  const pick = () => show('Select models')
  const transport = models[0]?.source === 'Modal' ? 'Modal · L4' :
    models.every(m => m.stage !== 'api') ? 'Local MLX' :
    models.every(m => m.stage === 'api') ? 'API server' : 'MLX + API'
  const destination = target === 'all' ? (single ? title(models[0]) : 'all models') : title(models.find(m => m.id === target)!)
  return <>
    <header><div className="brand"><span className="logo" />Zero <span>Playground</span></div>
      <span className="status">{models.length > 0 && <i/>}{models.length ? transport : error ? 'Offline' : 'Connecting'}</span>
      <button aria-label="History" disabled={disabled} onClick={() => show('History')}><Clock/><span>History</span></button>
      <button className="primary" disabled={disabled} onClick={() => open(fresh(models))}><Plus/>New chat</button>
    </header>
    <main>
      <div className="bar">
        <button className="outlined" disabled={disabled} onClick={pick}><Columns2/>Models <b>{models.length}</b></button>
        <span className="caption">{single ? 'Single model' : 'Side by side'}</span>
        <div className="spacer"/>
        {turns.length > 0 && <button aria-label="Export JSON" title="Export JSON" disabled={busy} onClick={download}><Download/></button>}
        <button className="parameters" disabled={disabled} onClick={() => show('Parameters')}>
          <span>Temp {settings.temperature} · {settings.max_tokens} tokens</span><SlidersHorizontal/>Parameters
        </button>
      </div>
      {!single && <nav>{models.map((m, i) => <button key={m.id} className={`tone${i}`} aria-pressed={active === i}
        onClick={() => {activate(i); focus(false)}}>{m.source === 'Modal' ? m.size : 'ABC'[i]} · {m.stage.toUpperCase()}</button>)}</nav>}
      <div className={`panels count${focused ? 1 : models.length}`}>
        {models.map((model, i) => <Panel key={chat.id + model.id} {...{model, turns, single, busy, focused, pick}}
          index={i} visible={i === active} toggle={() => {activate(i); focus(!focused)
            if (!focused && target !== 'all' && !busy) setTarget(model.id)}} />)}
      </div>
      {error && <div role="alert" className="error">{error}</div>}
      {!turns.length ? <div className="prompts"><Sparkles/>{prompts.map(p =>
        <button key={p} disabled={disabled} onClick={() => send(p)}>{p}</button>)}</div> :
        <div className="again"><button disabled={busy} onClick={() => send(turns.at(-1)!.prompt, true)}>
          <RotateCcw/>{busy ? 'Generating…' : 'Regenerate'}</button></div>}
      <form className="composer" onSubmit={e => {
        e.preventDefault()
        if (busy) abort.current?.abort()
        else send(draft.trim())
      }}>
        <textarea ref={input} rows={1} aria-label="Message" placeholder={`Message ${destination}…`}
          value={draft} onChange={e => setDraft(e.target.value)} onKeyDown={e => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault()
              if (!busy) send(draft.trim())
            }
          }}/>
        <div className="tools">
          {!single && <div className="targets">
            <button type="button" disabled={disabled} aria-pressed={target === 'all'}
              onClick={() => {setTarget('all'); focus(false)}}>All models</button>
            {models.map((m, i) => <button type="button" className={`tone${i}`} key={m.id}
              title={title(m)} disabled={busy} aria-pressed={target === m.id}
              onClick={() => {activate(i); setTarget(m.id)}}><i/>{'ABC'[i]}</button>)}
          </div>}
          <div className="spacer"/>
          <span>Shift + Enter for a new line</span>
          <button className="send primary" aria-label={busy ? 'Stop generation' : 'Send'}
            disabled={!busy && (disabled || !draft.trim())}>{busy ? <Square/> : <ArrowUp/>}</button>
        </div>
      </form>
    </main>
    {modal && <Modal name={modal} close={() => show('')}>
      {modal === 'Select models' && <Picker selected={models} catalog={catalog} apply={next => {
        if (next.map(m => m.id).join() === models.map(m => m.id).join()) show('')
        else open(fresh(next))
      }}/>}
      {modal === 'Parameters' && <Parameters value={settings} save={s => {setSettings(s); show('')}}/>}
      {modal === 'History' && <History items={history} catalog={catalog} open={open} remove={item => {
        store(history.filter(c => item.id !== c.id))
        if (item.id === chat.id) open(fresh(models))
      }}/>}
    </Modal>}
  </>
}

createRoot(document.getElementById('root')!).render(<App/>)
