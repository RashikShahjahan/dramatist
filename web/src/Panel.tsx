import { useEffect, useRef, useState } from 'react'
import { Check, ChevronDown, Copy, Maximize2, Minimize2 } from 'lucide-react'
import { draw } from '../../dramatist/chat/art.js'
import { backend, detail, title, type Model, type Turn } from './chat'

function CopyButton({text}: {text: string}) {
  const [copied, set] = useState(false)
  return <button aria-label="Copy reply" title="Copy reply" onClick={async () => {
    try {
      await navigator.clipboard.writeText(text)
      set(true)
      setTimeout(() => set(false), 1600)
    } catch { alert('Clipboard unavailable. Select the text to copy it.') }
  }}>{copied ? <Check/> : <Copy/>}</button>
}

type Props = {
  model: Model, index: number, turns: Turn[], single: boolean, busy: boolean,
  visible: boolean, focused: boolean, toggle: () => void, pick: () => void
}

export function Panel({model, index, turns, single, busy, visible, focused, toggle, pick}: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const log = useRef<HTMLDivElement>(null)
  const pinned = useRef(true)
  const own = turns.filter(t => t.replies[model.id])
  const empty = !own.length
  useEffect(() => {
    if (canvas.current) draw(canvas.current, ['sft','rl','base','original'][index])
  }, [empty, index])
  useEffect(() => { pinned.current = true }, [own.length, visible, focused])
  useEffect(() => {
    const el = log.current
    if (el && pinned.current) el.scrollTop = el.scrollHeight
  })
  return <article className={`tone${index} ${visible ? 'active' : ''}`} hidden={focused && !visible}>
    <div className="panel-head">
      <button className="identity" disabled={busy} onClick={pick} title={model.label}>
        <b>{'ABCD'[index]}</b>
        <div><strong><span>{title(model)}</span><ChevronDown/></strong><small>{detail(model)}</small></div>
      </button>
      <em>{backend(model)}</em>
      {!single && <button className="expand" aria-label={focused ? 'Show all models' : 'Expand model'} onClick={toggle}>
        {focused ? <Minimize2 /> : <Maximize2/>}
      </button>}
    </div>
    {empty ? <div className="empty">
      <canvas aria-hidden="true" ref={canvas}/>
      <span>{{original:'Moving Castles · 8B',sft:'Supervised fine-tuning',rl:'Reinforcement learning',base:'Pretrained model',api:'OpenAI-compatible server'}[model.stage]}</span>
    </div> :
      <div className="messages" ref={log} onScroll={e => {
        const el = e.currentTarget
        pinned.current = el.scrollHeight - el.clientHeight - el.scrollTop < 60
      }}>
        {own.map((turn, i) => {
          const reply = turn.replies[model.id]
          const error = reply.finish === 'error'
          return <section key={i}>
            {turn.target !== 'all' && !single && <small className="direct">To {'ABCD'[index]} only</small>}
            <div className="question">{turn.prompt}</div>
            <div className="author"><i/>{title(model)}</div>
            <div className={error ? 'error' : reply.finish ? '' : 'pending'}>
              {reply.text || (reply.finish && 'No text returned.')}
            </div>
            {reply.finish && !error && <small className="metrics">
              {reply.tokens != null && <span>{reply.tokens} tokens</span>}
              {reply.seconds != null && <span>{reply.seconds.toFixed(2)} s</span>}
              {reply.finish === 'length' ? 'Token limit' : reply.finish !== 'stop' && reply.finish}
              {reply.text && <CopyButton text={reply.text}/>}
            </small>}
          </section>
        })}
      </div>}
  </article>
}
