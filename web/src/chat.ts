export type Model = {
  id: string
  stage: 'base' | 'sft' | 'original' | 'api' | 'rl'
  size: string
  label: string
  source: string
}
export type Settings = {
  temperature: number
  presence_penalty: number
  max_tokens: number
  seed: number | null
}
export const defaults: Settings = {temperature: 0.7, presence_penalty: 1.5, max_tokens: 256, seed: null}
export type Reply = { text: string, tokens?: number, finish?: string, seconds?: number }
export type Turn = { prompt: string, target: string, settings: Settings, replies: Record<string, Reply> }
export type Chat = { id: string, models: Model[], turns: Turn[], time: number }

export const backend = (m: Model) => m.source === 'Modal' ? 'Modal' : m.stage === 'api' ? 'API' : 'MLX'

export const title = (m: Model) => {
  if (m.stage === 'original') return 'Original Zero 8B'
  if (m.stage === 'api') return m.label
  if (m.stage === 'base') return m.label + ' Base'
  if (m.stage === 'sft' && m.id.endsWith('-sft-e3')) return `OpenZero ${m.size} SFT`
  const name = m.stage === 'rl' && m.label.toLowerCase().includes('inkling') ? 'Inkling ' : ''
  return `Zero ${m.size} ${name}${m.stage.toUpperCase()}`
}
export function detail(m: Model) {
  if (m.stage === 'api') return m.source
  if (m.source === 'Modal' || m.label === 'Epoch 3') return m.label
  if (m.stage === 'base') return 'Olmicro · Pretrained'
  if (m.label === 'zero-810m-sft-3ep/epoch-2') return 'Epoch 2 of 3'
  if (m.label === 'zero-810m-inkling/rl/step-300') return 'Step 300'
  return m.label.replace(/^zero-([0-9.]+[mb]-)?/i, '').replace(/\/(rl\/)?(step|epoch)-/, ' · $2 ')
}

export function fresh(models: Model[]): Chat {
  return { models, id: crypto.randomUUID(), turns: [], time: Date.now() }
}

export async function generate(chat: Chat, turn: Turn, signal: AbortSignal, render: () => void) {
  const start = performance.now()
  // A failed generation must never become an assistant message in the next prompt.
  const turns = chat.turns.flatMap(t => Object.entries(t.replies)
    .filter(([, r]) => r.finish !== 'error')
    .map(([target, r]) => ({prompt: t.prompt, target, replies: {[target]: r.text}})))
  const response = await fetch('/chat', {
    method: 'POST', signal, headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      ...turn.settings, models: chat.models.map(m => m.id), turns, target: turn.target, prompt: turn.prompt,
    }),
  })
  if (!response.ok || !response.body) throw Error('Chat request failed. Check the playground server.')
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let rest = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    const lines = (rest + value).split('\n')
    rest = lines.pop()!
    for (const line of lines) {
      const batch = JSON.parse(line)
      if (batch.error) throw Error(batch.error)
      for (const [id, reply] of Object.entries(batch as Record<string, Reply>)) {
        if (reply.finish) reply.seconds = (performance.now() - start) / 1000
        turn.replies[id] = reply
      }
    }
    render()
  }
  if (Object.values(turn.replies).some(r => !r.finish)) throw Error('Connection interrupted.')
}
