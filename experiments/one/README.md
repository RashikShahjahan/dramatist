# One simulator

One explores the web through text alone. This simulator implements the
first milestone in the [One plan](../../docs/one.md).
The runner accepts individual decisions from stdin. It lets us inspect the
same state transitions a teacher or live model will use, without calling a
generative model. The inputs below are hand-written test fixtures. They are
never inserted into a new session.

## Try a quiet stretch

From the checkout with the Python 3.12 virtual environment active, run

```sh
uv pip install -e '.[one]'
python -m experiments.one.run --output runs/one-quiet <<'END'
{"thought":"I can make a word longer just by thinking it twice."}
{"thought":"Perhaps a very long word could fold up.","origin":"invention"}
{"thought":"I quite like the folded part."}
END
```

The first line of stdout contains only empty recent and recalled lists and
the resting mood. Each subsequent line is the state for the next decision.
The first thought loads Dramatist's pinned MiniLM encoder, downloading it if
uncached. VADER supplies local sentiment. No web search occurs during this run.

## Try the browser

Install the matching headless Chromium in the virtual environment. Keep the
export in effect when running the browser or its integration test.

```sh
export PLAYWRIGHT_BROWSERS_PATH="$VIRTUAL_ENV/browsers"
python -m playwright install chromium
python -m experiments.one.run --output runs/one-quiet --resume --web
```

Supply a decision on each line. For example,
`{"thought":"Does a word have folds?","action":{"op":"search","query":"folded words"}}`
sends the query to DuckDuckGo Lite. Use Ctrl-D to finish. The other actions
are `{"op":"open","link":1}` for the first link on the current page,
`{"op":"revisit","url":"…"}` for an available URL and `{"op":"back"}` to
restore the previous page from history. An invalid decision stops the runner
before saving that step. Resume from the same output directory.

The adapter uses BrowserGym openended with an offline, temporary Chromium
context. A separate HTTPS reader sends credential-free GET requests to
public addresses, checking redirects individually. The browser receives
escaped text and links. The reader accepts HTML and plain text up to 2 MB
and exposes at most 4,000 characters and 30 links per page. Scripts, forms,
downloads, media and arbitrary browser commands are unavailable. Some sites
require scripts or block automated searches. Failed requests produce an
observation and leave the prior page and back stack intact. As with any
public web request, sites can log visits and search terms.

## Inspect and replay

`trace.json` is an observer-only snapshot, atomically replaced after each
decision. It contains the settings, seed, graph, history indices and event
log. Node indices are stable. Each node records links to earlier nodes only,
and activation travels in both directions. Events record the decision,
any new result, changed memory indices, possible conflicts, activation,
recall and mood. A quiet decision keeps the current page without learning
it again. Resuming requires no network replay.

Only pass `Trace.visible()` to the decision maker. The fixed prompt is
available via `experiments.one.run.instructions()`. The profile and
[settings](../../characters/one/settings.json) live separately from Zero's
fixed-graph dialogue simulator. The thresholds are initial heuristics.
Negation and quantity changes can flag potential conflicts between similar
texts. They cannot establish which claim is true. The strongest active
conflict gets a recall slot. Remaining slots are sampled without replacement
by activation, deterministically seeded per thought.

Run the offline checks with `python -m unittest tests.test_one`. Set
`ONE_BROWSER_TEST=1` to include the real Chromium test using fixture pages.
Teacher dispatch, review, training and the observer dashboard are future
milestones.
