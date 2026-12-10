# The web app

`appy web` serves Appy as a web app from your own computer. It is one page of plain
JavaScript and CSS with no build step and nothing loaded from other sites. It works on a
phone as well as a laptop, follows your system's light or dark mode (or the one you pick),
and works with a keyboard and a screen reader.

```bash
python -m pip install -e .
appy web --demo --open      # a made-up user, in ~/.appy/demo.db
appy web                    # your own data, in ~/.appy/appy.db (or APPY_DB)
```

| Option | What it does |
| --- | --- |
| `--demo` | Loads the made-up user into `~/.appy/demo.db` (or the `--db` you give) the first time. |
| `--open` | Opens the page in your browser. |
| `--port 8765` | The port to listen on. |
| `--host 0.0.0.0` | Listens on your network so a phone on the same Wi-Fi can use it (see below). |
| `--provider groq`, `--provider ollama` | Chat with a free open model, on Groq (needs `GROQ_API_KEY`) or on this computer, instead of Claude (see the README). |
| `--model`, `--effort` | The model and effort for chat, as in `appy chat`. |
| `--hosted` | The test server for sharing a link: a made-up user per visitor, chat on their own Groq key. See [HOSTING.md](HOSTING.md). |

Chat needs `ANTHROPIC_API_KEY`, `--provider groq` with `GROQ_API_KEY`, or `--provider ollama`
with Ollama running and the model pulled. Everything else, including approvals, works without either.
Connections (Gmail, Google Calendar, Slack, documents) are turned on the same way as for the
command line; see [CONNECTORS.md](CONNECTORS.md). **Sync** at the top of the page reads
what is connected, then scans your mail again for promises, receipts and bookings.

## Screens

- **Today**: a greeting and the counts that matter (approvals waiting, mail that needs you,
  overdue and due today), the day's schedule, calendar clashes, the people you owe or wait
  on, tasks, and goals that have gone quiet.
- **Chat**: talk to Appy. Anything it wants to send shows up as a link to Approvals. The
  conversation is kept for the browser tab, and "Start a new conversation" clears it.
- **Approvals**: every email, Slack or WhatsApp message and calendar invite Appy has drafted,
  shown in full with who it goes to and what approving will do (with no accounts connected,
  it is written to the outbox folder and nothing is sent). Edit an email before you approve
  it, and Appy learns your writing style from the edit. Approve and Reject both ask first.
- **Inbox**: recent mail sorted into urgent, needs you, FYI and ignore, each with the reason.
  Open a message to read it and move it to another label, for this message or for everything
  from that sender. The Slack tab shows synced Slack messages.
- **To-dos**: add a task, reminder or promise in plain words ("friday 3pm"), and tick things
  off. "You owe" and "Waiting on" come from your mail and from what you add.
- **Calendar**: the next seven days, and good times to meet (30 or 60 minutes) inside your
  working hours.
- **Weekly review**: what got done, what slipped, goal progress, who you are waiting on,
  what is coming, and Appy's three picks to focus on.
- **Money**: spending from receipt emails by month, by category and merchant, with the
  change from last month.
- **Trips**: each trip from your booking confirmations, day by day, with warnings such as
  "no hotel booked for the night of Wed Dec 09".
- **Notes & docs**: search your notes and any connected folder, Notion or Google Drive.
- **Settings**: theme, which connections are on, your email and working hours, the people
  whose mail always comes first, what Appy has learned about your writing, and every memory,
  each of which you can make it forget.

On a phone the five main screens sit in a bar at the bottom and the rest are under
**More**. On a wider screen they are in a sidebar.

## Using it from your phone

```bash
appy web --host 0.0.0.0
```

This prints a link such as `http://192.168.1.20:8765/?key=...`. Open it on a phone on the
same network once; the key is then kept as a cookie and the address can be bookmarked or
added to the home screen. Anyone with that link can use Appy while it runs, so keep it
private and stop the server (Ctrl+C) when you are done. The traffic is plain HTTP on your
local network, so use it on a network you trust.

## How it is kept safe

- It listens on `127.0.0.1` by default, so only this computer can reach it.
- It answers only requests addressed to its own host name, so a web page on another site
  cannot reach it through DNS rebinding.
- Every change (approving, editing, adding a task) must be JSON, come from the app's own page
  and carry a token that is made fresh each time the server starts. Another site cannot
  submit a form to it.
- On the network, every request also needs the access key, which is kept in an HttpOnly,
  SameSite=Strict cookie.
- The page allows no inline scripts and loads nothing from other sites (a strict
  Content-Security-Policy), cannot be framed, and sends no referrer.
- Mail, chat and document text is always shown as text, never as HTML, so a message cannot
  run code in the page.
- Nothing leaves Appy without an approval, exactly as on the command line.

## For developers

`src/appy/web/api.py` holds every route as a plain method, so `tests/test_web.py` tests the
API without a socket and then the server's checks over real HTTP. The page is in
`src/appy/web/static/`: `index.html` (the shell and an icon sprite), `app.css` (design tokens
for light and dark, then components) and `app.js` (a small router and one function per
screen). There is nothing to build; edit and reload.
