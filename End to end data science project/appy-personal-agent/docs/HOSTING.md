# Sharing Appy with testers

`appy web --hosted` runs the web app as a test server you can put online and share as a
link. Nobody installs anything: testers open the link on a phone or a laptop.

- **Each tester gets their own made-up user.** The first time a browser opens the link it
  gets a random id in a cookie and its own copy of the demo user (the same one as
  `appy web --demo`), in its own database and outbox folder. Testers never see each
  other's data, and **Settings → Start over** gives a fresh copy.
- **Nothing is connected.** No Gmail, calendar, Slack or documents, whatever is set on the
  server, and approving a draft writes it to that tester's outbox folder. Nothing is sent.
- **Chat runs on Groq with each tester's own free key.** Groq's free plan has a daily
  limit per key, which one shared key would use up quickly. A tester pastes their key in
  **Chat** or **Settings**; it is kept in their browser only and sent with each chat
  message over HTTPS. The server uses it for that one reply and never stores or logs it.
- **Optional invite link.** Set `APPY_INVITE` and only people with
  `https://<your-address>/?key=<invite>` can open it.

## Put it on Render's free plan

Render's free web service needs no card. It runs this server as it is.

1. Sign up at [render.com](https://render.com) with GitHub, and allow it to read this
   repository.
2. **New → Web Service**, pick this repository, then fill in:

   | Setting | Value |
   | --- | --- |
   | Root Directory | `End to end data science project/appy-personal-agent` |
   | Runtime | Python 3 |
   | Build Command | `pip install .` |
   | Start Command | `appy web --hosted` |
   | Instance Type | Free |

3. Optional, under **Environment**: `APPY_INVITE` (an invite code of your choice),
   `APPY_MAX_TESTERS` (default 50), `APPY_GROQ_MODEL` (default `openai/gpt-oss-20b`).
4. **Deploy.** The address is shown at the top, such as `https://appy-xxxx.onrender.com`.
   Share it (with `?key=<invite>` if you set one).

`pip install .` leaves out the optional embedding models, so memory search uses BM25,
which keeps the server well inside the free plan's 512 MB. The project's
`.python-version` asks Render for Python 3.13, the newest version CI tests.

## What testers do

1. Open the link. Appy opens on **Today** for their own made-up user.
2. Get a free Groq key (no card): sign up at [console.groq.com/keys](https://console.groq.com/keys)
   and choose **Create API Key**.
3. Open **Chat**, paste the key, and talk to Appy. Try the approvals, inbox, to-dos,
   calendar, money and trips screens too; none of them need the key.

## Limits of the free plan

- **It sleeps.** After 15 minutes with no visitors the server stops, and the next visit
  waits about a minute while it starts again.
- **It forgets.** The free disk is wiped when the server restarts or sleeps, so a tester
  who comes back later gets a fresh demo user. Fine for trying it out, not for real data.
- **750 hours a month** across your Render workspace; one server running all month uses
  about 744.
- **Groq's limits are per tester.** On the free plan a key allows about 30 requests a
  minute and 1,000 a day for `openai/gpt-oss-20b` (one chat message can take a few). When
  a tester's limit runs out, Appy says so in the chat.
- **Up to 50 testers at once** (`APPY_MAX_TESTERS`); past that the copy used least
  recently is deleted.
- **Anyone with the address can use it** unless `APPY_INVITE` is set. They spend their
  own Groq key, not yours, and see only their own made-up user.

## Try it on your computer first

```bash
python -m pip install -e .
PORT=8765 appy web --hosted
```

Then open `http://localhost:8765/` in Chrome or Firefox (both keep the `Secure` cookie on
`localhost`). Each private window is a new tester.
