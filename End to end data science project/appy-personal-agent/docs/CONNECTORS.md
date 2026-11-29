# Connecting Appy to your accounts

Every connection is **off until you turn it on**, and the defaults keep everything on your
machine. Nothing Appy reads is ever treated as an instruction, and anything that reaches
another person still waits in the approval queue for your yes (`appy approvals`, or the
Approvals page in the web app).

Settings are environment variables named `APPY_<NAME>`. (The old `KEEL_<NAME>` names still
work.) Keep them out of the repository: put them in your shell profile or a local `.env`
file that git ignores. `appy connections` shows what is on.

| Connection | Turn it on with | What it can do |
|---|---|---|
| Gmail (read) | Google keys + `APPY_GMAIL=1` | sync and search your mail |
| Gmail (send) | the above + `APPY_GMAIL_SEND=1` | send the emails you approve |
| Sample mailbox | `APPY_MAIL_FAKE=path/to/mail.json` | try the mail features without an account |
| Google Calendar | Google keys + `APPY_GOOGLE_CALENDAR=1` | sync events, send the invites you approve |

## Google (Gmail, Calendar and Drive)

Appy signs in with an OAuth client that you own, so your mail is never shared with anyone
else's app.

1. In the [Google Cloud console](https://console.cloud.google.com/), create a project.
2. Under **APIs & Services > Library**, enable the **Gmail API** (and the Google Calendar
   API and Google Drive API if you plan to use them).
3. Under **OAuth consent screen**, choose **External**, fill in the app name, and add your
   own address as a **test user**. Testing mode is fine for personal use.
4. Under **Credentials > Create credentials > OAuth client ID**, choose **Desktop app**.
   Copy the client ID and client secret.
5. Set them and sign in once:

   ```bash
   export APPY_GOOGLE_CLIENT_ID="…apps.googleusercontent.com"
   export APPY_GOOGLE_CLIENT_SECRET="…"
   appy connect google --services gmail
   ```

   A browser opens for Google's sign-in. Appy listens on `127.0.0.1` for the reply and
   prints a refresh token. Store it as `APPY_GOOGLE_REFRESH_TOKEN`. Appy never writes it
   to disk.
6. Turn on reading, and sending if you want it:

   ```bash
   export APPY_GMAIL=1          # sync and search mail (gmail.readonly)
   export APPY_GMAIL_SEND=1     # send emails you approve (gmail.send)
   appy mail-sync               # copies the last 14 days into Appy
   appy inbox
   ```

Without `APPY_GMAIL_SEND`, approved emails are still written to `~/.appy/outbox` as .eml
files and nothing is sent. Replies drafted with `reply_to_message_id` go out in the
original thread, with the `In-Reply-To` and `References` headers set.

### Google Calendar

Sign in with the calendar scope (`appy connect google --services gmail,calendar`), then:

```bash
export APPY_GOOGLE_CALENDAR=1
export APPY_CALENDAR_ID=primary     # or another calendar's ID from its settings page
appy calendar-sync --days 14        # copies events into Appy's calendar
appy slots 30                       # suggests good times for a 30-minute meeting
```

Appy's own calendar stays the one its tools read, so conflict checks and free-time search
work the same with or without Google. A sync also removes events you deleted in Google.
Meetings with guests are created only through an approval (`calendar_invite`). Without
Google, an approved invite is added to Appy's calendar and written to the outbox as an
.ics file you can attach to an email yourself.

Suggestions use your working hours and a buffer around other meetings:
`appy set work_start_hour 10`, `appy set work_end_hour 18`,
`appy set meeting_buffer_minutes 15`.

To disconnect, remove Appy at <https://myaccount.google.com/permissions> and unset the
variables.

## Documents and notes

Appy answers questions from your own documents (`appy ask`, or just ask in chat). It keeps
a local copy and searches that, so nothing is sent anywhere when you ask. Connect any of:

| Source | Settings | Notes |
| --- | --- | --- |
| A folder | `APPY_DOCS_FOLDER=~/Notes` | `.md`, `.txt`, `.html` and similar; hidden folders such as `.obsidian` are skipped. An Obsidian vault works as it is. |
| Notion | `APPY_NOTION_TOKEN=secret_...` | Create an internal integration at <https://www.notion.so/my-integrations> (read content only), then share each page or teamspace with it from the page's `...` menu > Connections. Appy sees only pages you share. |
| Google Drive | `APPY_GOOGLE_DRIVE=1` and the Google keys above | Reads Google Docs with the `drive.readonly` scope. Run `appy connect google --services drive` (or include `drive` with the others) so the refresh token covers it. |

```bash
appy docs-sync                         # copy or refresh the documents
appy ask how often are laptops replaced
```

`appy ask` prints the best passages with no model call. In chat, the agent uses the
`docs_search` tool, answers from the passages and names the document. Appy's own notes are
searched too.

## Slack

Appy reads recent messages from the channels you pick, and sends a Slack message only
after you approve it.

1. Create an app at <https://api.slack.com/apps> > Create New App > From scratch.
2. Under OAuth & Permissions, add these **User Token Scopes** (so Appy reads and writes
   as you): `channels:history`, `groups:history`, `im:history`, `mpim:history`,
   `channels:read`, `groups:read`, `im:read`, `users:read`, and `chat:write` if you want
   approved messages sent.
3. Install the app to your workspace and copy the User OAuth Token (`xoxp-...`).

```bash
export APPY_SLACK_TOKEN=xoxp-...
export APPY_SLACK_CHANNELS=C0123ABCD,D0456EFGH   # optional; default: your DMs and private channels
export APPY_SLACK_SEND=1                          # optional; without it approved messages go to the outbox
appy chat-sync --hours 48
appy chats --query deck
```

A channel's ID is at the bottom of its details panel in Slack.

## WhatsApp

WhatsApp is send-only. Appy uses the WhatsApp Business Cloud API, which delivers incoming
messages to a public webhook that a local app can't receive, and it can only start a
conversation with an approved template; free-form text works within 24 hours of the
other person's last message to you.

1. Create a Meta developer app with the WhatsApp product at
   <https://developers.facebook.com/apps>, and add your number.
2. Copy the phone number ID and a permanent access token (a System User token).

```bash
export APPY_WHATSAPP_TOKEN=...
export APPY_WHATSAPP_PHONE_ID=1234567890
export APPY_WHATSAPP_SEND=1      # without it approved messages go to the outbox
```

Every Slack or WhatsApp message goes through an approval (`chat_send`); `appy approve ID`
shows the whole message before it asks.

## Trying it without an account

`appy demo` loads a made-up user with a few days of mail. To point the mail features at
your own sample file instead, set `APPY_MAIL_FAKE` to a JSON list of messages:

```json
[{"id": "1", "sender": "Priya <priya@example.com>", "subject": "Q3 numbers",
  "received_at": "2026-10-01T08:00", "body": "Could you send them by 3pm?"}]
```

`APPY_CHAT_FAKE` does the same for Slack, with `id`, `sender`, `text`, `sent_at` and
optionally `channel` and `channel_name` per message.
