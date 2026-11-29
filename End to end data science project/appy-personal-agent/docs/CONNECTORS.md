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

## Google (Gmail, and later Calendar and Drive)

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

To disconnect, remove Appy at <https://myaccount.google.com/permissions> and unset the
variables.

## Trying it without an account

`appy demo` loads a made-up user with a few days of mail. To point the mail features at
your own sample file instead, set `APPY_MAIL_FAKE` to a JSON list of messages:

```json
[{"id": "1", "sender": "Priya <priya@example.com>", "subject": "Q3 numbers",
  "received_at": "2026-10-01T08:00", "body": "Could you send them by 3pm?"}]
```
