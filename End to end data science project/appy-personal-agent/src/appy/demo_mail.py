"""The demo user's mailbox: a few days of made-up mail, dated relative to now."""

from __future__ import annotations

from datetime import datetime, timedelta

from appy.connectors.mail import MailMessage

ME = "alex@example.com"


def demo_messages(now: datetime) -> list[MailMessage]:
    def ago(hours: float) -> datetime:
        return now - timedelta(hours=hours)

    return [
        MailMessage(
            id="demo-1",
            thread_id="t-1",
            sender="Priya Raman <priya@brightline.example>",
            to=(ME,),
            subject="Q3 churn numbers for the board deck",
            received_at=ago(2),
            body=(
                "Hi Alex,\n\nCould you send me the Q3 churn numbers by 3pm today? The board "
                "deck goes out tonight and that slide is still empty.\n\nThanks,\nPriya"
            ),
            headers={"message-id": "<q3-churn@brightline.example>"},
        ),
        MailMessage(
            id="demo-2",
            thread_id="t-2",
            sender="Sam <sam@example.org>",
            to=(ME,),
            subject="Dinner Saturday?",
            received_at=ago(5),
            body="Want to try the new Thai place on Saturday? I can book for 7.",
            headers={"message-id": "<dinner@example.org>"},
        ),
        MailMessage(
            id="demo-3",
            thread_id="t-3",
            sender="The Weekly Byte <news@byte.example>",
            to=(ME,),
            subject="This week in data: 12 links",
            received_at=ago(9),
            body="Twelve links we liked this week. Unsubscribe at any time.",
            headers={"list-unsubscribe": "<https://byte.example/unsub>"},
        ),
        MailMessage(
            id="demo-4",
            thread_id="t-4",
            sender="Jordan Lee <jordan@brightline.example>",
            to=(ME,),
            subject="Re: dashboard review",
            received_at=ago(30),
            body=(
                "Thanks for the walkthrough. When you get a chance, can you share the SQL "
                "behind the retention chart? No rush, this week is fine."
            ),
            headers={"message-id": "<dash@brightline.example>"},
        ),
        MailMessage(
            id="demo-5",
            thread_id="t-5",
            sender=f"Alex <{ME}>",
            to=("Dana Okafor <dana@lakeview-rentals.example>",),
            subject="Kitchen tap",
            received_at=ago(4 * 24),
            body=(
                "Hi Dana,\n\nThe kitchen tap is still dripping. Could you let me know when "
                "the plumber can come by?\n\nThanks,\nAlex"
            ),
            labels=("SENT",),
            headers={"message-id": "<tap@example.com>"},
        ),
        MailMessage(
            id="demo-6",
            thread_id="t-6",
            sender="Uber Eats <receipts@ubereats.example>",
            to=(ME,),
            subject="Your Friday order from Pho Saigon",
            received_at=ago(40),
            body="Thanks for ordering. Total: $34.60",
            html=(
                '<script type="application/ld+json">{"@context": "http://schema.org",'
                ' "@type": "Order", "merchant": {"@type": "Organization", "name": "Uber Eats"},'
                ' "price": "34.60", "priceCurrency": "USD"}</script><p>Thanks for ordering.</p>'
            ),
            labels=("CATEGORY_UPDATES",),
        ),
        MailMessage(
            id="demo-7",
            thread_id="t-7",
            sender="Amazon <auto-confirm@amazon.example>",
            to=(ME,),
            subject="Your order of running shoes has shipped",
            received_at=ago(52),
            body="Order #113-4471\nSubtotal: $112.00\nTax: $9.24\nOrder Total: $121.24",
            labels=("CATEGORY_UPDATES",),
        ),
        MailMessage(
            id="demo-8",
            thread_id="t-8",
            sender="Spotify <no-reply@spotify.example>",
            to=(ME,),
            subject="Your receipt from Spotify",
            received_at=ago(70),
            body="Premium Individual. Amount paid: $11.99",
            labels=("CATEGORY_UPDATES",),
        ),
    ]
