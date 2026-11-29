"""The demo user's mailbox: a few days of made-up mail, dated relative to now."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

from appy.connectors.chat import ChatMessage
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
        MailMessage(
            id="demo-9",
            thread_id="t-9",
            sender="United Airlines <receipts@united.example>",
            to=(ME,),
            subject="Your trip confirmation: Austin to Chicago",
            received_at=ago(80),
            body="Thanks for flying with us. Confirmation number: K7QX2M",
            html=_flight_markup(now),
            labels=("CATEGORY_UPDATES",),
        ),
        MailMessage(
            id="demo-10",
            thread_id="t-10",
            sender="Hotel Lumen <stay@hotellumen.example>",
            to=(ME,),
            subject="Your reservation at Hotel Lumen Chicago",
            received_at=ago(78),
            body=(
                "Welcome to Hotel Lumen Chicago. Confirmation number: HL88231\n"
                f"Check-in: {_day(now, 9):%b %d, %Y} 3:00 PM\n"
                f"Check-out: {_day(now, 10):%b %d, %Y} 11:00 AM"
            ),
            labels=("CATEGORY_UPDATES",),
        ),
    ]


def _day(now: datetime, days: int) -> datetime:
    return (now + timedelta(days=days)).replace(hour=0, minute=0, second=0, microsecond=0)


def _flight_markup(now: datetime) -> str:
    """Two legs, Austin to Chicago and back, as airlines embed them for Gmail."""
    out_at = _day(now, 9).replace(hour=7, minute=15)
    back_at = _day(now, 11).replace(hour=18, minute=40)
    legs: list[dict[str, object]] = []
    for number, (origin, dest, leave, minutes) in enumerate(
        [("AUS", "ORD", out_at, 165), ("ORD", "AUS", back_at, 170)]
    ):
        arrive = leave + timedelta(minutes=minutes)
        legs.append(
            {
                "@type": "FlightReservation",
                "reservationNumber": "K7QX2M",
                "reservationFor": {
                    "@type": "Flight",
                    "flightNumber": str(1442 + number),
                    "airline": {"@type": "Airline", "name": "United", "iataCode": "UA"},
                    "departureAirport": {"@type": "Airport", "iataCode": origin},
                    "arrivalAirport": {"@type": "Airport", "iataCode": dest},
                    "departureTime": leave.isoformat(timespec="minutes"),
                    "arrivalTime": arrive.isoformat(timespec="minutes"),
                },
            }
        )
    return f'<script type="application/ld+json">{json.dumps(legs)}</script>'


def demo_chat(now: datetime) -> list[ChatMessage]:
    """A little Slack history for the demo user."""

    def ago(hours: float) -> datetime:
        return now - timedelta(hours=hours)

    return [
        ChatMessage(
            "C0DATA01:1",
            "slack",
            "C0DATA01",
            "data-team",
            "Priya Raman",
            "Board deck is due tonight. Alex, can you drop the churn chart in the deck folder?",
            ago(1.5),
        ),
        ChatMessage(
            "C0DATA01:2",
            "slack",
            "C0DATA01",
            "data-team",
            "Jordan Lee",
            "Retention dashboard looks great, thanks for the walkthrough!",
            ago(26),
        ),
        ChatMessage(
            "D0SAM001:1",
            "slack",
            "D0SAM001",
            "direct message",
            "Sam",
            "Thai place on Saturday at 7? I'll book if you're in.",
            ago(4),
        ),
    ]
