"""Expenses from email receipts: who was paid, how much, when, and what for.

``extract`` reads one message. It trusts schema.org ``Order`` / ``Invoice`` markup when a
shop includes it, and otherwise looks for a labelled total ("Total: $42.10", "Amount
paid", "Grand total") in a message that reads like a receipt. A bare price in a marketing
mail is not an expense, so a message without one of those labels is skipped. Refunds
count as negative amounts. Amounts are kept in cents, so totals never drift.

Categories come from the merchant's name with a short keyword list; the user can change
any of them, and the change sticks to that merchant for later receipts.
"""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from email.utils import parseaddr
from typing import Any

from appy.connectors.mail import MailMessage, cached
from appy.structured import json_ld, text, types

CATEGORIES = (
    "food",
    "groceries",
    "transport",
    "travel",
    "shopping",
    "subscriptions",
    "utilities",
    "health",
    "other",
)
_MERCHANT_CATEGORY = [
    ("food", r"uber ?eats|doordash|grubhub|deliveroo|swiggy|zomato|restaurant|cafe|coffee|pizza"),
    ("groceries", r"instacart|whole foods|trader joe|kroger|safeway|tesco|bigbasket|grocer"),
    ("transport", r"\buber\b|lyft|ola\b|transit|metro|parking|shell|chevron|fuel"),
    ("travel", r"airline|airways|air\b|delta|united|jetblue|indigo|hotel|airbnb|booking\.com"),
    ("subscriptions", r"netflix|spotify|apple|google one|icloud|youtube|adobe|github|notion"),
    ("utilities", r"electric|energy|water|internet|comcast|verizon|at&t|t-mobile|jio|airtel"),
    ("health", r"pharmacy|cvs|walgreens|clinic|dental|health"),
    ("shopping", r"amazon|target|walmart|ebay|etsy|ikea|flipkart|best buy|store|shop"),
]
_RECEIPTISH = re.compile(
    r"\b(receipt|order|invoice|payment|purchase|paid|charged|billing|subscription|refund)\b",
    re.IGNORECASE,
)
_SYMBOL = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "rs": "INR", "rs.": "INR"}
_MONEY = (
    r"(?P<cur>[$€£₹]|rs\.?|usd|eur|gbp|inr|cad|aud)\s?(?P<num>\d{1,3}(?:[,\d]{0,12})(?:\.\d{2})?)"
)
_TOTAL = re.compile(
    r"\b(?:grand total|order total|total charged|total paid|amount paid|amount charged|"
    r"amount due|total due|total|you paid|charged|refund(?:ed)?(?: amount)?)\b[^\n\d$€£₹]{0,20}"
    + _MONEY,
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Receipt:
    merchant: str
    amount_cents: int
    currency: str
    spent_on: date
    category: str
    message_id: str | None = None

    @property
    def amount(self) -> Decimal:
        return Decimal(self.amount_cents) / 100

    def as_dict(self) -> dict[str, Any]:
        return {
            "merchant": self.merchant,
            "amount": f"{self.amount:.2f}",
            "currency": self.currency,
            "spent_on": self.spent_on.isoformat(),
            "category": self.category,
            "message_id": self.message_id,
        }


def category_for(merchant: str) -> str:
    # "Café" should match "cafe": drop accents before matching.
    name = "".join(
        c for c in unicodedata.normalize("NFKD", merchant.lower()) if not unicodedata.combining(c)
    )
    for category, pattern in _MERCHANT_CATEGORY:
        if re.search(pattern, name):
            return category
    return "other"


def _cents(number: str) -> int | None:
    try:
        value = Decimal(number.replace(",", ""))
    except InvalidOperation:
        return None
    return int((value * 100).to_integral_value())


def cents_of(amount: str) -> int:
    """Cents from text like "12.50" or "-3", for amounts the user gives by hand."""
    cents = _cents(amount.strip().lstrip("$€£₹"))
    if cents is None or cents == 0 or abs(cents) > 10_000_000_00:
        raise ValueError(f"amount {amount!r} is not a sensible number like 12.50")
    return cents


def _currency(symbol: str) -> str:
    symbol = symbol.lower()
    return _SYMBOL.get(symbol, symbol.upper())


def _merchant(message: MailMessage) -> str:
    name = parseaddr(message.sender)[0].strip()
    if name:
        return (
            re.sub(r"\s*(receipts?|orders?|billing|payments?|no-?reply)\s*$", "", name, flags=re.I)
            or name
        )
    domain = message.sender_address.rsplit("@", 1)[-1]
    return domain.split(".")[-2].title() if "." in domain else domain


def _from_markup(message: MailMessage) -> Receipt | None:
    for item in json_ld(message.html):
        if not types(item) & {"Order", "Invoice"}:
            continue
        price: Any = item.get("price") or item.get("totalPaymentDue") or item.get("totalPrice")
        currency = item.get("priceCurrency")
        if isinstance(price, dict):  # PriceSpecification / MonetaryAmount
            currency = price.get("priceCurrency") or price.get("currency") or currency
            price = price.get("price") or price.get("value")
        if price is None:
            continue
        cents = _cents(str(price))
        if cents is None:
            continue
        merchant = text(item.get("seller") or item.get("merchant") or item.get("provider"))
        merchant = merchant or _merchant(message)
        when = str(item.get("orderDate") or item.get("paymentDueDate") or "")[:10]
        try:
            spent = date.fromisoformat(when)
        except ValueError:
            spent = message.received_at.date()
        return Receipt(
            merchant,
            cents,
            str(currency or "USD").upper(),
            spent,
            category_for(merchant),
            message.id,
        )
    return None


def extract(message: MailMessage) -> Receipt | None:
    """The expense in a receipt email, or None when the message isn't one."""
    found = _from_markup(message)
    if found:
        return found
    if not _RECEIPTISH.search(f"{message.subject}\n{message.body[:400]}"):
        return None
    match = _TOTAL.search(message.body)
    if not match:
        return None
    cents = _cents(match.group("num"))
    if not cents:
        return None
    if re.search(r"\brefund", f"{message.subject} {match.group(0)}", re.IGNORECASE):
        cents = -cents
    merchant = _merchant(message)
    return Receipt(
        merchant,
        cents,
        _currency(match.group("cur")),
        message.received_at.date(),
        category_for(merchant),
        message.id,
    )


# --- storing -----------------------------------------------------------------------------


def _learned_category(conn: sqlite3.Connection, merchant: str) -> str | None:
    row = conn.execute(
        "SELECT category FROM expense_categories WHERE merchant = ?", (merchant.lower(),)
    ).fetchone()
    return str(row["category"]) if row else None


def save(
    conn: sqlite3.Connection, receipt: Receipt, now: datetime, source: str = "mail"
) -> int | None:
    category = _learned_category(conn, receipt.merchant) or receipt.category
    with conn:
        cursor = conn.execute(
            "INSERT OR IGNORE INTO expenses (message_id, merchant, amount_cents, currency,"
            " spent_on, category, source, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                receipt.message_id,
                receipt.merchant,
                receipt.amount_cents,
                receipt.currency,
                receipt.spent_on.isoformat(),
                category,
                source,
                now.isoformat(),
            ),
        )
    return int(cursor.lastrowid or 0) if cursor.rowcount else None


def scan(conn: sqlite3.Connection, now: datetime, since: datetime | None = None) -> int:
    """Record every receipt in the synced mail; returns how many were new."""
    added = 0
    for message in cached(conn, direction="in", since=since, limit=2000):
        receipt = extract(message)
        if receipt and save(conn, receipt, now):
            added += 1
    return added


def set_category(conn: sqlite3.Connection, expense_id: int, category: str, now: datetime) -> str:
    """Change one expense's category, and remember it for that merchant."""
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {', '.join(CATEGORIES)}")
    row = conn.execute("SELECT merchant FROM expenses WHERE id = ?", (expense_id,)).fetchone()
    if row is None:
        raise KeyError(f"no expense #{expense_id}")
    with conn:
        conn.execute(
            "UPDATE expenses SET category = ? WHERE merchant = ? COLLATE NOCASE",
            (category, row["merchant"]),
        )
        conn.execute(
            "INSERT INTO expense_categories (merchant, category, set_at) VALUES (?, ?, ?)"
            " ON CONFLICT(merchant) DO UPDATE SET category = excluded.category,"
            " set_at = excluded.set_at",
            (row["merchant"].lower(), category, now.isoformat()),
        )
    return str(row["merchant"])


def listing(
    conn: sqlite3.Connection, month: str | None = None, limit: int = 100
) -> list[dict[str, Any]]:
    sql = "SELECT * FROM expenses"
    params: list[Any] = []
    if month:
        sql += " WHERE substr(spent_on, 1, 7) = ?"
        params.append(month)
    sql += " ORDER BY spent_on DESC, id DESC LIMIT ?"
    params.append(limit)
    return [
        {
            "id": r["id"],
            "merchant": r["merchant"],
            "amount": f"{Decimal(r['amount_cents']) / 100:.2f}",
            "currency": r["currency"],
            "spent_on": r["spent_on"],
            "category": r["category"],
            "source": r["source"],
        }
        for r in conn.execute(sql, params)
    ]


def summary(conn: sqlite3.Connection, month: str) -> dict[str, Any]:
    """Totals for one month (YYYY-MM) by currency and category, and the top merchants."""
    rows = list(
        conn.execute(
            "SELECT currency, category, merchant, SUM(amount_cents) AS cents, COUNT(*) AS n"
            " FROM expenses WHERE substr(spent_on, 1, 7) = ?"
            " GROUP BY currency, category, merchant",
            (month,),
        )
    )
    by_currency: dict[str, dict[str, Any]] = {}
    for r in rows:
        bucket = by_currency.setdefault(
            r["currency"], {"total": 0, "categories": {}, "merchants": {}}
        )
        bucket["total"] += r["cents"]
        bucket["categories"][r["category"]] = (
            bucket["categories"].get(r["category"], 0) + r["cents"]
        )
        bucket["merchants"][r["merchant"]] = bucket["merchants"].get(r["merchant"], 0) + r["cents"]

    def money(cents: int) -> str:
        return f"{Decimal(cents) / 100:.2f}"

    return {
        "month": month,
        "count": sum(r["n"] for r in rows),
        "currencies": {
            currency: {
                "total": money(b["total"]),
                "by_category": {
                    k: money(v) for k, v in sorted(b["categories"].items(), key=lambda kv: -kv[1])
                },
                "top_merchants": [
                    {"merchant": k, "total": money(v)}
                    for k, v in sorted(b["merchants"].items(), key=lambda kv: -kv[1])[:5]
                ],
            }
            for currency, b in by_currency.items()
        },
    }
