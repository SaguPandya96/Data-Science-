from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import pytest

from appy import receipts
from appy.cli import main
from appy.connectors.mail import MailMessage, store
from appy.db import connect
from appy.memory.store import MemoryStore
from appy.structured import json_ld
from appy.tools.registry import ToolContext
from fakes import full_toolbox

NOW = datetime(2026, 10, 1, 9, 0)


def mail(id: str, subject: str, body: str, sender: str = "Shop <orders@shop.example>", **kw):  # type: ignore[no-untyped-def]
    return MailMessage(
        id=id,
        thread_id=id,
        sender=sender,
        to=("me@example.com",),
        subject=subject,
        received_at=NOW - timedelta(days=kw.pop("days_ago", 1)),
        body=body,
        **kw,
    )


ORDER = (
    '<html><script type="application/ld+json">{"@context":"http://schema.org","@graph":['
    '{"@type":"Order","seller":{"@type":"Organization","name":"Whole Foods Market"},'
    '"orderDate":"2026-09-28T18:02:00","acceptedOffer":[],"price":"86.15",'
    '"priceCurrency":"usd"}]}</script></html>'
)


def test_json_ld_wins_and_is_flattened() -> None:
    assert json_ld('<script type="application/ld+json">[{"@type":"A"},{"@type":"B"}]</script>') == [
        {"@type": "A"},
        {"@type": "B"},
    ]
    assert json_ld('<script type="application/ld+json">{not json</script>') == []
    found = receipts.extract(mail("m", "Your order", "Total: $1.00", html=ORDER))
    assert found == receipts.Receipt(
        "Whole Foods Market", 8615, "USD", date(2026, 9, 28), "groceries", "m"
    )


@pytest.mark.parametrize(
    ("subject", "body", "cents", "currency"),
    [
        ("Your receipt", "Subtotal: $40.00\nTax $2.10\nTotal: $42.10", 4210, "USD"),
        ("Payment received", "Amount paid: €1,250.00 for October", 125000, "EUR"),
        ("Invoice INV-7", "Amount due £19.99", 1999, "GBP"),
        ("Order confirmed", "Grand total ₹2,340", 234000, "INR"),
        ("Order confirmed", "Grand Total: Rs. 499", 49900, "INR"),
        ("Your refund", "Refund amount: $15.00 back to your card", -1500, "USD"),
    ],
)
def test_labelled_totals(subject: str, body: str, cents: int, currency: str) -> None:
    found = receipts.extract(mail("r", subject, body))
    assert found is not None
    assert (found.amount_cents, found.currency) == (cents, currency)


def test_not_receipts() -> None:
    assert receipts.extract(mail("a", "Big sale!", "Everything $10 off today")) is None
    assert receipts.extract(mail("b", "Lunch?", "Total: $12 if we split it")) is None
    assert receipts.extract(mail("c", "Your order", "Thanks for shopping with us.")) is None


def test_merchant_and_category() -> None:
    lyft = receipts.extract(
        mail(
            "l",
            "Your ride receipt",
            "Total charged: $18.40",
            "Lyft Receipts <no-reply@lyft.example>",
        )
    )
    assert lyft is not None and (lyft.merchant, lyft.category) == ("Lyft", "transport")
    bare = receipts.extract(mail("x", "Receipt", "Total $5.00", "billing@acme-widgets.example"))
    assert bare is not None and bare.merchant == "Acme-Widgets"
    assert receipts.category_for("Zomato") == "food"
    assert receipts.category_for("Mystery Co") == "other"


def test_scan_summary_and_learned_categories(conn, clock) -> None:
    store(
        conn,
        [
            mail("1", "Receipt", "Total: $10.00", "Corner Store <r@corner.example>"),
            mail("2", "Receipt", "Total: $5.50", "Corner Store <r@corner.example>", days_ago=2),
            mail("3", "Receipt", "Total: €8.00", "Café Rive <r@rive.example>"),
            mail("4", "Receipt", "Total: $99.00", days_ago=40),
            mail("5", "Hello", "no money here"),
        ],
        clock,
    )
    assert receipts.scan(conn, NOW) == 4
    assert receipts.scan(conn, NOW) == 0
    summary = receipts.summary(conn, "2026-09")
    assert summary["count"] == 3
    assert summary["currencies"]["USD"]["total"] == "15.50"
    assert summary["currencies"]["EUR"]["by_category"] == {"food": "8.00"}
    corner = next(e for e in receipts.listing(conn) if e["merchant"] == "Corner Store")
    assert corner["category"] == "shopping"
    assert receipts.set_category(conn, corner["id"], "groceries", NOW) == "Corner Store"
    assert {e["category"] for e in receipts.listing(conn) if e["merchant"] == "Corner Store"} == {
        "groceries"
    }
    store(conn, [mail("6", "Receipt", "Total: $3.00", "Corner Store <r@corner.example>")], clock)
    receipts.scan(conn, NOW)
    assert receipts.listing(conn, limit=1)[0]["category"] == "groceries"
    with pytest.raises(ValueError):
        receipts.set_category(conn, corner["id"], "fun", NOW)
    with pytest.raises(KeyError):
        receipts.set_category(conn, 999, "food", NOW)


def test_tools(conn, clock) -> None:
    box = full_toolbox(ToolContext(conn, clock, MemoryStore(conn, clock), "t"))

    def run(name: str, **args):  # type: ignore[no-untyped-def]
        result = box.run("t", name, args)
        assert not result.is_error, result.output
        return json.loads(result.output)

    assert (
        run("expense_add", merchant="Farmers market", amount="23.40", category="groceries")["id"]
        == 1
    )
    assert (
        run("expense_add", merchant="Taxi", amount="-5", currency="eur", spent_on="2026-09-02")[
            "id"
        ]
        == 2
    )
    assert box.run("t", "expense_add", {"merchant": "x", "amount": "lots"}).is_error
    assert box.run("t", "expense_add", {"merchant": "x", "amount": "1", "category": "fun"}).is_error
    assert box.run("t", "expense_summary", {"month": "October"}).is_error
    assert run("expense_summary")["currencies"]["USD"]["total"] == "23.40"
    assert run("expense_list", month="2026-09")[0]["amount"] == "-5.00"
    assert run("expense_categorize", id=1, category="food")["merchant"] == "Farmers market"
    assert run("expenses_scan_mail") == {"added": 0}


def test_cli(tmp_path, capsys) -> None:
    db = str(tmp_path / "a.db")
    connect(db).close()
    assert main(["--db", db, "expenses", "--scan", "--month", "2026-10"]) == 0
    assert "No expenses for 2026-10" in capsys.readouterr().out
