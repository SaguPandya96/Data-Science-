from __future__ import annotations

import json
from datetime import datetime, timedelta

from appy import travel
from appy.cli import main
from appy.connectors.mail import MailMessage, store
from appy.db import connect
from appy.memory.store import MemoryStore
from appy.tools.registry import ToolContext
from fakes import full_toolbox

NOW = datetime(2026, 10, 1, 9, 0)


def mail(id: str, subject: str, body: str = "", html: str = "") -> MailMessage:
    return MailMessage(
        id=id,
        thread_id=id,
        sender="Travel <t@travel.example>",
        to=("me@example.com",),
        subject=subject,
        received_at=NOW - timedelta(days=1),
        body=body,
        html=html,
    )


def ld(*items: dict) -> str:  # type: ignore[type-arg]
    return f'<script type="application/ld+json">{json.dumps(list(items))}</script>'


FLIGHT = {
    "@type": "FlightReservation",
    "reservationNumber": "ABC123",
    "reservationFor": {
        "@type": "Flight",
        "flightNumber": "110",
        "airline": {"@type": "Airline", "name": "Delta", "iataCode": "DL"},
        "departureAirport": {"@type": "Airport", "iataCode": "JFK"},
        "arrivalAirport": {"@type": "Airport", "iataCode": "LIS"},
        "departureTime": "2026-10-14T19:05:00-04:00",
        "arrivalTime": "2026-10-15T07:10:00+01:00",
    },
}
HOTEL = {
    "@type": "LodgingReservation",
    "reservationNumber": "H-9",
    "reservationFor": {
        "@type": "LodgingBusiness",
        "name": "Casa do Rio",
        "address": {"@type": "PostalAddress", "addressLocality": "Lisbon"},
    },
    "checkinDate": "2026-10-15",
    "checkoutDate": "2026-10-17",
}


def test_markup_keeps_local_times() -> None:
    [flight] = travel.extract(mail("f", "Your flight", html=ld(FLIGHT)))
    assert flight.title == "DL110 JFK to LIS"
    assert flight.start == datetime(2026, 10, 14, 19, 5)  # as printed, at JFK
    assert flight.end == datetime(2026, 10, 15, 7, 10)
    assert (flight.confirmation, flight.provider) == ("ABC123", "Delta")
    [hotel] = travel.extract(mail("h", "Booked", html=ld(HOTEL)))
    assert (hotel.title, hotel.place) == ("Casa do Rio", "Lisbon")
    assert hotel.start == datetime(2026, 10, 15, 15, 0)  # a date alone: usual check-in
    assert hotel.end == datetime(2026, 10, 17, 11, 0)


def test_other_reservations_and_bad_markup() -> None:
    car = {
        "@type": "RentalCarReservation",
        "reservationFor": {"@type": "Car", "name": "Compact"},
        "pickupTime": "2026-10-15T09:00",
        "dropoffTime": "2026-10-16T18:00",
        "pickupLocation": {"@type": "Place", "name": "LIS airport"},
    }
    [booking] = travel.extract(mail("c", "Car", html=ld(car)))
    assert (booking.kind, booking.place) == ("car", "LIS airport")
    assert travel.extract(mail("x", "Hi", html=ld({"@type": "FlightReservation"}))) == []
    assert travel.extract(mail("y", "Sale on flights to LIS!", body="From $199")) == []


def test_text_fallback() -> None:
    [flight] = travel.extract(
        mail(
            "t",
            "Booking confirmed",
            "Confirmation code: QW4RTY\nFlight AA 2041, DFW to SFO\n"
            "Departs Oct 20, 2026 at 6:45 AM, arrives Oct 20, 2026 at 8:50 AM",
        )
    )
    assert flight.title == "AA2041 DFW to SFO"
    assert (flight.start, flight.end) == (
        datetime(2026, 10, 20, 6, 45),
        datetime(2026, 10, 20, 8, 50),
    )
    assert flight.confirmation == "QW4RTY"
    [hotel] = travel.extract(
        mail(
            "s",
            "Reservation",
            "Thanks for your stay at The Marlow.\nCheck-in: 20 Oct 2026\nCheck-out: 22 Oct 2026",
        )
    )
    assert (hotel.title, hotel.start, hotel.end) == (
        "The Marlow",
        datetime(2026, 10, 20, 15, 0),
        datetime(2026, 10, 22, 11, 0),
    )


def test_trips_plan_and_warnings(conn, clock) -> None:
    back = json.loads(json.dumps(FLIGHT))
    back["reservationFor"].update(
        flightNumber="111",
        departureAirport={"iataCode": "LIS"},
        arrivalAirport={"iataCode": "JFK"},
        departureTime="2026-10-18T10:00:00",
        arrivalTime="2026-10-18T13:00:00",
    )
    other = mail(
        "o", "Later", html=ld({**HOTEL, "checkinDate": "2026-12-01", "checkoutDate": "2026-12-02"})
    )
    store(
        conn,
        [mail("f", "Out", html=ld(FLIGHT, back)), mail("h", "Stay", html=ld(HOTEL)), other],
        clock,
    )
    with conn:
        conn.execute(
            "INSERT INTO events (title, start, end)"
            " VALUES ('Dentist', '2026-10-16T10:00', '2026-10-16T11:00')"
        )
    assert travel.scan(conn, NOW) == 4
    assert travel.scan(conn, NOW) == 0
    first, second = travel.trips(conn, NOW)
    assert first.destination == "LIS"
    assert (first.start, first.end) == (
        datetime(2026, 10, 14, 19, 5),
        datetime(2026, 10, 18, 13, 0),
    )
    assert [d["date"] for d in first.days] == [f"2026-10-{d}" for d in range(14, 19)]
    assert first.days[1]["items"][-1]["what"] == "Check in at Casa do Rio"
    assert first.warnings == [
        "Leave for JFK by Wed 17:05 (two hours before departure)",
        "No hotel booked for the night of Sat Oct 17",
        "Dentist (Fri 10:00) is on your calendar during the trip",
    ]
    assert second.destination == "Lisbon"
    assert travel.trips(conn, datetime(2026, 10, 20)) == [second]
    assert travel.to_calendar(conn, first) == 3
    assert travel.to_calendar(conn, first) == 0


def test_one_way_trip_warns_about_the_way_home(conn, clock) -> None:
    store(conn, [mail("f", "Out", html=ld(FLIGHT))], clock)
    travel.scan(conn, NOW)
    [trip] = travel.trips(conn, NOW)
    assert "No trip home to JFK found yet" in trip.warnings


def test_tools_and_cli(conn, clock, tmp_path, capsys) -> None:
    box = full_toolbox(ToolContext(conn, clock, MemoryStore(conn, clock), "t"))
    store(conn, [mail("f", "Out", html=ld(FLIGHT))], clock)
    assert json.loads(box.run("t", "travel_scan_mail", {}).output) == {"added": 1}
    out = json.loads(box.run("t", "trips", {}).output)
    assert out["untrusted_content"] is True
    assert out["trips"][0]["destination"] == "LIS"
    assert json.loads(box.run("t", "trip_to_calendar", {}).output) == {"added": 1}
    assert box.run("t", "trip_to_calendar", {"trip": 2}).is_error

    db = str(tmp_path / "a.db")
    connect(db).close()
    assert main(["--db", db, "trips", "--scan", "--calendar"]) == 0
    assert "No upcoming trips" in capsys.readouterr().out
