"""Build the train_bookings database from generated data.

    python -m fresh_eval.build_train_bookings

The stations are real. Everything else is invented: trains, timetables, passengers,
bookings and fares. The same seed always gives the same data.
"""

import math
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).parent / "database" / "train_bookings" / "train_bookings.sqlite"
SEED = 2026
N_PASSENGERS = 450
N_BOOKINGS = 1600
FIRST_DAY, LAST_DAY = date(2026, 1, 1), date(2026, 6, 30)

SCHEMA = """
CREATE TABLE stations (
    station_code TEXT PRIMARY KEY,
    station_name TEXT NOT NULL,
    city TEXT NOT NULL,
    state TEXT NOT NULL
);
CREATE TABLE trains (
    train_number INTEGER PRIMARY KEY,
    train_name TEXT NOT NULL,
    train_type TEXT NOT NULL,
    source_station TEXT NOT NULL REFERENCES stations(station_code),
    destination_station TEXT NOT NULL REFERENCES stations(station_code)
);
CREATE TABLE train_stops (
    train_number INTEGER NOT NULL REFERENCES trains(train_number),
    stop_number INTEGER NOT NULL,
    station_code TEXT NOT NULL REFERENCES stations(station_code),
    arrival_time TEXT,
    departure_time TEXT,
    day_number INTEGER NOT NULL,
    distance_km INTEGER NOT NULL,
    PRIMARY KEY (train_number, stop_number)
);
CREATE TABLE passengers (
    passenger_id INTEGER PRIMARY KEY,
    full_name TEXT NOT NULL,
    gender TEXT NOT NULL,
    age INTEGER NOT NULL,
    home_city TEXT NOT NULL
);
CREATE TABLE bookings (
    pnr INTEGER PRIMARY KEY,
    train_number INTEGER NOT NULL REFERENCES trains(train_number),
    from_station TEXT NOT NULL REFERENCES stations(station_code),
    to_station TEXT NOT NULL REFERENCES stations(station_code),
    booking_date TEXT NOT NULL,
    journey_date TEXT NOT NULL,
    travel_class TEXT NOT NULL,
    payment_mode TEXT NOT NULL,
    total_fare INTEGER NOT NULL
);
CREATE TABLE tickets (
    ticket_id INTEGER PRIMARY KEY,
    pnr INTEGER NOT NULL REFERENCES bookings(pnr),
    passenger_id INTEGER NOT NULL REFERENCES passengers(passenger_id),
    status TEXT NOT NULL,
    coach TEXT,
    seat_number INTEGER,
    fare INTEGER NOT NULL
);
CREATE TABLE cancellations (
    pnr INTEGER PRIMARY KEY REFERENCES bookings(pnr),
    cancelled_on TEXT NOT NULL,
    reason TEXT NOT NULL,
    refund_amount INTEGER NOT NULL
);
"""

# code: (name, city, state, latitude, longitude); the position is only used to work out distances
STATIONS = {
    "NDLS": ("New Delhi", "Delhi", "Delhi", 28.64, 77.22),
    "MMCT": ("Mumbai Central", "Mumbai", "Maharashtra", 18.97, 72.82),
    "CSMT": ("Chhatrapati Shivaji Maharaj Terminus", "Mumbai", "Maharashtra", 18.94, 72.84),
    "HWH": ("Howrah Junction", "Kolkata", "West Bengal", 22.58, 88.34),
    "MAS": ("Chennai Central", "Chennai", "Tamil Nadu", 13.08, 80.28),
    "SBC": ("KSR Bengaluru", "Bengaluru", "Karnataka", 12.98, 77.57),
    "SC": ("Secunderabad Junction", "Hyderabad", "Telangana", 17.43, 78.50),
    "PUNE": ("Pune Junction", "Pune", "Maharashtra", 18.53, 73.87),
    "ADI": ("Ahmedabad Junction", "Ahmedabad", "Gujarat", 23.03, 72.60),
    "JP": ("Jaipur Junction", "Jaipur", "Rajasthan", 26.92, 75.79),
    "LKO": ("Lucknow Charbagh", "Lucknow", "Uttar Pradesh", 26.83, 80.92),
    "CNB": ("Kanpur Central", "Kanpur", "Uttar Pradesh", 26.45, 80.35),
    "PRYJ": ("Prayagraj Junction", "Prayagraj", "Uttar Pradesh", 25.45, 81.83),
    "AGC": ("Agra Cantt", "Agra", "Uttar Pradesh", 27.16, 78.00),
    "PNBE": ("Patna Junction", "Patna", "Bihar", 25.60, 85.14),
    "BPL": ("Bhopal Junction", "Bhopal", "Madhya Pradesh", 23.27, 77.41),
    "NGP": ("Nagpur Junction", "Nagpur", "Maharashtra", 21.15, 79.09),
    "ST": ("Surat", "Surat", "Gujarat", 21.21, 72.84),
    "BRC": ("Vadodara Junction", "Vadodara", "Gujarat", 22.31, 73.18),
    "KOTA": ("Kota Junction", "Kota", "Rajasthan", 25.22, 75.88),
    "BZA": ("Vijayawada Junction", "Vijayawada", "Andhra Pradesh", 16.52, 80.62),
    "VSKP": ("Visakhapatnam Junction", "Visakhapatnam", "Andhra Pradesh", 17.72, 83.29),
    "BBS": ("Bhubaneswar", "Bhubaneswar", "Odisha", 20.27, 85.84),
    "ERS": ("Ernakulam Junction", "Kochi", "Kerala", 9.97, 76.29),
    "CBE": ("Coimbatore Junction", "Coimbatore", "Tamil Nadu", 11.00, 76.97),
    "MAO": ("Madgaon Junction", "Madgaon", "Goa", 15.27, 73.97),
    "NJP": ("New Jalpaiguri Junction", "Siliguri", "West Bengal", 26.68, 88.44),
    "GHY": ("Guwahati", "Guwahati", "Assam", 26.18, 91.75),
}

# (name, type, stops); every train also runs in the other direction
ROUTES = [
    ("Rajpath Rajdhani", "Rajdhani", "NDLS KOTA BRC ST MMCT"),
    ("Hooghly Rajdhani", "Rajdhani", "NDLS CNB PRYJ PNBE HWH"),
    ("Kaveri Rajdhani", "Rajdhani", "NDLS BPL NGP SC SBC"),
    ("Pink City Shatabdi", "Shatabdi", "NDLS JP"),
    ("Taj Shatabdi", "Shatabdi", "NDLS AGC BPL"),
    ("Awadh Shatabdi", "Shatabdi", "NDLS CNB LKO"),
    ("Sabarmati Shatabdi", "Shatabdi", "MMCT ST BRC ADI"),
    ("Nilgiri Shatabdi", "Shatabdi", "MAS CBE"),
    ("Grand Trunk Superfast", "Superfast", "NDLS AGC BPL NGP BZA MAS"),
    ("Coromandel Superfast", "Superfast", "HWH BBS VSKP BZA MAS"),
    ("Deccan Superfast", "Superfast", "CSMT PUNE SC"),
    ("Brahmaputra Superfast", "Superfast", "NDLS CNB PNBE NJP GHY"),
    ("Malabar Superfast", "Superfast", "SBC CBE ERS"),
    ("Konkan Express", "Express", "CSMT MAO ERS"),
    ("Vidarbha Express", "Express", "CSMT NGP BBS HWH"),
    ("Aravalli Express", "Express", "ADI JP AGC LKO"),
    ("Godavari Express", "Express", "PUNE SC BZA VSKP"),
]
SPEED_KMH = {"Rajdhani": 85, "Shatabdi": 80, "Superfast": 62, "Express": 50}
PRICE_FACTOR = {"Rajdhani": 1.35, "Shatabdi": 1.25, "Superfast": 1.1, "Express": 1.0}
CLASSES = {  # class: weight
    "Rajdhani": {"3A": 6, "2A": 3, "1A": 1},
    "Shatabdi": {"CC": 8, "EC": 2},
    "Superfast": {"SL": 6, "3A": 4, "2A": 2, "1A": 1},
    "Express": {"SL": 7, "3A": 3, "2A": 1},
}
PRICE_PER_KM = {"SL": 0.5, "3A": 1.35, "2A": 1.95, "1A": 3.3, "CC": 1.5, "EC": 3.0}
COACHES = {"SL": ("S", 8, 72), "3A": ("B", 5, 64), "2A": ("A", 3, 46), "1A": ("H", 1, 24), "CC": ("C", 8, 78), "EC": ("E", 2, 56)}

MALE = "Aarav Vivaan Aditya Arjun Rohan Karan Rahul Amit Suresh Ramesh Vikram Imran Farhan Joseph Harpreet Manoj Nikhil Siddharth Deepak Sanjay Pranav Varun Abdul Thomas Gurpreet".split()
FEMALE = "Ananya Diya Priya Neha Pooja Kavya Sneha Meera Lakshmi Sunita Anjali Fatima Ayesha Maria Simran Ritu Shreya Divya Nisha Radha Ishita Tanvi Zoya Asha Jaspreet".split()
SURNAMES = "Sharma Verma Gupta Singh Patel Shah Iyer Nair Menon Reddy Rao Naidu Das Ghosh Banerjee Chatterjee Khan Ansari Fernandes DSouza Kulkarni Deshmukh Joshi Mishra Yadav Choudhary Gill Pillai Bora Sahoo".split()
REASONS = ["Change of plans", "Medical emergency", "Booked by mistake", "Train rescheduled", "Ticket not confirmed"]


def track_km(a: str, b: str) -> float:
    """Straight-line distance plus 20%, because tracks aren't straight."""
    (lat1, lon1), (lat2, lon2) = [map(math.radians, STATIONS[s][3:]) for s in (a, b)]
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 1.2 * 2 * 6371 * math.asin(math.sqrt(h))


def make_trains(rng):
    """(train rows, {train number: stop rows})"""
    trains, stops = [], {}
    for i, (name, kind, route) in enumerate(ROUTES):
        there = route.split()
        for direction, codes in enumerate((there, there[::-1])):
            number = 90101 + 10 * i + direction
            trains.append((number, name, kind, codes[0], codes[-1]))
            # overnight trains leave in the evening, the others in the morning
            minute = 5 * rng.randrange(5 * 12, 9 * 12) if kind == "Shatabdi" else 5 * rng.randrange(14 * 12, 23 * 12)
            km, rows = 0.0, []
            for n, code in enumerate(codes, start=1):
                arrival = departure = None
                if n > 1:
                    leg = track_km(codes[n - 2], code)
                    km += leg
                    minute += round(leg / SPEED_KMH[kind] * 60)
                    arrival = minute
                day = minute // 1440 + 1
                if n < len(codes):
                    if n > 1:
                        minute += rng.choice([5, 10, 15])
                    departure = minute
                clock = lambda m: None if m is None else f"{m // 60 % 24:02d}:{m % 60:02d}"
                rows.append((number, n, code, clock(arrival), clock(departure), day, round(km)))
            stops[number] = rows
    return trains, stops


def make_passengers(rng):
    cities = [s[1] for s in STATIONS.values()]
    names, rows = set(), []
    while len(rows) < N_PASSENGERS:
        gender = rng.choice(["Male", "Female"])
        name = f"{rng.choice(MALE if gender == 'Male' else FEMALE)} {rng.choice(SURNAMES)}"
        if name in names:  # a name belongs to one person, so questions about a person are clear
            continue
        names.add(name)
        age = rng.randint(5, 17) if rng.random() < 0.12 else min(84, max(18, round(rng.gauss(40, 15))))
        rows.append((len(rows) + 1, name, gender, age, rng.choice(cities)))
    return rows


def make_bookings(rng, trains, stops, passengers):
    adults = [p for p in passengers if p[3] >= 18]
    often = [rng.random() ** 2 + 0.05 for _ in adults]  # some people travel much more than others
    popularity = {t[0]: rng.uniform(0.4, 1.6) for t in trains}
    kinds = {t[0]: t[2] for t in trains}
    taken, busy = set(), set()
    bookings, tickets, cancellations = [], [], []
    pnrs = rng.sample(range(2_000_000_000, 8_999_999_999), N_BOOKINGS)

    for pnr in pnrs:
        number = rng.choices(list(popularity), popularity.values())[0]
        kind, route = kinds[number], stops[number]
        start, end = sorted(rng.sample(range(len(route)), 2))
        if rng.random() < 0.5:  # half of all trips go from end to end
            start, end = 0, len(route) - 1
        km = route[end][6] - route[start][6]
        journey = FIRST_DAY + timedelta(days=rng.randint(0, (LAST_DAY - FIRST_DAY).days))
        booked = journey - timedelta(days=min(60, int(rng.expovariate(1 / 18))))
        travel_class = rng.choices(list(CLASSES[kind]), CLASSES[kind].values())[0]

        size = rng.choices([1, 2, 3, 4, 5], [50, 25, 12, 10, 3])[0]
        group = [rng.choices(adults, often)[0]]
        group += rng.sample([p for p in passengers if p != group[0]], size - 1)
        group = [p for p in group if (p[0], journey) not in busy]  # nobody is on two trains on one day
        if not any(p[3] >= 18 for p in group):
            group = [rng.choice([p for p in adults if (p[0], journey) not in busy])]
        busy.update((p[0], journey) for p in group)

        full_fare = max(50, 5 * round((km * PRICE_PER_KM[travel_class] * PRICE_FACTOR[kind] + 40) / 5))
        waitlisted = rng.random() < (0.12 if travel_class in ("SL", "3A") else 0.05)
        prefix, n_coaches, n_seats = COACHES[travel_class]
        total = 0
        coach = f"{prefix}{rng.randint(1, n_coaches)}"
        for person in group:
            seat = None
            if not waitlisted:
                while seat is None or (number, journey, coach, seat) in taken:
                    seat = rng.randint(1, n_seats)
                taken.add((number, journey, coach, seat))
            fare = round(full_fare / 2) if person[3] < 12 else full_fare  # children pay half
            total += fare
            status = "Waitlisted" if waitlisted else "Confirmed"
            tickets.append((len(tickets) + 1, pnr, person[0], status, None if waitlisted else coach, seat, fare))
        payment = rng.choices(["UPI", "Credit Card", "Debit Card", "Net Banking", "Wallet"], [50, 18, 15, 10, 7])[0]
        codes = (route[start][2], route[end][2])
        bookings.append((pnr, number, *codes, booked.isoformat(), journey.isoformat(), travel_class, payment, total))

        if rng.random() < (0.35 if waitlisted else 0.11):
            cancelled = booked + timedelta(days=rng.randint(0, (journey - booked).days))
            share = 1.0 if waitlisted else 0.75 if (journey - cancelled).days >= 2 else 0.5
            reason = "Ticket not confirmed" if waitlisted else rng.choice(REASONS[:-1])
            cancellations.append((pnr, cancelled.isoformat(), reason, round(total * share)))
    return bookings, tickets, cancellations


def build(path: Path = OUT) -> Path:
    rng = random.Random(SEED)
    trains, stops = make_trains(rng)
    passengers = make_passengers(rng)
    bookings, tickets, cancellations = make_bookings(rng, trains, stops, passengers)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    for table, rows in [
        ("stations", [(code, *info[:3]) for code, info in STATIONS.items()]),
        ("trains", trains),
        ("train_stops", [row for rows in stops.values() for row in rows]),
        ("passengers", passengers),
        ("bookings", bookings),
        ("tickets", tickets),
        ("cancellations", cancellations),
    ]:
        con.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' * len(rows[0]))})", rows)
        print(f"{table}: {len(rows)} rows")
    con.commit()
    con.execute("VACUUM")
    con.close()
    return path


if __name__ == "__main__":
    print(build())
