"""
Aurora Air HK — AirlineSim Route & Competitor Intelligence Dashboard
Features:
1. One-by-one ORIG-DEST route entry queue (e.g. SYD-LHR, MEL-MAN, HKG-TPE)
2. Executive on-dashboard summary cards & competitive delta metrics per route
3. Time-bucketed availability (0-24h / 24-48h / 48-72h), Time-Weighted Avail,
   and Booking Curve Velocity replacing misleading raw 72h max availability
4. Full per-route Markdown report viewer & combined export
"""

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Aurora Air HK — Route Competitor Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_API_BASE = "https://paine.airlinesim.aero"


# --- DATA STRUCTURES ---
@dataclass
class ItineraryOption:
    carrier_code: str
    carrier_name: str
    is_own: bool
    flight_numbers: str
    stops: int
    departure_utc: datetime
    hours_to_departure: float  # 0.0 to 72.0
    duration_min: int
    price_as: float
    ors_rating: int
    seats_available: int
    seats_capacity: int

    @property
    def avail_pct(self) -> float:
        if self.seats_capacity <= 0:
            return 0.0
        return round((self.seats_available / self.seats_capacity) * 100.0, 1)


@dataclass
class RouteSummaryMetrics:
    route_str: str
    origin: str
    destination: str
    own_options_count: int
    comp_options_count: int
    # Price comparison
    own_min_price: Optional[float]
    comp_min_price: Optional[float]
    price_diff_as: Optional[float]       # Negative = we are cheaper
    price_diff_pct: Optional[float]
    own_avg_price: Optional[float]
    comp_avg_price: Optional[float]
    # Travel time comparison
    own_min_time_min: Optional[int]
    comp_min_time_min: Optional[int]
    time_diff_min: Optional[int]         # Negative = we are faster
    # ORS & share
    own_best_ors: Optional[int]
    comp_best_ors: Optional[int]
    own_flight_share_pct: float
    # Improved availability metrics (replacing raw 72h max)
    avail_0_24h_min: Optional[float]     # Tightest imminent availability
    avail_0_24h_avg: Optional[float]     # Average imminent availability
    avail_24_48h_avg: Optional[float]
    avail_48_72h_avg: Optional[float]
    weighted_avail_pct: Optional[float]  # 60% (0-24h) + 30% (24-48h) + 10% (48-72h)
    fill_velocity_pct: Optional[float]   # (48-72h avg) - (0-24h avg): higher = strong late fill
    comp_0_24h_avg: Optional[float]
    # Decision signal & full report
    action_signal: str
    markdown_report: str


# --- HELPER FORMATTING ---
def fmt_duration(minutes: Optional[int]) -> str:
    if minutes is None:
        return "—"
    sign = "-" if minutes < 0 else ""
    m = abs(int(minutes))
    return f"{sign}{m // 60}h {m % 60:02d}m"


def fmt_delta_duration(minutes: Optional[int]) -> str:
    if minutes is None:
        return "—"
    if minutes == 0:
        return "0m (Tie)"
    sign = "+" if minutes > 0 else "-"
    m = abs(int(minutes))
    if m < 60:
        return f"{sign}{m}m"
    return f"{sign}{m // 60}h {m % 60:02d}m"


def fmt_delta_price(diff_as: Optional[float], diff_pct: Optional[float]) -> str:
    if diff_as is None or diff_pct is None:
        return "—"
    sign = "+" if diff_as > 0 else ""
    return f"{sign}{diff_as:,.0f} AS$ ({sign}{diff_pct:.1f}%)"


def validate_route_token(token: str) -> Optional[Tuple[str, str]]:
    """Validates and normalizes strings like 'SYD-LHR' or 'hkg/tpe' into ('SYD', 'LHR')."""
    cleaned = token.strip().upper().replace("/", "-").replace(" ", "")
    m = re.match(r"^([A-Z]{3})-([A-Z]{3})$", cleaned)
    if not m:
        return None
    orig, dest = m.group(1), m.group(2)
    if orig == dest:
        return None
    return orig, dest


# --- API / DATA FETCHING LAYER ---
@st.cache_data(ttl=180, show_spinner=False)
def fetch_airports_lookup(base_url: str, api_key: str) -> Dict[str, int]:
    """Resolves IATA code -> AirlineSim airport ID via /api/v2/airports."""
    headers = {"X-Api-Key": api_key.strip(), "Accept": "application/json"}
    mapping: Dict[str, int] = {}
    page = 0
    total_pages = 1
    while page < total_pages:
        resp = requests.get(
            f"{base_url.rstrip('/')}/api/v2/airports",
            headers=headers,
            params={"page": page, "pageSize": 500},
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        for ap in payload.get("data", []):
            code = str(ap.get("iataCode", "")).upper()
            if code and "id" in ap:
                mapping[code] = int(ap["id"])
        total_pages = int((payload.get("pagination") or {}).get("pages", 1))
        page += 1
        if page > 20:
            break
    return mapping


@st.cache_data(ttl=120, show_spinner=False)
def fetch_route_trips(
    base_url: str,
    api_key: str,
    origin_id: int,
    destination_id: int,
    own_carrier_code: str,
) -> List[ItineraryOption]:
    """
    Queries GET /api/v2/distribution-system/trips for a specific (origin, destination) pair
    across the 72-hour booking window and parses all itineraries into ItineraryOption objects.
    """
    headers = {"X-Api-Key": api_key.strip(), "Accept": "application/json"}
    url = f"{base_url.rstrip('/')}/api/v2/distribution-system/trips"
    resp = requests.get(
        url,
        headers=headers,
        params={"origin": origin_id, "destination": destination_id},
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json()

    now_utc = datetime.now(timezone.utc)
    options: List[ItineraryOption] = []

    # Build included carrier lookup if present
    carrier_names: Dict[str, str] = {}
    for inc in payload.get("included", []):
        if inc.get("_template") == "/api/v2/enterprises/{id}":
            for cid, cobj in inc.get("resources", {}).items():
                carrier_names[str(cid)] = str(cobj.get("name", cobj.get("code", cid)))

    for trip in payload.get("data", []):
        legs = trip.get("legs") or trip.get("segments") or []
        if not legs:
            continue

        first_leg = legs[0]
        carrier_obj = trip.get("validatingCarrier") or first_leg.get("carrier") or {}
        c_code = str(
            trip.get("carrierCode")
            or first_leg.get("carrierCode")
            or carrier_obj.get("code")
            or "UNK"
        ).upper()
        c_id = str(carrier_obj.get("id", ""))
        c_name = carrier_names.get(c_id, c_code)

        dep_raw = trip.get("departure") or first_leg.get("departure")
        if not dep_raw:
            continue
        dep_dt = datetime.fromisoformat(str(dep_raw).replace("Z", "+00:00"))
        hrs_ahead = (dep_dt - now_utc).total_seconds() / 3600.0
        if hrs_ahead < -0.5 or hrs_ahead > 72.5:
            continue

        dur_obj = trip.get("travelTime") or trip.get("duration") or {}
        dur_min = int(dur_obj.get("value", 0)) if isinstance(dur_obj, dict) else int(dur_obj or 0)

        price_obj = trip.get("price") or trip.get("fare") or {}
        if isinstance(price_obj, dict):
            price_as = float(price_obj.get("millesimal", 0)) / 1000.0
        else:
            price_as = float(price_obj or 0.0)

        ors = int(trip.get("rating") or trip.get("ors") or 0)
        avail = int(trip.get("availableSeats") or trip.get("seatsAvailable") or 0)
        cap = int(trip.get("capacity") or trip.get("totalSeats") or max(avail, 1))
        flt_nums = " / ".join(
            f"{l.get('carrierCode', c_code)}{l.get('flightNumber', '')}" for l in legs
        )

        options.append(
            ItineraryOption(
                carrier_code=c_code,
                carrier_name=c_name,
                is_own=(c_code == own_carrier_code.upper()),
                flight_numbers=flt_nums,
                stops=max(0, len(legs) - 1),
                departure_utc=dep_dt,
                hours_to_departure=max(0.0, hrs_ahead),
                duration_min=dur_min,
                price_as=price_as,
                ors_rating=ors,
                seats_available=avail,
                seats_capacity=cap,
            )
        )

    return options


def generate_demo_options(
    origin: str, destination: str, own_carrier_code: str
) -> List[ItineraryOption]:
    """Deterministic realistic 72h sample options when testing without a live API key."""
    import random

    rng = random.Random(f"{origin}-{destination}")
    now_utc = datetime.now(timezone.utc)
    base_dur = rng.randint(110, 820)
    base_price = round(base_dur * rng.uniform(1.35, 1.85), 0)
    cap_own = 280 if base_dur > 360 else 180
    cap_comp = 260 if base_dur > 360 else 180

    competitors = [
        ("CX", "Cathay Pacific"),
        ("SQ", "Singapore Airlines"),
        ("QF", "Qantas"),
        ("BA", "British Airways"),
    ]
    comp_code, comp_name = rng.choice(competitors)
    comp2_code, comp2_name = rng.choice([c for c in competitors if c[0] != comp_code])

    opts: List[ItineraryOption] = []
    # Generate flights across 0-24h, 24-48h, 48-72h
    for day_offset in range(3):
        for wave_hr in (9, 21):
            hrs = day_offset * 24 + wave_hr
            if hrs > 72:
                continue
            dep_dt = now_utc + pd.Timedelta(hours=hrs)

            # Progressive AirlineSim booking curve: tight at 0-24h, open at 48-72h
            if hrs < 24:
                own_avail = rng.randint(2, int(cap_own * 0.22))
                comp_avail = rng.randint(5, int(cap_comp * 0.30))
            elif hrs < 48:
                own_avail = rng.randint(int(cap_own * 0.25), int(cap_own * 0.58))
                comp_avail = rng.randint(int(cap_comp * 0.30), int(cap_comp * 0.65))
            else:
                own_avail = rng.randint(int(cap_own * 0.72), int(cap_own * 0.96))
                comp_avail = rng.randint(int(cap_comp * 0.75), int(cap_comp * 0.98))

            # Own flight
            opts.append(
                ItineraryOption(
                    carrier_code=own_carrier_code,
                    carrier_name="Aurora Air HK",
                    is_own=True,
                    flight_numbers=f"{own_carrier_code}{rng.randint(100, 899)}",
                    stops=0 if base_dur < 500 else 1,
                    departure_utc=dep_dt,
                    hours_to_departure=float(hrs),
                    duration_min=base_dur,
                    price_as=base_price + rng.choice([-45, -20, 0, 35]),
                    ors_rating=rng.randint(76, 94),
                    seats_available=own_avail,
                    seats_capacity=cap_own,
                )
            )
            # Competitor 1
            opts.append(
                ItineraryOption(
                    carrier_code=comp_code,
                    carrier_name=comp_name,
                    is_own=False,
                    flight_numbers=f"{comp_code}{rng.randint(100, 899)}",
                    stops=0 if base_dur < 520 else 1,
                    departure_utc=dep_dt + pd.Timedelta(minutes=35),
                    hours_to_departure=float(hrs) + 0.58,
                    duration_min=base_dur + rng.choice([-25, 10, 45, 95]),
                    price_as=base_price + rng.choice([-15, 25, 60, 110]),
                    ors_rating=rng.randint(72, 95),
                    seats_available=comp_avail,
                    seats_capacity=cap_comp,
                )
            )
            # Competitor 2 (1-stop)
            if wave_hr == 9:
                opts.append(
                    ItineraryOption(
                        carrier_code=comp2_code,
                        carrier_name=comp2_name,
                        is_own=False,
                        flight_numbers=f"{comp2_code}{rng.randint(100, 499)} / {comp2_code}{rng.randint(500, 899)}",
                        stops=1,
                        departure_utc=dep_dt + pd.Timedelta(hours=1),
                        hours_to_departure=float(hrs) + 1.0,
                        duration_min=base_dur + rng.randint(85, 165),
                        price_as=round(base_price * 0.92, 0),
                        ors_rating=rng.randint(58, 78),
                        seats_available=rng.randint(int(cap_comp * 0.35), int(cap_comp * 0.85)),
                        seats_capacity=cap_comp,
                    )
                )

    return opts


# --- ROUTE ANALYSIS & MARKDOWN REPORT GENERATOR ---
def analyze_single_route(
    origin: str,
    destination: str,
    options: List[ItineraryOption],
) -> RouteSummaryMetrics:
    """
    Analyzes a single (origin, destination) pair, computes time-bucketed availability
    (0-24h, 24-48h, 48-72h), competitive deltas, strategic signal, and Markdown report.
    """
    route_str = f"{origin}-{destination}"
    own_opts = [o for o in options if o.is_own]
    comp_opts = [o for o in options if not o.is_own]

    # Price metrics
    own_min_price = min((o.price_as for o in own_opts), default=None)
    comp_min_price = min((o.price_as for o in comp_opts), default=None)
    own_avg_price = (
        round(sum(o.price_as for o in own_opts) / len(own_opts), 1) if own_opts else None
    )
    comp_avg_price = (
        round(sum(o.price_as for o in comp_opts) / len(comp_opts), 1) if comp_opts else None
    )

    price_diff_as: Optional[float] = None
    price_diff_pct: Optional[float] = None
    if own_min_price is not None and comp_min_price is not None and comp_min_price > 0:
        price_diff_as = round(own_min_price - comp_min_price, 1)
        price_diff_pct = round((price_diff_as / comp_min_price) * 100.0, 1)

    # Duration metrics
    own_min_time = min((o.duration_min for o in own_opts), default=None)
    comp_min_time = min((o.duration_min for o in comp_opts), default=None)
    time_diff_min = (
        (own_min_time - comp_min_time)
        if (own_min_time is not None and comp_min_time is not None)
        else None
    )

    # ORS & share
    own_best_ors = max((o.ors_rating for o in own_opts), default=None)
    comp_best_ors = max((o.ors_rating for o in comp_opts), default=None)
    total_opts = len(options)
    own_share = round((len(own_opts) / total_opts) * 100.0, 1) if total_opts > 0 else 0.0

    # Time-Bucketed Availability (0-24h, 24-48h, 48-72h)
    def bucket_stats(items: List[ItineraryOption], h_start: float, h_end: float) -> Tuple[Optional[float], Optional[float]]:
        sub = [o.avail_pct for o in items if h_start <= o.hours_to_departure < h_end]
        if not sub:
            return None, None
        return round(min(sub), 1), round(sum(sub) / len(sub), 1)

    own_0_24_min, own_0_24_avg = bucket_stats(own_opts, 0.0, 24.0)
    _, own_24_48_avg = bucket_stats(own_opts, 24.0, 48.0)
    _, own_48_72_avg = bucket_stats(own_opts, 48.0, 72.1)
    _, comp_0_24_avg = bucket_stats(comp_opts, 0.0, 24.0)

    # Time-Weighted Availability Index (60% imminent 0-24h, 30% 24-48h, 10% 48-72h)
    weighted_parts = []
    if own_0_24_avg is not None:
        weighted_parts.append((0.60, own_0_24_avg))
    if own_24_48_avg is not None:
        weighted_parts.append((0.30, own_24_48_avg))
    if own_48_72_avg is not None:
        weighted_parts.append((0.10, own_48_72_avg))

    weighted_avail: Optional[float] = None
    if weighted_parts:
        w_sum = sum(w for w, _ in weighted_parts)
        weighted_avail = round(sum(w * v for w, v in weighted_parts) / w_sum, 1)

    # Booking Curve Velocity: drop in available seats from 48-72h window to 0-24h window
    fill_velocity: Optional[float] = None
    if own_48_72_avg is not None and own_0_24_avg is not None:
        fill_velocity = round(own_48_72_avg - own_0_24_avg, 1)

    # Strategic Decision Signal
    if not own_opts:
        signal = "⚪ No Own Service (White-Space Opportunity)"
    elif own_0_24_min is not None and own_0_24_min <= 12.0 and (price_diff_as is not None and price_diff_as < 0):
        signal = "🟢 Yield Upside: Near-term flights tight & priced below rivals — test +5–8% fare hike"
    elif own_0_24_avg is not None and own_0_24_avg >= 55.0 and (price_diff_as is not None and price_diff_as > 0):
        signal = "🔴 Soft Imminent Loads & Overpriced — consider fare cut or connection retiming"
    elif time_diff_min is not None and time_diff_min >= 60:
        signal = "🟠 Schedule / Connection Penalty — rivals are significantly faster on total elapsed time"
    elif own_best_ors is not None and comp_best_ors is not None and own_best_ors > comp_best_ors:
        signal = "🔵 ORS Leader — top booking priority; monitor 0–24h spill for upgauging"
    else:
        signal = "🟡 Competitive Parity — monitor 0–24h fill velocity"

    # Build Detailed Markdown Report
    md_lines = [
        f"### Route Analysis Report: `{route_str}`",
        f"- **Strategic Signal:** {signal}",
        f"- **Market Presence (72h Window):** {len(own_opts)} own itineraries vs. {len(comp_opts)} competitor itineraries ({own_share:.1f}% frequency share)",
        "",
        "#### 1. Fare & Travel Time Competitiveness",
        "| Metric | Own Best / Avg | Competitor Best / Avg | Competitive Delta |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Lowest Fare** | {f'{own_min_price:,.0f} AS$' if own_min_price is not None else '—'} | {f'{comp_min_price:,.0f} AS$' if comp_min_price is not None else '—'} | **{fmt_delta_price(price_diff_as, price_diff_pct)}** |",
        f"| **Average Fare** | {f'{own_avg_price:,.0f} AS$' if own_avg_price is not None else '—'} | {f'{comp_avg_price:,.0f} AS$' if comp_avg_price is not None else '—'} | {fmt_delta_price(round(own_avg_price - comp_avg_price, 1) if (own_avg_price and comp_avg_price) else None, round(((own_avg_price - comp_avg_price) / comp_avg_price) * 100, 1) if (own_avg_price and comp_avg_price) else None)} |",
        f"| **Fastest Travel Time** | {fmt_duration(own_min_time)} | {fmt_duration(comp_min_time)} | **{fmt_delta_duration(time_diff_min)}** |",
        f"| **Best ORS Rating** | {own_best_ors if own_best_ors is not None else '—'} | {comp_best_ors if comp_best_ors is not None else '—'} | {f'{own_best_ors - comp_best_ors:+d} pts' if (own_best_ors is not None and comp_best_ors is not None) else '—'} |",
        "",
        "#### 2. Horizon-Segmented Availability & Booking Curve (0–72h)",
        "| Booking Horizon | Own Min Avail | Own Avg Avail | Competitor Avg Avail | Interpretation |",
        "| :--- | :---: | :---: | :---: | :--- |",
        f"| **0–24h (Imminent)** | **{f'{own_0_24_min:.1f}%' if own_0_24_min is not None else '—'}** | **{f'{own_0_24_avg:.1f}%' if own_0_24_avg is not None else '—'}** | {f'{comp_0_24_avg:.1f}%' if comp_0_24_avg is not None else '—'} | True departure-day load & spill pressure |",
        f"| **24–48h (Mid-Window)** | — | {f'{own_24_48_avg:.1f}%' if own_24_48_avg is not None else '—'} | — | Active intermediate CRS booking runs |",
        f"| **48–72h (Outer Window)** | — | {f'{own_48_72_avg:.1f}%' if own_48_72_avg is not None else '—'} | — | Early-window inventory (not yet saturated) |",
        f"| **Time-Weighted Avail** | — | **{f'{weighted_avail:.1f}%' if weighted_avail is not None else '—'}** | — | 60% (0–24h) / 30% (24–48h) / 10% (48–72h) |",
        f"| **Booking Curve Velocity** | — | **{f'+{fill_velocity:.1f} pts' if (fill_velocity is not None and fill_velocity >= 0) else (f'{fill_velocity:.1f} pts' if fill_velocity is not None else '—')}** | — | Seat absorption from 48–72h down to 0–24h |",
        "",
    ]

    if comp_opts:
        md_lines.append("#### 3. Top Competitor Benchmarks")
        md_lines.append("| Carrier | Flights | Stops | Travel Time | Price | ORS | 0–24h Avail |")
        md_lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        # Group best option per competitor carrier
        by_comp: Dict[str, ItineraryOption] = {}
        for c in comp_opts:
            if c.carrier_code not in by_comp or c.ors_rating > by_comp[c.carrier_code].ors_rating:
                by_comp[c.carrier_code] = c
        for c_code, c in sorted(by_comp.items(), key=lambda x: x[1].ors_rating, reverse=True):
            _, c_24_avg = bucket_stats([x for x in comp_opts if x.carrier_code == c_code], 0.0, 24.0)
            md_lines.append(
                f"| **{c.carrier_name} ({c_code})** | {c.flight_numbers} | {c.stops} | {fmt_duration(c.duration_min)} | {c.price_as:,.0f} AS$ | {c.ors_rating} | {f'{c_24_avg:.1f}%' if c_24_avg is not None else '—'} |"
            )

    return RouteSummaryMetrics(
        route_str=route_str,
        origin=origin,
        destination=destination,
        own_options_count=len(own_opts),
        comp_options_count=len(comp_opts),
        own_min_price=own_min_price,
        comp_min_price=comp_min_price,
        price_diff_as=price_diff_as,
        price_diff_pct=price_diff_pct,
        own_avg_price=own_avg_price,
        comp_avg_price=comp_avg_price,
        own_min_time_min=own_min_time,
        comp_min_time_min=comp_min_time,
        time_diff_min=time_diff_min,
        own_best_ors=own_best_ors,
        comp_best_ors=comp_best_ors,
        own_flight_share_pct=own_share,
        avail_0_24h_min=own_0_24_min,
        avail_0_24h_avg=own_0_24_avg,
        avail_24_48h_avg=own_24_48_avg,
        avail_48_72h_avg=own_48_72_avg,
        weighted_avail_pct=weighted_avail,
        fill_velocity_pct=fill_velocity,
        comp_0_24h_avg=comp_0_24_avg,
        action_signal=signal,
        markdown_report="\n".join(md_lines),
    )


# --- SESSION STATE FOR ONE-BY-ONE ROUTE QUEUE ---
if "route_queue" not in st.session_state:
    st.session_state.route_queue = ["SYD-LHR", "MEL-MAN", "HKG-TPE"]


# --- SIDEBAR: API & CARRIER CONFIG ---
with st.sidebar:
    st.header("🔌 AirlineSim Connection")
    data_mode = st.radio(
        "Data Source",
        ("Live AirlineSim API", "Demo / Offline Simulation"),
    )
    api_base_url = st.text_input("Game World URL", value=DEFAULT_API_BASE)
    api_key = st.text_input("X-Api-Key", type="password", value="")
    own_carrier_code = st.text_input("Your Airline IATA Code", value="FA").strip().upper()

    if st.button("🔄 Clear API Cache", use_container_width=True):
        fetch_airports_lookup.clear()
        fetch_route_trips.clear()
        st.rerun()

    st.markdown("---")
    st.markdown(
        "**Availability Methodology**\n"
        "- **0–24h Min / Avg:** Imminent departure saturation\n"
        "- **Time-Weighted Avail:** `60%` (0–24h) + `30%` (24–48h) + `10%` (48–72h)\n"
        "- **Fill Velocity:** Seat absorption from 48–72h to 0–24h"
    )


# --- HEADER ---
st.title("✈️ Aurora Air HK — Route & Competitor Analyzer")
st.caption(
    "Pair-by-Pair O&D Benchmarking, Imminent-Departure Availability Pressure & Decision Summaries"
)
st.markdown("---")


# --- 1. ONE-BY-ONE ROUTE ENTRY ---
st.subheader("1. Route Queue (Enter Routes One by One)")
st.caption(
    "Add specific directional routes as `ORIG-DEST` pairs (e.g., `SYD-LHR`, `MEL-MAN`, `HKG-TPE`). Each pair is analyzed individually without cross-expanding origins and destinations."
)

col_add_in, col_add_btn, col_clear_btn = st.columns([3, 1, 1])
with col_add_in:
    new_route_input = st.text_input(
        "Add Route (ORIG-DEST)",
        placeholder="e.g. SYD-LHR",
        label_visibility="collapsed",
        key="single_route_input",
    )
with col_add_btn:
    if st.button("➕ Add Route", use_container_width=True):
        parsed = validate_route_token(new_route_input)
        if not parsed:
            st.warning("Enter a valid 3-letter pair such as `SYD-LHR` or `HKG-TPE`.")
        else:
            formatted = f"{parsed[0]}-{parsed[1]}"
            if formatted in st.session_state.route_queue:
                st.info(f"`{formatted}` is already in the queue.")
            else:
                st.session_state.route_queue.append(formatted)
                st.rerun()
with col_clear_btn:
    if st.button("🗑️ Clear All", use_container_width=True):
        st.session_state.route_queue = []
        st.rerun()

# Display active route chips with individual remove buttons
if not st.session_state.route_queue:
    st.info("No routes in queue. Add an `ORIG-DEST` pair above to begin.")
else:
    chip_cols = st.columns(min(len(st.session_state.route_queue), 6))
    for idx, r_str in enumerate(list(st.session_state.route_queue)):
        with chip_cols[idx % len(chip_cols)]:
            if st.button(f"❌ {r_str}", key=f"del_{r_str}_{idx}", use_container_width=True):
                st.session_state.route_queue.remove(r_str)
                st.rerun()

st.markdown("---")


# --- 2. EXECUTE PAIRWISE ANALYSIS ---
if st.session_state.route_queue:
    airport_id_map: Dict[str, int] = {}
    api_ready = False

    if data_mode == "Live AirlineSim API":
        if not api_key.strip():
            st.warning(
                "Enter your **X-Api-Key** in the sidebar to query live Paine trips, or switch to **Demo / Offline Simulation** to preview the layout."
            )
        else:
            try:
                airport_id_map = fetch_airports_lookup(api_base_url, api_key)
                api_ready = True
            except Exception as exc:
                st.error(f"Failed to load airport directory from API: {exc}")

    if data_mode == "Demo / Offline Simulation" or api_ready:
        summaries: List[RouteSummaryMetrics] = []
        all_raw_options: Dict[str, List[ItineraryOption]] = {}

        with st.spinner("Analyzing queued routes..."):
            for r_str in st.session_state.route_queue:
                orig, dest = r_str.split("-")
                if data_mode == "Demo / Offline Simulation":
                    opts = generate_demo_options(orig, dest, own_carrier_code)
                else:
                    orig_id = airport_id_map.get(orig)
                    dest_id = airport_id_map.get(dest)
                    if not orig_id or not dest_id:
                        st.warning(f"Airport code not found for `{r_str}` — skipped.")
                        continue
                    opts = fetch_route_trips(
                        api_base_url, api_key, orig_id, dest_id, own_carrier_code
                    )

                all_raw_options[r_str] = opts
                summaries.append(analyze_single_route(orig, dest, opts))

        if summaries:
            # --- CROSS-ROUTE EXECUTIVE COMPARISON MATRIX ---
            st.subheader("2. Cross-Route Competitive Executive Summary")
            st.caption(
                "Side-by-side comparison of price/time deltas against top competitors and imminent (0–24h) seat pressure."
            )

            overview_rows = []
            for s in summaries:
                overview_rows.append(
                    {
                        "Route": s.route_str,
                        "Our Min Fare": f"{s.own_min_price:,.0f} AS$" if s.own_min_price is not None else "—",
                        "Rival Min Fare": f"{s.comp_min_price:,.0f} AS$" if s.comp_min_price is not None else "—",
                        "Δ Price vs Rival": fmt_delta_price(s.price_diff_as, s.price_diff_pct),
                        "Our Fastest Time": fmt_duration(s.own_min_time_min),
                        "Rival Fastest Time": fmt_duration(s.comp_min_time_min),
                        "Δ Time vs Rival": fmt_delta_duration(s.time_diff_min),
                        "Best ORS (Us / Rival)": f"{s.own_best_ors or '—'} / {s.comp_best_ors or '—'}",
                        "0–24h Min Avail": f"{s.avail_0_24h_min:.1f}%" if s.avail_0_24h_min is not None else "—",
                        "0–24h Avg Avail": f"{s.avail_0_24h_avg:.1f}%" if s.avail_0_24h_avg is not None else "—",
                        "Time-Weighted Avail": f"{s.weighted_avail_pct:.1f}%" if s.weighted_avail_pct is not None else "—",
                        "Fill Velocity (72h→24h)": (
                            f"+{s.fill_velocity_pct:.1f} pts"
                            if (s.fill_velocity_pct is not None and s.fill_velocity_pct >= 0)
                            else (f"{s.fill_velocity_pct:.1f} pts" if s.fill_velocity_pct is not None else "—")
                        ),
                        "Decision Signal": s.action_signal,
                    }
                )

            st.dataframe(pd.DataFrame(overview_rows), use_container_width=True, hide_index=True)

            # Combined Markdown export
            combined_md = "\n\n---\n\n".join(s.markdown_report for s in summaries)
            st.download_button(
                "📥 Download All Route Markdown Reports (.md)",
                combined_md,
                "route_competitor_reports.md",
                "text/markdown",
            )

            st.markdown("---")

            # --- PER-ROUTE SUMMARY CARDS & BOOKING CURVE CHARTS ---
            st.subheader("3. Per-Route Key Metrics & Detailed Markdown Reports")

            for s in summaries:
                with st.container(border=True):
                    top_l, top_r = st.columns([3, 2])
                    with top_l:
                        st.markdown(f"### 🛫 {s.route_str}")
                        st.markdown(f"**Signal:** {s.action_signal}")
                    with top_r:
                        st.markdown(
                            f"**72h Itineraries:** `{s.own_options_count}` Own (`{s.own_flight_share_pct:.1f}%` share) vs. `{s.comp_options_count}` Competitor"
                        )

                    # 5-column KPI strip per route
                    c1, c2, c3, c4, c5 = st.columns(5)
                    c1.metric(
                        "Lowest Fare (Us)",
                        f"{s.own_min_price:,.0f} AS$" if s.own_min_price is not None else "—",
                        delta=fmt_delta_price(s.price_diff_as, s.price_diff_pct),
                        delta_color="inverse",  # Negative price diff (cheaper) highlights green
                    )
                    c2.metric(
                        "Fastest Time (Us)",
                        fmt_duration(s.own_min_time_min),
                        delta=fmt_delta_duration(s.time_diff_min),
                        delta_color="inverse",  # Negative time diff (faster) highlights green
                    )
                    c3.metric(
                        "Best ORS Rating",
                        f"{s.own_best_ors}" if s.own_best_ors is not None else "—",
                        delta=(
                            f"{s.own_best_ors - s.comp_best_ors:+d} vs Rival"
                            if (s.own_best_ors is not None and s.comp_best_ors is not None)
                            else None
                        ),
                    )
                    c4.metric(
                        "0–24h Imminent Avail",
                        f"{s.avail_0_24h_avg:.1f}%" if s.avail_0_24h_avg is not None else "—",
                        delta=(
                            f"Tightest: {s.avail_0_24h_min:.1f}%"
                            if s.avail_0_24h_min is not None
                            else None
                        ),
                        delta_color="off",
                    )
                    c5.metric(
                        "Time-Weighted Avail",
                        f"{s.weighted_avail_pct:.1f}%" if s.weighted_avail_pct is not None else "—",
                        delta=(
                            f"Fill Velocity: {s.fill_velocity_pct:+.1f} pts"
                            if s.fill_velocity_pct is not None
                            else None
                        ),
                        delta_color="off",
                    )

                    # Booking Curve Chart (0-24h vs 24-48h vs 48-72h)
                    bucket_chart_rows = []
                    for label, val in [
                        ("0–24h (Imminent)", s.avail_0_24h_avg),
                        ("24–48h (Mid-Window)", s.avail_24_48h_avg),
                        ("48–72h (Outer Window)", s.avail_48_72h_avg),
                    ]:
                        if val is not None:
                            bucket_chart_rows.append(
                                {"Horizon": label, "Avg Seat Availability (%)": val}
                            )

                    if bucket_chart_rows:
                        fig_curve = px.bar(
                            pd.DataFrame(bucket_chart_rows),
                            x="Horizon",
                            y="Avg Seat Availability (%)",
                            text="Avg Seat Availability (%)",
                            color="Horizon",
                            color_discrete_sequence=["#ff6b6b", "#ffd166", "#87d3e8"],
                            title=f"{s.route_str} — Booking Window Availability Curve (0–72h)",
                        )
                        fig_curve.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                        fig_curve.update_layout(
                            height=240,
                            showlegend=False,
                            yaxis_range=[0, 110],
                            margin=dict(l=10, r=10, t=35, b=10),
                        )
                        st.plotly_chart(fig_curve, use_container_width=True)

                    with st.expander(f"📄 View Full Markdown Report for {s.route_str}"):
                        st.markdown(s.markdown_report)
                        st.download_button(
                            f"📥 Download {s.route_str}.md",
                            s.markdown_report,
                            f"{s.route_str}_report.md",
                            "text/markdown",
                            key=f"dl_md_{s.route_str}",
                        )
