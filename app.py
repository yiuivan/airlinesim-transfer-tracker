"""
Aurora Air HK — Route ORS & Transfer Competitiveness Analyzer
Features:
1. One-by-one O&D route entry (e.g., SYD-LHR, MEL-MAN, HKG-TPE) with per-route class opt-out
2. Sidebar controls for maxStops (0, 1, 2) and Ground Network toggle
3. OpenAPI v3 spec-verified GET /api/v2/distribution-system/trips request builder
4. Executive Dashboard Competitive Summary Cards + Full Markdown Reports per route
5. Horizon-bucketed (0-24h / 24-48h / 48-72h) & Urgency-Weighted Availability metrics
"""

import math
import os
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

# --- CONSTANTS ---
DEFAULT_API_BASE = "https://paine.airlinesim.aero"
ALL_CABIN_CLASSES = ["Economy", "Business", "First"]
CABIN_CODE_MAP = {
    "Economy": {"Y", "ECO", "ECONOMY"},
    "Business": {"C", "J", "BUS", "BUSINESS"},
    "First": {"F", "FIRST"},
}

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Aurora Air HK — Route ORS & Competitor Analyzer",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --- OPENAPI SPEC & API CLIENT HELPERS ---
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_trips_endpoint_spec(base_url: str) -> Dict[str, Any]:
    """
    Introspects /api/docs/openapi/v3 to extract the exact query parameters
    defined for GET /api/v2/distribution-system/trips so no parameter is missed.
    """
    url = f"{base_url.rstrip('/')}/api/docs/openapi/v3"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    spec = resp.json()
    get_op = (
        spec.get("paths", {})
        .get("/api/v2/distribution-system/trips", {})
        .get("get", {})
    )
    params_meta = {}
    for p in get_op.get("parameters", []):
        if p.get("in") == "query":
            params_meta[p["name"]] = {
                "required": p.get("required", False),
                "schema": p.get("schema", {}),
                "description": p.get("description", ""),
            }
    return params_meta


@st.cache_data(ttl=3600, show_spinner=False)
def resolve_airport_by_iata(
    base_url: str, api_key: str, iata_code: str
) -> Optional[Dict[str, Any]]:
    """Resolves a 3-letter IATA code (e.g., SYD, LHR, HKG) to its AirlineSim airport object & ID."""
    code = iata_code.strip().upper()
    headers = {"X-Api-Key": api_key.strip(), "Accept": "application/json"}
    url = f"{base_url.rstrip('/')}/api/v2/airports/search"
    resp = requests.get(url, headers=headers, params={"phrase": code}, timeout=15)
    if resp.status_code == 429:
        time.sleep(min(int(resp.headers.get("Retry-After", "2")), 5))
        resp = requests.get(url, headers=headers, params={"phrase": code}, timeout=15)
    resp.raise_for_status()
    data = resp.json().get("data", [])
    for ap in data:
        if str(ap.get("iataCode", "")).upper() == code:
            return ap
    return data[0] if data else None


def build_trips_query_params(
    spec_params: Dict[str, Any],
    origin_id: int,
    dest_id: int,
    departure_utc_iso: str,
    max_stops: int,
    ground_network: bool,
    selected_classes: List[str],
) -> Dict[str, Any]:
    """
    Constructs the exact query parameter dictionary matching the OpenAPI v3 specification
    for GET /api/v2/distribution-system/trips.
    """
    params: Dict[str, Any] = {}

    # 1. Standard core parameters
    if not spec_params or "origin" in spec_params:
        params["origin"] = origin_id
    if not spec_params or "destination" in spec_params:
        params["destination"] = dest_id
    if not spec_params or "departure" in spec_params:
        params["departure"] = departure_utc_iso

    # 2. maxStops parameter (0, 1, 2)
    if not spec_params or "maxStops" in spec_params:
        params["maxStops"] = int(max_stops)

    # 3. Ground network toggle (matches exact spec key name if present)
    ground_keys = [
        k for k in spec_params.keys() if "ground" in k.lower()
    ] if spec_params else ["groundNetwork"]
    if ground_keys:
        params[ground_keys[0]] = str(bool(ground_network)).lower()

    # 4. Cabin / booking class parameter if supported as a query param by the endpoint
    class_keys = [
        k for k in spec_params.keys() if "class" in k.lower() or "cabin" in k.lower()
    ]
    if class_keys and len(selected_classes) < len(ALL_CABIN_CLASSES):
        ck = class_keys[0]
        schema = spec_params[ck].get("schema", {})
        enum_vals = schema.get("enum") or (schema.get("items") or {}).get("enum") or []
        mapped_vals = []
        for cls_name in selected_classes:
            codes = CABIN_CODE_MAP.get(cls_name, {cls_name.upper()})
            if enum_vals:
                matched = [ev for ev in enum_vals if str(ev).upper() in codes or cls_name.upper() in str(ev).upper()]
                mapped_vals.extend(matched if matched else [cls_name.upper()])
            else:
                mapped_vals.append(cls_name.upper())
        if mapped_vals:
            params[ck] = mapped_vals if schema.get("type") == "array" else mapped_vals[0]

    # 5. Include any additional optional parameters with defaults if required by spec
    for pname, pmeta in spec_params.items():
        if pname not in params and pmeta.get("required"):
            default_val = pmeta.get("schema", {}).get("default")
            if default_val is not None:
                params[pname] = default_val

    return params


@st.cache_data(ttl=120, show_spinner=False)
def fetch_distribution_trips(
    base_url: str,
    api_key: str,
    query_params: Dict[str, Any],
) -> Tuple[Dict[str, Any], str]:
    """Executes GET /api/v2/distribution-system/trips and returns (json_payload, full_request_url)."""
    headers = {"X-Api-Key": api_key.strip(), "Accept": "application/json"}
    endpoint = f"{base_url.rstrip('/')}/api/v2/distribution-system/trips"
    full_url = f"{endpoint}?{urlencode(query_params, doseq=True)}"

    resp = requests.get(endpoint, headers=headers, params=query_params, timeout=25)
    if resp.status_code == 429:
        retry_after = int(resp.headers.get("Retry-After", "2"))
        time.sleep(min(retry_after, 5))
        resp = requests.get(endpoint, headers=headers, params=query_params, timeout=25)
    resp.raise_for_status()
    return resp.json(), full_url


# --- RESPONSE PARSING & METRIC COMPUTATION ---
def parse_money_as(val: Any) -> Optional[float]:
    """Converts AirlineSim Money object ({'millesimal': 1234500}) or numeric to AS$."""
    if val is None:
        return None
    if isinstance(val, dict):
        if "millesimal" in val and val["millesimal"] is not None:
            return float(val["millesimal"]) / 1000.0
        if "value" in val and val["value"] is not None:
            return float(val["value"])
    if isinstance(val, (int, float)):
        return float(val)
    return None


def parse_duration_min(val: Any) -> Optional[int]:
    """Converts AirlineSim Time quantity ({'value': 135, 'unit': 'min'}) or ISO duration to minutes."""
    if val is None:
        return None
    if isinstance(val, dict):
        v = val.get("value")
        u = str(val.get("unit", "min")).lower()
        if v is None:
            return None
        if u in ("h", "hr", "hour", "hours"):
            return int(round(float(v) * 60))
        if u in ("s", "sec", "second", "seconds"):
            return int(round(float(v) / 60))
        return int(round(float(v)))
    if isinstance(val, (int, float)):
        return int(round(float(val)))
    return None


def normalize_cabin_label(raw_cls: Any) -> str:
    s = str(raw_cls or "").strip().upper()
    if s in ("F", "FIRST", "FIRST_CLASS"):
        return "First"
    if s in ("C", "J", "BUS", "BUSINESS", "BUSINESS_CLASS"):
        return "Business"
    return "Economy"


def parse_trips_into_records(
    payload: Dict[str, Any],
    own_carrier_code: str,
    own_enterprise_id: int,
    selected_classes: List[str],
    now_utc: datetime,
) -> pd.DataFrame:
    """
    Normalizes /api/v2/distribution-system/trips JSON into a flat analytical DataFrame
    covering each itinerary x cabin offer within the 72h horizon.
    """
    # Index included resources (enterprises, airports, flights)
    inc_enterprises: Dict[str, Dict[str, Any]] = {}
    for inc in payload.get("included", []):
        if inc.get("_template") == "/api/v2/enterprises/{id}":
            inc_enterprises.update(inc.get("resources", {}))

    trips = payload.get("data", []) if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
    rows: List[Dict[str, Any]] = []

    for idx, trip in enumerate(trips):
        # Extract legs / segments
        segments = trip.get("segments") or trip.get("legs") or trip.get("flights") or []
        stops = max(0, len(segments) - 1) if segments else int(trip.get("stops", 0))

        # Identify carriers involved
        carrier_codes: List[str] = []
        is_own = False
        for seg in segments:
            c_obj = seg.get("carrier") or (seg.get("flight") or {}).get("carrier") or {}
            cid = c_obj.get("id")
            ccode = (
                seg.get("carrierCode")
                or (seg.get("flight") or {}).get("carrierCode")
                or (inc_enterprises.get(str(cid)) or {}).get("code")
                or ""
            )
            if ccode:
                carrier_codes.append(str(ccode).upper())
            if cid == own_enterprise_id or str(ccode).upper() == own_carrier_code.upper():
                is_own = True

        # Fallback top-level carrier check
        if not carrier_codes and isinstance(trip.get("carrier"), dict):
            cid = trip["carrier"].get("id")
            ccode = (inc_enterprises.get(str(cid)) or {}).get("code", "")
            if ccode:
                carrier_codes.append(str(ccode).upper())
            if cid == own_enterprise_id or str(ccode).upper() == own_carrier_code.upper():
                is_own = True

        carrier_label = "/".join(dict.fromkeys(carrier_codes)) if carrier_codes else ("FA" if is_own else "COMP")

        # Departure timestamp & hours ahead from now_utc
        dep_str = (
            trip.get("departure")
            or (segments[0].get("departure") if segments else None)
            or (segments[0].get("departureTime") if segments else None)
        )
        arr_str = (
            trip.get("arrival")
            or (segments[-1].get("arrival") if segments else None)
            or (segments[-1].get("arrivalTime") if segments else None)
        )

        hours_ahead = 12.0
        dep_dt = None
        if dep_str:
            try:
                dep_dt = datetime.fromisoformat(str(dep_str).replace("Z", "+00:00"))
                hours_ahead = max(0.0, (dep_dt - now_utc).total_seconds() / 3600.0)
            except Exception:
                pass

        # Total trip duration in minutes
        dur_min = parse_duration_min(trip.get("duration") or trip.get("totalDuration"))
        if dur_min is None and dep_dt and arr_str:
            try:
                arr_dt = datetime.fromisoformat(str(arr_str).replace("Z", "+00:00"))
                dur_min = max(1, int(round((arr_dt - dep_dt).total_seconds() / 60.0)))
            except Exception:
                dur_min = 0
        dur_min = dur_min or 0

        # Extract cabin fares & seat availability
        offers = (
            trip.get("offers")
            or trip.get("fares")
            or trip.get("cabins")
            or trip.get("classes")
            or []
        )

        if isinstance(offers, dict):
            offers = [{"cabin": k, **(v if isinstance(v, dict) else {"price": v})} for k, v in offers.items()]

        if not offers:
            # Single-offer fallback if price/availability sit at trip root
            price_val = parse_money_as(trip.get("price") or trip.get("totalPrice") or trip.get("fare"))
            avail_val = trip.get("availableSeats") if trip.get("availableSeats") is not None else trip.get("availability", 0)
            offers = [{"cabin": "Economy", "price": price_val, "availableSeats": avail_val}]

        for off in offers:
            cabin = normalize_cabin_label(
                off.get("cabin") or off.get("bookingClass") or off.get("compartment") or off.get("class")
            )
            if cabin not in selected_classes:
                continue

            price_as = parse_money_as(
                off.get("price") or off.get("totalPrice") or off.get("fare") or off.get("amount")
            )
            avail = off.get("availableSeats")
            if avail is None:
                avail = off.get("seatsAvailable") if off.get("seatsAvailable") is not None else off.get("availability", 0)
            avail = int(avail or 0)

            if hours_ahead <= 24.0:
                horizon_bucket = "0-24h (Immediate)"
            elif hours_ahead <= 48.0:
                horizon_bucket = "24-48h (Mid)"
            else:
                horizon_bucket = "48-72h (Far)"

            # Exponential urgency weight: near-term flights (0-24h) carry far more weight than 60h+ flights
            urgency_weight = math.exp(-hours_ahead / 24.0)

            rows.append(
                {
                    "trip_idx": idx,
                    "is_own": is_own,
                    "carrier": carrier_label,
                    "stops": stops,
                    "stop_type": "Nonstop" if stops == 0 else f"{stops}-Stop",
                    "cabin": cabin,
                    "price_as": price_as,
                    "duration_min": dur_min,
                    "avail_seats": avail,
                    "hours_ahead": round(hours_ahead, 1),
                    "horizon_bucket": horizon_bucket,
                    "urgency_weight": urgency_weight,
                    "departure_utc": str(dep_str or ""),
                }
            )

    return pd.DataFrame(rows)


def compute_route_metrics_and_report(
    route_label: str,
    df: pd.DataFrame,
    selected_classes: List[str],
    own_code: str,
) -> Tuple[Dict[str, Any], str]:
    """
    Computes competitive metrics (price delta, time delta, routing mix, and horizon-bucketed
    availability instead of raw 72h max) and generates both dashboard metrics and a Markdown report.
    """
    if df.empty:
        summary = {
            "route": route_label,
            "status_badge": "⚪ No Itineraries Found",
            "own_trips": 0,
            "comp_trips": 0,
            "price_delta_as": None,
            "price_delta_pct": None,
            "time_delta_min": None,
            "imm_24h_median_avail": 0,
            "imm_24h_sellout_pct": 0.0,
            "weighted_avail_idx": 0.0,
            "booking_curve": "—",
        }
        md = f"### Route Report: **{route_label}**\nNo itineraries returned for the selected parameters and cabin classes ({', '.join(selected_classes)}).\n"
        return summary, md

    own_df = df[df["is_own"]]
    comp_df = df[~df["is_own"]]

    own_trips_cnt = own_df["trip_idx"].nunique()
    comp_trips_cnt = comp_df["trip_idx"].nunique()

    # Price comparison (best own fare vs best competitor fare)
    own_prices = own_df["price_as"].dropna()
    comp_prices = comp_df["price_as"].dropna()

    best_own_price = float(own_prices.min()) if not own_prices.empty else None
    best_comp_price = float(comp_prices.min()) if not comp_prices.empty else None
    med_comp_price = float(comp_prices.median()) if not comp_prices.empty else None

    price_delta_as = None
    price_delta_pct = None
    if best_own_price is not None and best_comp_price is not None and best_comp_price > 0:
        price_delta_as = best_own_price - best_comp_price
        price_delta_pct = (price_delta_as / best_comp_price) * 100.0

    # Duration comparison (fastest own trip vs fastest competitor trip)
    own_durs = own_df[own_df["duration_min"] > 0]["duration_min"]
    comp_durs = comp_df[comp_df["duration_min"] > 0]["duration_min"]

    fastest_own_min = int(own_durs.min()) if not own_durs.empty else None
    fastest_comp_min = int(comp_durs.min()) if not comp_durs.empty else None
    time_delta_min = (
        (fastest_own_min - fastest_comp_min)
        if (fastest_own_min is not None and fastest_comp_min is not None)
        else None
    )

    # Horizon-bucketed availability (replacing flawed 72h max avail)
    target_avail_df = own_df if not own_df.empty else df
    imm_df = target_avail_df[target_avail_df["hours_ahead"] <= 24.0]
    mid_df = target_avail_df[(target_avail_df["hours_ahead"] > 24.0) & (target_avail_df["hours_ahead"] <= 48.0)]
    far_df = target_avail_df[target_avail_df["hours_ahead"] > 48.0]

    imm_median = float(imm_df["avail_seats"].median()) if not imm_df.empty else 0.0
    mid_median = float(mid_df["avail_seats"].median()) if not mid_df.empty else 0.0
    far_median = float(far_df["avail_seats"].median()) if not far_df.empty else 0.0

    # Sell-out pressure in next 24h (% of departures with <= 5 seats left)
    imm_sellout_pct = (
        float((imm_df["avail_seats"] <= 5).mean() * 100.0) if not imm_df.empty else 0.0
    )

    # Urgency-Weighted Availability Index
    w_sum = float(target_avail_df["urgency_weight"].sum())
    weighted_avail = (
        float((target_avail_df["avail_seats"] * target_avail_df["urgency_weight"]).sum() / w_sum)
        if w_sum > 0
        else 0.0
    )

    booking_curve_str = f"{imm_median:.0f} → {mid_median:.0f} → {far_median:.0f}"

    # Strategic decision badge
    if own_trips_cnt == 0:
        badge = "🔵 Unserved Opportunity"
    elif comp_trips_cnt == 0:
        badge = "🟣 Monopoly / Sole Operator"
    elif (price_delta_as is not None and price_delta_as <= 0) and (
        time_delta_min is not None and time_delta_min <= 0
    ):
        badge = "🟢 Dominant (Faster & Cheaper)"
    elif price_delta_as is not None and price_delta_as <= 0:
        badge = "🟡 Price-Led (Cheaper, Slower)"
    elif time_delta_min is not None and time_delta_min <= 0:
        badge = "🟡 Time-Led (Faster, Higher Fare)"
    else:
        badge = "🔴 Disadvantaged (Slower & Pricier)"

    if imm_sellout_pct >= 50.0 and own_trips_cnt > 0:
        badge += " | 🔥 High 24h Spill Risk"

    summary = {
        "route": route_label,
        "status_badge": badge,
        "own_trips": own_trips_cnt,
        "comp_trips": comp_trips_cnt,
        "best_own_price": best_own_price,
        "best_comp_price": best_comp_price,
        "med_comp_price": med_comp_price,
        "price_delta_as": price_delta_as,
        "price_delta_pct": price_delta_pct,
        "fastest_own_min": fastest_own_min,
        "fastest_comp_min": fastest_comp_min,
        "time_delta_min": time_delta_min,
        "imm_24h_median_avail": imm_median,
        "imm_24h_sellout_pct": imm_sellout_pct,
        "weighted_avail_idx": weighted_avail,
        "booking_curve": booking_curve_str,
    }

    # Build Markdown Report
    def fmt_dur(m: Optional[int]) -> str:
        if m is None:
            return "N/A"
        return f"{m // 60}h {m % 60:02d}m"

    top_comp_carriers = (
        ", ".join(comp_df["carrier"].value_counts().head(5).index.tolist())
        if not comp_df.empty
        else "None"
    )

    # Per-cabin breakdown table in Markdown
    cabin_lines = []
    for cab in selected_classes:
        c_own = own_df[own_df["cabin"] == cab]
        c_comp = comp_df[comp_df["cabin"] == cab]
        o_p = f"AS$ {c_own['price_as'].min():,.0f}" if not c_own["price_as"].dropna().empty else "—"
        k_p = f"AS$ {c_comp['price_as'].min():,.0f}" if not c_comp["price_as"].dropna().empty else "—"
        imm_c = c_own[c_own["hours_ahead"] <= 24.0]["avail_seats"]
        imm_str = f"{imm_c.median():.0f} seats (min {imm_c.min()})" if not imm_c.empty else "—"
        cabin_lines.append(f"| {cab} | {o_p} | {k_p} | {imm_str} |")

    md_report = f"""### Route Competitive Report: **{route_label}**
- **Positioning:** {badge}
- **Checked Classes:** {', '.join(selected_classes)}
- **Itinerary Count:** **{own_trips_cnt}** {own_code} options vs. **{comp_trips_cnt}** competitor options (Top rivals: `{top_comp_carriers}`)
- **Best Fare Comparison:** {own_code} **{f'AS$ {best_own_price:,.0f}' if best_own_price else 'N/A'}** vs. Competitor Best **{f'AS$ {best_comp_price:,.0f}' if best_comp_price else 'N/A'}** ({f'{price_delta_as:+,.0f} AS$ / {price_delta_pct:+.1f}%' if price_delta_as is not None else 'N/A'})
- **Fastest Travel Time:** {own_code} **{fmt_dur(fastest_own_min)}** vs. Competitor Fastest **{fmt_dur(fastest_comp_min)}** ({f'{time_delta_min:+d} min' if time_delta_min is not None else 'N/A'})
- **Near-Term Load Pressure (0–24h):** Median **{imm_median:.0f} seats** left | **{imm_sellout_pct:.0f}%** near sell-out (`≤5` seats) | Urgency-Weighted Avail: **{weighted_avail:.1f}**
- **72h Booking Curve (0–24h → 24–48h → 48–72h median avail):** `{booking_curve_str}`

| Cabin Class | {own_code} Best Fare | Competitor Best Fare | {own_code} 0–24h Avail |
| :--- | :--- | :--- | :--- |
{chr(10).join(cabin_lines)}
"""
    return summary, md_report


# --- SESSION STATE FOR ONE-BY-ONE ROUTE QUEUE ---
if "route_queue" not in st.session_state:
    st.session_state["route_queue"] = [
        {"route": "SYD-LHR", "classes": ["Economy", "Business", "First"]},
        {"route": "MEL-MAN", "classes": ["Economy", "Business", "First"]},
        {"route": "HKG-TPE", "classes": ["Economy", "Business", "First"]},
    ]


# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.header("🔌 AirlineSim API Config")
    api_base_url = st.text_input("Game World URL", value=DEFAULT_API_BASE)
    api_key = st.text_input(
        "X-Api-Key",
        type="password",
        value=st.secrets.get("AIRLINESIM_API_KEY", "") if hasattr(st, "secrets") else "",
    )
    own_enterprise_id = st.number_input("Your Enterprise ID", min_value=1, value=3313, step=1)
    own_carrier_code = st.text_input("Your Carrier IATA Code", value="FA").strip().upper()

    st.markdown("---")
    st.header("🧭 Trip Search Parameters")
    max_stops = st.selectbox(
        "maxStops",
        options=[0, 1, 2],
        index=1,
        help="Maximum number of intermediate stops allowed (0 = Nonstop only, 1 = Up to 1 stop, 2 = Up to 2 stops).",
    )
    ground_network = st.toggle(
        "Include Ground Network",
        value=True,
        help="Toggles whether ground/rail transfer connections are included in GET /api/v2/distribution-system/trips.",
    )
    departure_offset_h = st.slider(
        "Search Departure Anchor (Hours from Now UTC)",
        min_value=0,
        max_value=24,
        value=0,
        step=1,
        help="Sets the departure timestamp parameter for the trip search window.",
    )

    if st.button("🔄 Clear API Cache", use_container_width=True):
        fetch_trips_endpoint_spec.clear()
        resolve_airport_by_iata.clear()
        fetch_distribution_trips.clear()
        st.rerun()


# --- MAIN HEADER ---
st.title("Aurora Air HK — Route ORS & Transfer Competitiveness Analyzer")
st.caption(
    "One-by-One O&D Route Evaluation, Per-Class Opt-Out & Near-Term Load Pressure Analytics"
)
st.markdown("---")


# --- SECTION 1: ONE-BY-ONE ROUTE & CLASS OPT-OUT BUILDER ---
st.subheader("1. Configure Routes One by One (Per-Route Class Opt-Out)")

col_add1, col_add2, col_add3 = st.columns([2, 3, 1])
with col_add1:
    new_route_input = st.text_input(
        "Enter O&D Route (e.g. SYD-LHR)",
        placeholder="SYD-LHR",
        key="new_route_text",
    ).strip().upper()

with col_add2:
    new_route_classes = st.multiselect(
        "Classes to Check (Default: All 3 — remove to opt out)",
        options=ALL_CABIN_CLASSES,
        default=ALL_CABIN_CLASSES,
        key="new_route_classes",
    )

with col_add3:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    if st.button("➕ Add Route", use_container_width=True):
        if re.match(r"^[A-Z]{3}-[A-Z]{3}$", new_route_input):
            if not new_route_classes:
                st.warning("Select at least one cabin class before adding.")
            else:
                # Replace if route already exists, otherwise append
                existing_idx = next(
                    (i for i, r in enumerate(st.session_state["route_queue"]) if r["route"] == new_route_input),
                    None,
                )
                entry = {"route": new_route_input, "classes": list(new_route_classes)}
                if existing_idx is not None:
                    st.session_state["route_queue"][existing_idx] = entry
                else:
                    st.session_state["route_queue"].append(entry)
                st.rerun()
        else:
            st.error("Format must be `ORG-DST` (e.g., `SYD-LHR`, `MEL-MAN`, `HKG-TPE`).")

# Render active route queue with per-route class opt-out & delete controls
if st.session_state["route_queue"]:
    st.markdown("#### Active Route Queue")
    to_remove = None
    for idx, item in enumerate(st.session_state["route_queue"]):
        r_col1, r_col2, r_col3 = st.columns([1.5, 4.5, 0.8])
        with r_col1:
            st.markdown(f"**`{item['route']}`**")
        with r_col2:
            updated_cls = st.multiselect(
                f"Classes for {item['route']}",
                options=ALL_CABIN_CLASSES,
                default=item["classes"],
                key=f"cls_select_{item['route']}_{idx}",
                label_visibility="collapsed",
            )
            st.session_state["route_queue"][idx]["classes"] = updated_cls
        with r_col3:
            if st.button("🗑️", key=f"del_route_{idx}", help=f"Remove {item['route']}"):
                to_remove = idx

    if to_remove is not None:
        st.session_state["route_queue"].pop(to_remove)
        st.rerun()
else:
    st.info("No routes in queue. Add a route like `SYD-LHR` above to begin.")

st.markdown("---")


# --- SECTION 2: EXECUTE API ANALYSIS & RENDER DASHBOARD SUMMARIES ---
run_clicked = st.button("🚀 Analyze All Queued Routes", type="primary")

if run_clicked:
    if not api_key.strip():
        st.error("Please enter your AirlineSim `X-Api-Key` in the sidebar first.")
    elif not st.session_state["route_queue"]:
        st.warning("Add at least one route to analyze.")
    else:
        now_utc = datetime.now(timezone.utc)
        dep_anchor_dt = now_utc + timedelta(hours=departure_offset_h)
        dep_utc_iso = dep_anchor_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        # Introspect live OpenAPI spec for /api/v2/distribution-system/trips
        spec_params: Dict[str, Any] = {}
        try:
            spec_params = fetch_trips_endpoint_spec(api_base_url)
        except Exception as spec_err:
            st.warning(f"Could not fetch live OpenAPI spec ({spec_err}); using standard v2 parameter names.")

        all_summaries: List[Dict[str, Any]] = []
        all_reports_md: List[str] = []

        for item in st.session_state["route_queue"]:
            route_str = item["route"]
            sel_classes = item["classes"]
            if not sel_classes:
                st.warning(f"Skipping `{route_str}` because all cabin classes were opted out.")
                continue

            org_iata, dst_iata = route_str.split("-")
            with st.spinner(f"Querying `/api/v2/distribution-system/trips` for **{route_str}**..."):
                try:
                    org_ap = resolve_airport_by_iata(api_base_url, api_key, org_iata)
                    dst_ap = resolve_airport_by_iata(api_base_url, api_key, dst_iata)
                    if not org_ap or not dst_ap:
                        st.error(f"Could not resolve airport IDs for `{route_str}`.")
                        continue

                    q_params = build_trips_query_params(
                        spec_params=spec_params,
                        origin_id=int(org_ap["id"]),
                        dest_id=int(dst_ap["id"]),
                        departure_utc_iso=dep_utc_iso,
                        max_stops=max_stops,
                        ground_network=ground_network,
                        selected_classes=sel_classes,
                    )

                    payload, full_req_url = fetch_distribution_trips(
                        base_url=api_base_url,
                        api_key=api_key,
                        query_params=q_params,
                    )

                    df_trips = parse_trips_into_records(
                        payload=payload,
                        own_carrier_code=own_carrier_code,
                        own_enterprise_id=int(own_enterprise_id),
                        selected_classes=sel_classes,
                        now_utc=now_utc,
                    )

                    summary, md_report = compute_route_metrics_and_report(
                        route_label=route_str,
                        df=df_trips,
                        selected_classes=sel_classes,
                        own_code=own_carrier_code,
                    )
                    all_summaries.append(summary)
                    all_reports_md.append(md_report)

                    # --- DASHBOARD ROUTE SUMMARY CARD ---
                    with st.container(border=True):
                        hdr_c1, hdr_c2 = st.columns([2, 3])
                        with hdr_c1:
                            st.markdown(f"### ✈️ {route_str}")
                            st.caption(f"Classes: {', '.join(sel_classes)} | maxStops={max_stops} | Ground={ground_network}")
                        with hdr_c2:
                            st.markdown(f"**Signal:** {summary['status_badge']}")
                            with st.expander("🔍 Verified GET Request URL & OpenAPI Parameters"):
                                st.code(full_req_url, language="text")

                        # Key Decision Metrics Strip
                        m1, m2, m3, m4, m5 = st.columns(5)

                        # 1. Price Difference vs Competitor
                        if summary["price_delta_as"] is not None:
                            m1.metric(
                                f"{own_carrier_code} vs Rival Best Fare",
                                f"AS$ {summary['best_own_price']:,.0f}",
                                delta=f"{summary['price_delta_as']:+,.0f} AS$ ({summary['price_delta_pct']:+.1f}%)",
                                delta_color="inverse",  # Lower price = green
                            )
                        else:
                            m1.metric(
                                f"{own_carrier_code} Best Fare",
                                f"AS$ {summary['best_own_price']:,.0f}" if summary["best_own_price"] else "N/A",
                            )

                        # 2. Travel Time Difference vs Competitor
                        if summary["time_delta_min"] is not None:
                            f_own = summary["fastest_own_min"]
                            m2.metric(
                                f"{own_carrier_code} Fastest Time",
                                f"{f_own // 60}h {f_own % 60:02d}m",
                                delta=f"{summary['time_delta_min']:+d} min vs fastest rival",
                                delta_color="inverse",  # Shorter time = green
                            )
                        else:
                            f_own = summary["fastest_own_min"]
                            m2.metric(
                                f"{own_carrier_code} Fastest Time",
                                f"{f_own // 60}h {f_own % 60:02d}m" if f_own else "N/A",
                            )

                        # 3. Immediate 0-24h Median Availability (replaces raw 72h max)
                        m3.metric(
                            "0–24h Median Avail",
                            f"{summary['imm_24h_median_avail']:.0f} seats",
                            delta=f"{summary['imm_24h_sellout_pct']:.0f}% near sell-out",
                            delta_color="off",
                        )

                        # 4. Urgency-Weighted Availability Index
                        m4.metric(
                            "Urgency-Weighted Avail",
                            f"{summary['weighted_avail_idx']:.1f} seats",
                            help="Exponentially weights near-term flights over unbooked 48-72h departures.",
                        )

                        # 5. 72h Booking Curve (0-24h -> 24-48h -> 48-72h)
                        m5.metric(
                            "Booking Curve (24/48/72h)",
                            summary["booking_curve"],
                            help="Median available seats across 0-24h, 24-48h, and 48-72h buckets.",
                        )

                        # Horizon Availability Chart + Full Markdown Report inside expandable tabs
                        t_chart, t_md, t_raw = st.tabs(
                            ["📊 72h Horizon Booking Curve", "📄 Route Markdown Report", "📋 Itinerary Table"]
                        )
                        with t_chart:
                            if not df_trips.empty:
                                fig_avail = px.box(
                                    df_trips,
                                    x="horizon_bucket",
                                    y="avail_seats",
                                    color="cabin",
                                    points="all",
                                    category_orders={
                                        "horizon_bucket": [
                                            "0-24h (Immediate)",
                                            "24-48h (Mid)",
                                            "48-72h (Far)",
                                        ]
                                    },
                                    labels={
                                        "horizon_bucket": "Departure Window",
                                        "avail_seats": "Available Seats",
                                        "cabin": "Cabin",
                                    },
                                )
                                fig_avail.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10))
                                st.plotly_chart(fig_avail, use_container_width=True)
                        with t_md:
                            st.markdown(md_report)
                        with t_raw:
                            st.dataframe(df_trips, use_container_width=True, hide_index=True)

                except Exception as err:
                    st.error(f"Error analyzing `{route_str}`: {err}")

        # Combined Multi-Route Summary & Download
        if all_summaries:
            st.subheader("📊 Cross-Route Executive Comparison")
            df_exec = pd.DataFrame(all_summaries)[
                [
                    "route",
                    "status_badge",
                    "own_trips",
                    "comp_trips",
                    "price_delta_as",
                    "price_delta_pct",
                    "time_delta_min",
                    "imm_24h_median_avail",
                    "imm_24h_sellout_pct",
                    "weighted_avail_idx",
                    "booking_curve",
                ]
            ]
            st.dataframe(df_exec, use_container_width=True, hide_index=True)

            combined_md = "\n---\n".join(all_reports_md)
            st.download_button(
                "📥 Download Combined Route Analysis Report (.md)",
                data=combined_md,
                file_name=f"aurora_route_analysis_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}.md",
                mime="text/markdown",
            )
