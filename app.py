"""
Aurora Air HK — Distribution System & ORS Route Competitiveness Analyzer
Features:
1. Automatic AIRLINESIM_TOKEN authentication (no UI key prompt)
2. Schema-verified GET /api/v2/distribution-system/trips & /api/v2/airports/search client
3. One-by-one route queue (e.g. SYD-LHR, MEL-MAN, HKG-TPE) with per-route opt-out cabin classes (Y/C/F)
4. Sidebar controls for maxStops (0, 1, 2), Ground Network toggle, Enterprise ID, and Base IATA
5. Time-bucketed availability (0-24h vs 24-48h vs 48-72h), Time-Weighted Avail, Booking Velocity & Spill Risk
6. Per-route Executive Summary Dashboard + full Markdown Report generator
"""

import os
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# --- CONSTANTS ---
DEFAULT_API_BASE = "https://paine.airlinesim.aero"
ALL_CLASSES = ["Economy (Y)", "Business (C)", "First (F)"]
CLASS_CODE_MAP = {
    "Economy (Y)": "Y",
    "Business (C)": "C",
    "First (F)": "F",
}
REVERSE_CLASS_MAP = {
    "ECONOMY": "Y",
    "Y": "Y",
    "BUSINESS": "C",
    "C": "C",
    "FIRST": "F",
    "F": "F",
}

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Aurora Air HK — Route Competitiveness & ORS Analyzer",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --- TOKEN RETRIEVAL (NO UI PROMPT) ---
def get_airlinesim_token() -> str:
    """Reads AIRLINESIM_TOKEN from Streamlit secrets or environment variables."""
    try:
        if "AIRLINESIM_TOKEN" in st.secrets:
            return str(st.secrets["AIRLINESIM_TOKEN"]).strip()
    except Exception:
        pass
    return os.environ.get("AIRLINESIM_TOKEN", "").strip()


# --- QUANTITY & MONEY PARSERS (PER OPENAPI v3 SPEC) ---
def parse_money_as(val: Any) -> Optional[float]:
    """Converts AirlineSim Money objects ({'millesimal': 1234500}) or numbers into AS$."""
    if val is None:
        return None
    if isinstance(val, dict):
        if "millesimal" in val and val["millesimal"] is not None:
            return float(val["millesimal"]) / 1000.0
        if "amount" in val and val["amount"] is not None:
            return float(val["amount"])
        if "value" in val and val["value"] is not None:
            return float(val["value"])
    if isinstance(val, (int, float)):
        return float(val)
    return None


def parse_duration_min(val: Any) -> Optional[float]:
    """Converts AirlineSim Time quantity ({'value': 45, 'unit': 'min'}) or ISO duration to minutes."""
    if val is None:
        return None
    if isinstance(val, dict):
        v = val.get("value")
        u = str(val.get("unit", "min")).lower()
        if v is None:
            return None
        v = float(v)
        if u in ("h", "hr", "hour", "hours"):
            return v * 60.0
        if u in ("s", "sec", "second", "seconds"):
            return v / 60.0
        if u in ("d", "day", "days"):
            return v * 1440.0
        return v
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        m = re.match(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$", val.strip())
        if m:
            hrs = int(m.group(1) or 0)
            mins = int(m.group(2) or 0)
            secs = int(m.group(3) or 0)
            return hrs * 60.0 + mins + secs / 60.0
    return None


def parse_iso_utc(dt_str: Optional[str]) -> Optional[datetime]:
    if not dt_str:
        return None
    s = str(dt_str).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


# --- OPENAPI SPEC INTROSPECTION & API CLIENT ---
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_trips_endpoint_spec(base_url: str) -> Dict[str, Any]:
    """
    Fetches /api/docs/openapi/v3 and extracts exact parameter names and defaults
    for /api/v2/distribution-system/trips and /api/v2/airports/search.
    """
    url = f"{base_url.rstrip('/')}/api/docs/openapi/v3"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    spec = resp.json()

    paths = spec.get("paths", {})
    trips_get = (paths.get("/api/v2/distribution-system/trips") or {}).get("get", {})
    airport_search_get = (paths.get("/api/v2/airports/search") or {}).get("get", {})

    trips_params = {}
    for p in trips_get.get("parameters", []):
        if p.get("in") == "query":
            schema = p.get("schema") or {}
            trips_params[p["name"]] = {
                "required": bool(p.get("required", False)),
                "type": schema.get("type", "string"),
                "default": schema.get("default"),
                "enum": schema.get("enum"),
            }

    search_params = [
        p["name"]
        for p in airport_search_get.get("parameters", [])
        if p.get("in") == "query"
    ]

    return {
        "trips_params": trips_params,
        "airport_search_params": search_params,
    }


def api_get_with_retry(
    url: str, token: str, params: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    headers = {
        "X-Api-Key": token,
        "Accept": "application/json",
    }
    resp = requests.get(url, headers=headers, params=params, timeout=25)
    if resp.status_code == 429:
        retry_after = int(resp.headers.get("Retry-After", "2"))
        time.sleep(min(max(retry_after, 1), 6))
        resp = requests.get(url, headers=headers, params=params, timeout=25)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=3600, show_spinner=False)
def resolve_airport_by_iata(
    base_url: str, token: str, iata_code: str, search_param_names: List[str]
) -> Optional[Dict[str, Any]]:
    """Resolves a 3-letter IATA code into its AirlineSim Airport object (id, coordinates, timeZoneOffset)."""
    code = iata_code.strip().upper()
    url = f"{base_url.rstrip('/')}/api/v2/airports/search"

    # Match query parameter name from OpenAPI spec (commonly 'phrase' or 'query' or 'code')
    query_key = "phrase"
    for candidate in ("phrase", "code", "iataCode", "query", "q"):
        if candidate in search_param_names:
            query_key = candidate
            break

    payload = api_get_with_retry(url, token, params={query_key: code})
    items = payload.get("data", []) if isinstance(payload, dict) else payload

    # Exact IATA match first
    for ap in items:
        if str(ap.get("iataCode", "")).upper() == code:
            return ap
    return items[0] if items else None


def build_trips_query_params(
    spec_params: Dict[str, Any],
    origin_ap: Dict[str, Any],
    dest_ap: Dict[str, Any],
    max_stops: int,
    include_ground: bool,
    window_hours: int = 72,
) -> Dict[str, Any]:
    """
    Constructs the exact query parameter dictionary matching /api/v2/distribution-system/trips
    in the OpenAPI specification without missing any required or optional fields.
    """
    params: Dict[str, Any] = {}
    now_utc = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    end_utc = now_utc + timedelta(hours=window_hours)

    origin_id = origin_ap.get("id")
    dest_id = dest_ap.get("id")
    origin_iata = origin_ap.get("iataCode")
    dest_iata = dest_ap.get("iataCode")

    for pname, meta in spec_params.items():
        pl = pname.lower()
        ptype = meta.get("type", "string")

        # 1. Origin mapping
        if pl in ("origin", "originid", "from", "departureairport", "originairport"):
            params[pname] = origin_id if ptype == "integer" else (origin_id if origin_id is not None else origin_iata)

        # 2. Destination mapping
        elif pl in ("destination", "destinationid", "to", "arrivalairport", "destinationairport"):
            params[pname] = dest_id if ptype == "integer" else (dest_id if dest_id is not None else dest_iata)

        # 3. Max stops mapping
        elif pl in ("maxstops", "stops", "maxconnections", "maxtransfers"):
            params[pname] = int(max_stops)

        # 4. Ground network toggle mapping
        elif "ground" in pl or "surface" in pl or "intermodal" in pl:
            params[pname] = bool(include_ground)

        # 5. Departure / Time window mapping
        elif pl in ("departureafter", "fromtime", "start", "earliestdeparture", "after", "departurefrom"):
            params[pname] = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        elif pl in ("departurebefore", "totime", "end", "latestdeparture", "before", "departureto"):
            params[pname] = end_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        elif pl in ("departure", "date", "time"):
            params[pname] = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        elif pl in ("duration", "window", "hours", "horizon"):
            params[pname] = int(window_hours)

        # 6. Pagination defaults if supported
        elif pl == "pagesize":
            params[pname] = 500
        elif pl == "page":
            params[pname] = 0

        # 7. Populate any other required spec parameter with its schema default
        elif meta.get("required") and meta.get("default") is not None:
            params[pname] = meta["default"]

    # Fallback if spec_params was empty
    if not spec_params:
        params = {
            "origin": origin_id,
            "destination": dest_id,
            "maxStops": int(max_stops),
            "includeGround": bool(include_ground),
        }

    return params


@st.cache_data(ttl=180, show_spinner=False)
def query_route_trips(
    base_url: str,
    token: str,
    origin_iata: str,
    dest_iata: str,
    max_stops: int,
    include_ground: bool,
) -> Dict[str, Any]:
    """Resolves airports and executes GET /api/v2/distribution-system/trips across all pages."""
    spec_info = fetch_trips_endpoint_spec(base_url)
    search_params = spec_info["airport_search_params"]
    trips_spec_params = spec_info["trips_params"]

    orig_ap = resolve_airport_by_iata(base_url, token, origin_iata, search_params)
    dest_ap = resolve_airport_by_iata(base_url, token, dest_iata, search_params)

    if not orig_ap:
        raise ValueError(f"Could not resolve origin IATA code '{origin_iata}'.")
    if not dest_ap:
        raise ValueError(f"Could not resolve destination IATA code '{dest_iata}'.")

    q_params = build_trips_query_params(
        trips_spec_params, orig_ap, dest_ap, max_stops, include_ground, window_hours=72
    )
    endpoint_url = f"{base_url.rstrip('/')}/api/v2/distribution-system/trips"
    full_request_url = f"{endpoint_url}?{urlencode(q_params)}"

    all_trips: List[Dict[str, Any]] = []
    included_enterprises: Dict[str, Dict[str, Any]] = {}
    included_airports: Dict[str, Dict[str, Any]] = {}
    included_flights: Dict[str, Dict[str, Any]] = {}

    page = 0
    total_pages = 1
    while page < total_pages:
        if "page" in q_params:
            q_params["page"] = page
        payload = api_get_with_retry(endpoint_url, token, params=q_params)

        if isinstance(payload, list):
            all_trips.extend(payload)
            break

        all_trips.extend(payload.get("data", []))
        for inc in payload.get("included", []):
            tmpl = inc.get("_template", "")
            res = inc.get("resources", {})
            if tmpl == "/api/v2/enterprises/{id}":
                included_enterprises.update(res)
            elif tmpl == "/api/v2/airports/{id}":
                included_airports.update(res)
            elif tmpl == "/api/v2/flights/{id}":
                included_flights.update(res)

        pag = payload.get("pagination") or {}
        total_pages = int(pag.get("pages", 1))
        page += 1
        if page > 15:
            break

    return {
        "origin_ap": orig_ap,
        "dest_ap": dest_ap,
        "request_url": full_request_url,
        "query_params": q_params,
        "spec_params": list(trips_spec_params.keys()),
        "trips": all_trips,
        "enterprises": included_enterprises,
        "airports": included_airports,
        "flights": included_flights,
    }


# --- TRIP NORMALIZATION & TIME-BUCKETED ANALYTICS ---
def normalize_trip_records(
    bundle: Dict[str, Any],
    enterprise_id: int,
    selected_class_codes: List[str],
) -> pd.DataFrame:
    """
    Normalizes raw trip itineraries into flat per-cabin offer rows, tagging ownership
    (Own Enterprise vs. Competitor), travel duration, layover time, fare, and hours-until-departure.
    """
    now_utc = datetime.now(timezone.utc)
    trips = bundle.get("trips", [])
    enterprises = bundle.get("enterprises", {})
    flights_inc = bundle.get("flights", {})

    rows: List[Dict[str, Any]] = []

    for idx, trip in enumerate(trips):
        legs = trip.get("legs") or trip.get("segments") or []
        stops = trip.get("stops")
        if stops is None:
            stops = max(0, len(legs) - 1) if legs else 0

        # Identify carriers involved
        carrier_ids: Set[int] = set()
        carrier_codes: List[str] = []
        is_ground = bool(trip.get("ground") or trip.get("isGround") or False)

        for seg in legs:
            seg_type = str(seg.get("type", "")).upper()
            if "GROUND" in seg_type or "TRANSFER" in seg_type:
                is_ground = True
            flt_ref = seg.get("flight") or {}
            flt_id = str(flt_ref.get("id", ""))
            flt_obj = flights_inc.get(flt_id, flt_ref)
            carr = flt_obj.get("carrier") or seg.get("carrier") or {}
            cid = carr.get("id")
            if cid is not None:
                carrier_ids.add(int(cid))
                ent_obj = enterprises.get(str(cid), {})
                ccode = ent_obj.get("code") or flt_obj.get("carrierCode") or f"ID:{cid}"
                if ccode not in carrier_codes:
                    carrier_codes.append(str(ccode))

        # Fallback top-level carrier check
        if not carrier_ids and isinstance(trip.get("carrier"), dict):
            cid = trip["carrier"].get("id")
            if cid is not None:
                carrier_ids.add(int(cid))
                ent_obj = enterprises.get(str(cid), {})
                carrier_codes.append(str(ent_obj.get("code", f"ID:{cid}")))

        is_own = enterprise_id in carrier_ids
        is_interline = is_own and len(carrier_ids) > 1
        operator_label = " / ".join(carrier_codes) if carrier_codes else "Unknown"

        # Departure & Arrival timestamps
        dep_str = trip.get("departure") or (legs[0].get("departure") if legs else None)
        arr_str = trip.get("arrival") or (legs[-1].get("arrival") if legs else None)
        dep_dt = parse_iso_utc(dep_str)
        arr_dt = parse_iso_utc(arr_str)

        hours_ahead = (
            (dep_dt - now_utc).total_seconds() / 3600.0 if dep_dt else 36.0
        )

        # Total duration
        dur_min = parse_duration_min(trip.get("duration") or trip.get("travelTime"))
        if dur_min is None and dep_dt and arr_dt:
            dur_min = (arr_dt - dep_dt).total_seconds() / 60.0
        if dur_min is None:
            dur_min = 0.0

        # Layover / Transfer time
        layover_min = parse_duration_min(trip.get("transferTime") or trip.get("layoverTime"))
        if layover_min is None and len(legs) > 1:
            sum_leg_dur = sum(parse_duration_min(s.get("duration")) or 0.0 for s in legs)
            if sum_leg_dur > 0 and dur_min >= sum_leg_dur:
                layover_min = dur_min - sum_leg_dur
            else:
                layover_min = 0.0
        elif layover_min is None:
            layover_min = 0.0

        # ORS / Rating score if exposed by endpoint
        ors_score = trip.get("rating") or trip.get("score") or trip.get("orsScore")

        # Extract cabin offers (fares & seat availability per class)
        offers = (
            trip.get("offers")
            or trip.get("fares")
            or trip.get("cabins")
            or trip.get("classes")
            or []
        )

        # Handle dict-keyed cabin map (e.g. {"ECONOMY": {...}, "BUSINESS": {...}})
        if isinstance(offers, dict):
            offers = [{"cabin": k, **v} for k, v in offers.items() if isinstance(v, dict)]

        if not offers:
            # Synthesize single row if endpoint returns trip-level price/availability
            raw_cls = str(trip.get("cabin") or trip.get("travelClass") or "Y").upper()
            cls_code = REVERSE_CLASS_MAP.get(raw_cls, "Y")
            if cls_code in selected_class_codes:
                price_as = parse_money_as(trip.get("price") or trip.get("fare"))
                avail = trip.get("availableSeats") or trip.get("availability") or trip.get("seatsAvailable")
                cap = trip.get("capacity") or trip.get("totalSeats")
                rows.append(
                    {
                        "trip_idx": idx,
                        "is_own": is_own,
                        "is_interline": is_interline,
                        "is_ground": is_ground,
                        "operator": operator_label,
                        "stops": int(stops),
                        "cabin": cls_code,
                        "price_as": price_as,
                        "avail_seats": int(avail) if avail is not None else None,
                        "capacity": int(cap) if cap is not None else None,
                        "duration_min": float(dur_min),
                        "layover_min": float(layover_min),
                        "hours_ahead": float(hours_ahead),
                        "dep_utc": dep_dt,
                        "ors_score": float(ors_score) if ors_score is not None else None,
                    }
                )
        else:
            for off in offers:
                raw_cls = str(
                    off.get("cabin")
                    or off.get("class")
                    or off.get("compartment")
                    or off.get("code")
                    or "Y"
                ).upper()
                cls_code = REVERSE_CLASS_MAP.get(raw_cls, raw_cls[:1])
                if cls_code not in selected_class_codes:
                    continue

                price_as = parse_money_as(
                    off.get("price") or off.get("fare") or off.get("totalPrice")
                )
                avail = (
                    off.get("availableSeats")
                    if off.get("availableSeats") is not None
                    else off.get("availability", off.get("seats"))
                )
                cap = off.get("capacity") or off.get("totalSeats")

                rows.append(
                    {
                        "trip_idx": idx,
                        "is_own": is_own,
                        "is_interline": is_interline,
                        "is_ground": is_ground,
                        "operator": operator_label,
                        "stops": int(stops),
                        "cabin": cls_code,
                        "price_as": price_as,
                        "avail_seats": int(avail) if avail is not None else None,
                        "capacity": int(cap) if cap is not None else None,
                        "duration_min": float(dur_min),
                        "layover_min": float(layover_min),
                        "hours_ahead": float(hours_ahead),
                        "dep_utc": dep_dt,
                        "ors_score": float(ors_score) if ors_score is not None else None,
                    }
                )

    return pd.DataFrame(rows)


def compute_time_bucketed_availability(df_own: pd.DataFrame) -> Dict[str, Any]:
    """
    Replaces naive 72h max_avail with time-bucketed availability metrics:
      - Bucket 1 (0-24h): Mature bookings where booking waves have materialized
      - Bucket 2 (24-48h): Mid-horizon active booking window
      - Bucket 3 (48-72h): Far horizon (mostly unbooked baseline)
      - Time-Weighted Avail: 60% (0-24h) + 30% (24-48h) + 10% (48-72h)
      - Booking Velocity: Drop in average open seats from (48-72h) -> (0-24h)
      - Spill Risk (%): Share of 0-36h flights with <= 5 open seats (or < 10% remaining)
    """
    valid = df_own.dropna(subset=["avail_seats"]).copy()
    if valid.empty:
        return {
            "avail_0_24": None,
            "min_0_24": None,
            "avail_24_48": None,
            "avail_48_72": None,
            "weighted_avail": None,
            "booking_velocity": None,
            "spill_risk_pct": None,
            "bucket_df": pd.DataFrame(),
        }

    # Deduplicate by physical departure + cabin so connecting combinations don't double-count seats
    dedup = valid.drop_duplicates(subset=["dep_utc", "cabin", "operator"])

    b1 = dedup[(dedup["hours_ahead"] >= 0) & (dedup["hours_ahead"] <= 24)]
    b2 = dedup[(dedup["hours_ahead"] > 24) & (dedup["hours_ahead"] <= 48)]
    b3 = dedup[(dedup["hours_ahead"] > 48) & (dedup["hours_ahead"] <= 72)]
    near = dedup[(dedup["hours_ahead"] >= 0) & (dedup["hours_ahead"] <= 36)]

    a1 = float(b1["avail_seats"].mean()) if not b1.empty else None
    m1 = int(b1["avail_seats"].min()) if not b1.empty else None
    a2 = float(b2["avail_seats"].mean()) if not b2.empty else None
    a3 = float(b3["avail_seats"].mean()) if not b3.empty else None

    # Time-weighted availability across populated buckets
    weights = []
    vals = []
    if a1 is not None:
        weights.append(0.60)
        vals.append(a1)
    if a2 is not None:
        weights.append(0.30)
        vals.append(a2)
    if a3 is not None:
        weights.append(0.10)
        vals.append(a3)
    weighted_avail = (
        sum(w * v for w, v in zip(weights, vals)) / sum(weights) if weights else None
    )

    booking_velocity = (a3 - a1) if (a1 is not None and a3 is not None) else None

    # Spill risk: % of near-term flights (0-36h) nearly sold out (<= 5 seats or < 10% cap)
    if not near.empty:
        spilled = 0
        for _, r in near.iterrows():
            av = r["avail_seats"]
            cp = r["capacity"]
            if (cp and cp > 0 and (av / cp) < 0.10) or (av <= 5):
                spilled += 1
        spill_risk_pct = (spilled / len(near)) * 100.0
    else:
        spill_risk_pct = 0.0

    bucket_rows = []
    for label, sub in [
        ("0–24h (Mature Wave)", b1),
        ("24–48h (Mid Window)", b2),
        ("48–72h (Unfilled Baseline)", b3),
    ]:
        if not sub.empty:
            bucket_rows.append(
                {
                    "Horizon": label,
                    "Flight Offers": len(sub),
                    "Avg Open Seats": round(float(sub["avail_seats"].mean()), 1),
                    "Min Open Seats": int(sub["avail_seats"].min()),
                    "Median Open Seats": round(float(sub["avail_seats"].median()), 1),
                }
            )

    return {
        "avail_0_24": a1,
        "min_0_24": m1,
        "avail_24_48": a2,
        "avail_48_72": a3,
        "weighted_avail": weighted_avail,
        "booking_velocity": booking_velocity,
        "spill_risk_pct": spill_risk_pct,
        "bucket_df": pd.DataFrame(bucket_rows),
    }


def generate_route_markdown_report(
    route_str: str,
    bundle: Dict[str, Any],
    df: pd.DataFrame,
    selected_classes: List[str],
    avail_stats: Dict[str, Any],
    metrics: Dict[str, Any],
) -> str:
    """Generates a structured Markdown competitiveness report for a single route."""
    orig_ap = bundle["origin_ap"]
    dest_ap = bundle["dest_ap"]
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        f"# Route Competitiveness & ORS Report: {route_str}",
        f"- **Generated:** {now_str}",
        f"- **Origin:** {orig_ap.get('iataCode')} — {orig_ap.get('longName', '')} (UTC{int((orig_ap.get('timeZoneOffset') or {}).get('value', 0)) // 60:+d})",
        f"- **Destination:** {dest_ap.get('iataCode')} — {dest_ap.get('longName', '')} (UTC{int((dest_ap.get('timeZoneOffset') or {}).get('value', 0)) // 60:+d})",
        f"- **Evaluated Cabins:** {', '.join(selected_classes)}",
        f"- **API Query:** `{bundle['request_url']}`",
        "",
        "## 1. Executive Summary",
        f"- **Total Market Itineraries (72h):** {metrics['total_itineraries']} (Own: {metrics['own_itineraries']} | Competitors: {metrics['comp_itineraries']} | Share: {metrics['itinerary_share_pct']:.1f}%)",
        f"- **Fare Competitiveness (Avg):** Own **AS$ {metrics['own_avg_price']:,.0f}** vs. Competitor **AS$ {metrics['comp_avg_price']:,.0f}** ({metrics['price_diff_as']:+,.0f} AS$ / {metrics['price_diff_pct']:+.1f}%)",
        f"- **Travel Time Competitiveness (Avg):** Own **{metrics['own_avg_dur']:.0f} min** vs. Competitor **{metrics['comp_avg_dur']:.0f} min** ({metrics['dur_diff_min']:+.0f} min)",
        f"- **0–24h Mature Seat Availability:** Avg **{metrics['avail_0_24_str']}** open seats (Min: **{metrics['min_0_24_str']}** | Time-Weighted Avail: **{metrics['weighted_avail_str']}** | Near-Term Spill Risk: **{metrics['spill_risk_str']}**)",
        f"- **Strategic Assessment:** {metrics['recommendation']}",
        "",
        "## 2. Cabin-by-Cabin Breakdown",
        "| Cabin | Own Avg Fare | Comp Avg Fare | Fare Delta | Own Avg Time | Comp Avg Time | 0–24h Avg Open Seats |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cls_label in selected_classes:
        c_code = CLASS_CODE_MAP[cls_label]
        sub = df[df["cabin"] == c_code]
        own_c = sub[sub["is_own"]]
        comp_c = sub[~sub["is_own"]]

        o_p = own_c["price_as"].mean() if not own_c["price_as"].dropna().empty else None
        c_p = comp_c["price_as"].mean() if not comp_c["price_as"].dropna().empty else None
        p_delta = f"{o_p - c_p:+,.0f} AS$" if (o_p is not None and c_p is not None) else "N/A"

        o_t = f"{own_c['duration_min'].mean():.0f}m" if not own_c.empty else "—"
        c_t = f"{comp_c['duration_min'].mean():.0f}m" if not comp_c.empty else "—"

        own_near = own_c[(own_c["hours_ahead"] >= 0) & (own_c["hours_ahead"] <= 24)]
        av_24 = (
            f"{own_near['avail_seats'].mean():.1f}"
            if not own_near["avail_seats"].dropna().empty
            else "—"
        )

        lines.append(
            f"| {cls_label} | {f'AS$ {o_p:,.0f}' if o_p else '—'} | {f'AS$ {c_p:,.0f}' if c_p else '—'} | {p_delta} | {o_t} | {c_t} | {av_24} |"
        )

    lines.extend(["", "## 3. Top Competing Operators on This O&D"])
    if not df.empty:
        op_summary = (
            df.groupby(["operator", "is_own"], as_index=False)
            .agg(
                offers=("trip_idx", "count"),
                min_stops=("stops", "min"),
                avg_fare=("price_as", "mean"),
                avg_time_min=("duration_min", "mean"),
                avg_layover_min=("layover_min", "mean"),
            )
            .sort_values(["is_own", "offers"], ascending=[False, False])
        )
        lines.append(
            "| Operator | Role | Offers | Min Stops | Avg Fare (AS$) | Avg Travel Time | Avg Layover |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for _, r in op_summary.head(12).iterrows():
            role = "**OWN**" if r["is_own"] else "Competitor"
            fare_s = f"{r['avg_fare']:,.0f}" if pd.notna(r["avg_fare"]) else "N/A"
            lines.append(
                f"| {r['operator']} | {role} | {r['offers']} | {r['min_stops']} | {fare_s} | {r['avg_time_min']:.0f} min | {r['avg_layover_min']:.0f} min |"
            )

    return "\n".join(lines)


# --- SESSION STATE INITIALIZATION ---
if "route_configs" not in st.session_state:
    st.session_state.route_configs = [
        {"route": "HKG-TPE", "classes": list(ALL_CLASSES)},
    ]


# --- SIDEBAR: SETTINGS (NO API KEY INPUT) ---
with st.sidebar:
    st.header("🏢 Enterprise & Hub")
    enterprise_id = st.number_input("Enterprise ID", min_value=1, value=3313, step=1)
    hub_iata = st.text_input("Base / Hub IATA Code", value="HKG", max_chars=3).strip().upper()

    st.markdown("---")
    st.header("🧭 Distribution Search Rules")
    max_stops = st.selectbox(
        "Max Stops (`maxStops`)",
        options=[0, 1, 2],
        index=1,
        help="0 = Nonstop only, 1 = Up to 1 connection, 2 = Up to 2 connections.",
    )
    include_ground = st.toggle(
        "Include Ground Network",
        value=True,
        help="Include surface/ground transfer connections in /api/v2/distribution-system/trips.",
    )

    st.markdown("---")
    if st.button("🔄 Clear API Cache", use_container_width=True):
        fetch_trips_endpoint_spec.clear()
        resolve_airport_by_iata.clear()
        query_route_trips.clear()
        st.rerun()


# --- MAIN HEADER ---
st.title("Aurora Air HK — Route Competitiveness & ORS Analyzer")
st.caption(
    "One-by-one O&D Distribution Analysis, Time-Bucketed Seat Availability & Competitor Benchmarking"
)

token = get_airlinesim_token()
if not token:
    st.error(
        "Missing `AIRLINESIM_TOKEN`. Configure `AIRLINESIM_TOKEN` in your environment variables or Streamlit secrets."
    )
    st.stop()

st.markdown("---")


# --- SECTION 1: ONE-BY-ONE ROUTE QUEUE WITH OPT-OUT CABIN CLASSES ---
st.subheader("1. Configure Routes to Analyze (One by One)")

col_add1, col_add2 = st.columns([2, 1])
with col_add1:
    new_route_input = st.text_input(
        "Add Route (Format: ORIGIN-DEST, e.g., SYD-LHR, MEL-MAN, HKG-TPE)",
        placeholder="e.g. HKG-SIN",
        key="new_route_text",
    ).strip().upper()
with col_add2:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    if st.button("➕ Add Route", use_container_width=True):
        if re.match(r"^[A-Z]{3}-[A-Z]{3}$", new_route_input):
            existing = [r["route"] for r in st.session_state.route_configs]
            if new_route_input not in existing:
                st.session_state.route_configs.append(
                    {"route": new_route_input, "classes": list(ALL_CLASSES)}
                )
                st.rerun()
            else:
                st.warning(f"{new_route_input} is already in your route list.")
        else:
            st.warning("Enter a valid 3-letter IATA pair separated by a hyphen (e.g. `SYD-LHR`).")

if not st.session_state.route_configs:
    st.info("No routes queued yet. Enter an O&D pair above (e.g. `HKG-TPE`) and click **Add Route**.")
else:
    st.markdown("**Queued Routes & Cabin Selection** *(All 3 classes enabled by default — uncheck to opt out)*:")
    to_remove = None
    for idx, cfg in enumerate(st.session_state.route_configs):
        rc1, rc2, rc3, rc4, rc5 = st.columns([1.4, 1.2, 1.2, 1.2, 0.6])
        with rc1:
            st.markdown(f"### `{cfg['route']}`")
        with rc2:
            y_on = st.checkbox(
                "Economy (Y)",
                value=("Economy (Y)" in cfg["classes"]),
                key=f"chk_y_{idx}_{cfg['route']}",
            )
        with rc3:
            c_on = st.checkbox(
                "Business (C)",
                value=("Business (C)" in cfg["classes"]),
                key=f"chk_c_{idx}_{cfg['route']}",
            )
        with rc4:
            f_on = st.checkbox(
                "First (F)",
                value=("First (F)" in cfg["classes"]),
                key=f"chk_f_{idx}_{cfg['route']}",
            )
        with rc5:
            if st.button("🗑️", key=f"del_{idx}_{cfg['route']}", help="Remove route"):
                to_remove = idx

        updated_classes = []
        if y_on:
            updated_classes.append("Economy (Y)")
        if c_on:
            updated_classes.append("Business (C)")
        if f_on:
            updated_classes.append("First (F)")
        st.session_state.route_configs[idx]["classes"] = updated_classes

    if to_remove is not None:
        st.session_state.route_configs.pop(to_remove)
        st.rerun()

st.markdown("---")


# --- SECTION 2: RUN ANALYSIS & EXECUTIVE SUMMARY DASHBOARD ---
run_clicked = st.button("🚀 Analyze All Queued Routes", type="primary", use_container_width=True)

if run_clicked or st.session_state.get("analysis_active", False):
    st.session_state.analysis_active = True

    for cfg in st.session_state.route_configs:
        route_str = cfg["route"]
        selected_classes = cfg["classes"]
        orig_iata, dest_iata = route_str.split("-")

        st.markdown(f"## 📊 Route Dashboard: `{route_str}`")

        if not selected_classes:
            st.warning(f"All cabin classes were opted out for `{route_str}`. Enable at least one class above.")
            st.markdown("---")
            continue

        selected_codes = [CLASS_CODE_MAP[c] for c in selected_classes]

        try:
            with st.spinner(f"Querying AirlineSim Distribution System for {route_str}..."):
                bundle = query_route_trips(
                    base_url=DEFAULT_API_BASE,
                    token=token,
                    origin_iata=orig_iata,
                    dest_iata=dest_iata,
                    max_stops=int(max_stops),
                    include_ground=bool(include_ground),
                )
        except Exception as exc:
            st.error(f"Failed to fetch `{route_str}`: {exc}")
            st.markdown("---")
            continue

        with st.expander(f"🔗 Verified GET Request URL for {route_str}"):
            st.code(bundle["request_url"], language="text")
            st.caption(f"OpenAPI `/api/v2/distribution-system/trips` parameters detected: `{bundle['spec_params']}`")

        df = normalize_trip_records(bundle, int(enterprise_id), selected_codes)

        if df.empty:
            st.warning(
                f"No matching itineraries returned for `{route_str}` with `maxStops={max_stops}` and cabins `{', '.join(selected_codes)}`."
            )
            st.markdown("---")
            continue

        df_own = df[df["is_own"]]
        df_comp = df[~df["is_own"]]

        # Core KPI calculations
        total_itin = df["trip_idx"].nunique()
        own_itin = df_own["trip_idx"].nunique()
        comp_itin = df_comp["trip_idx"].nunique()
        itin_share = (own_itin / total_itin * 100.0) if total_itin > 0 else 0.0

        own_avg_price = float(df_own["price_as"].mean()) if not df_own["price_as"].dropna().empty else 0.0
        comp_avg_price = float(df_comp["price_as"].mean()) if not df_comp["price_as"].dropna().empty else 0.0
        price_diff_as = (own_avg_price - comp_avg_price) if (own_avg_price and comp_avg_price) else 0.0
        price_diff_pct = ((price_diff_as / comp_avg_price) * 100.0) if comp_avg_price else 0.0

        own_avg_dur = float(df_own["duration_min"].mean()) if not df_own.empty else 0.0
        comp_avg_dur = float(df_comp["duration_min"].mean()) if not df_comp.empty else 0.0
        dur_diff_min = (own_avg_dur - comp_avg_dur) if (own_avg_dur and comp_avg_dur) else 0.0

        avail_stats = compute_time_bucketed_availability(df_own)
        a_0_24 = avail_stats["avail_0_24"]
        m_0_24 = avail_stats["min_0_24"]
        w_avail = avail_stats["weighted_avail"]
        vel = avail_stats["booking_velocity"]
        spill = avail_stats["spill_risk_pct"]

        avail_0_24_str = f"{a_0_24:.1f} seats" if a_0_24 is not None else "N/A"
        min_0_24_str = f"{m_0_24}" if m_0_24 is not None else "N/A"
        weighted_avail_str = f"{w_avail:.1f} seats" if w_avail is not None else "N/A"
        spill_risk_str = f"{spill:.0f}%" if spill is not None else "N/A"

        # Automated Decision Insight
        if own_itin == 0:
            rec = "Unserved by your enterprise in this window — evaluate market entry using competitor fare/time benchmarks."
        elif spill is not None and spill >= 40 and price_diff_pct <= 0:
            rec = "High near-term spill risk (≥40% of 0–36h flights nearly full) while priced at or below competitors — raise fares or upgauge aircraft."
        elif dur_diff_min > 45:
            rec = f"Travel time is {dur_diff_min:.0f} min slower than competitors — tighten hub connection bank to improve ORS ranking."
        elif price_diff_pct > 15 and (a_0_24 is not None and a_0_24 > 35):
            rec = f"Fares are {price_diff_pct:.1f}% above market with high 0–24h open seats — trim fare levels to stimulate load."
        else:
            rec = "Competitive fare-to-time positioning with healthy near-term booking absorption."

        metrics_dict = {
            "total_itineraries": total_itin,
            "own_itineraries": own_itin,
            "comp_itineraries": comp_itin,
            "itinerary_share_pct": itin_share,
            "own_avg_price": own_avg_price,
            "comp_avg_price": comp_avg_price,
            "price_diff_as": price_diff_as,
            "price_diff_pct": price_diff_pct,
            "own_avg_dur": own_avg_dur,
            "comp_avg_dur": comp_avg_dur,
            "dur_diff_min": dur_diff_min,
            "avail_0_24_str": avail_0_24_str,
            "min_0_24_str": min_0_24_str,
            "weighted_avail_str": weighted_avail_str,
            "spill_risk_str": spill_risk_str,
            "recommendation": rec,
        }

        # --- EXECUTIVE SUMMARY KPI CARDS ---
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(
            "Itinerary Share",
            f"{itin_share:.1f}%",
            f"{own_itin} own / {comp_itin} comp",
        )
        k2.metric(
            "Fare vs. Competitors",
            f"AS$ {own_avg_price:,.0f}" if own_avg_price else "No Own Fare",
            f"{price_diff_as:+,.0f} AS$ ({price_diff_pct:+.1f}%)" if (own_avg_price and comp_avg_price) else "—",
            delta_color="inverse",
        )
        k3.metric(
            "Travel Time vs. Comp",
            f"{own_avg_dur:.0f} min" if own_avg_dur else "—",
            f"{dur_diff_min:+.0f} min vs market" if (own_avg_dur and comp_avg_dur) else "—",
            delta_color="inverse",
        )
        k4.metric(
            "0–24h Mature Open Seats",
            avail_0_24_str,
            f"Weighted 72h: {weighted_avail_str}",
        )
        k5.metric(
            "Near-Term Spill Risk",
            spill_risk_str,
            f"24h Velocity: {vel:+.1f} seats" if vel is not None else "0–36h <10% open",
            delta_color="inverse",
        )

        st.info(f"**Decision Insight:** {rec}")

        # --- VISUAL ANALYTICS: TIME-BUCKETED AVAILABILITY & COMPETITOR SCATTER ---
        c_left, c_right = st.columns(2)

        with c_left:
            st.markdown("#### 🕒 Horizon Seat Decay (0–24h vs. 24–48h vs. 48–72h)")
            bdf = avail_stats["bucket_df"]
            if not bdf.empty:
                fig_avail = go.Figure()
                fig_avail.add_trace(
                    go.Bar(
                        x=bdf["Horizon"],
                        y=bdf["Avg Open Seats"],
                        name="Avg Open Seats",
                        marker_color="#1f77b4",
                        text=bdf["Avg Open Seats"],
                        textposition="auto",
                    )
                )
                fig_avail.add_trace(
                    go.Bar(
                        x=bdf["Horizon"],
                        y=bdf["Min Open Seats"],
                        name="Min Open Seats (Tightest Flight)",
                        marker_color="#ff7f0e",
                        text=bdf["Min Open Seats"],
                        textposition="auto",
                    )
                )
                fig_avail.update_layout(
                    barmode="group",
                    height=330,
                    margin=dict(l=10, r=10, t=20, b=20),
                    yaxis_title="Available Seats",
                )
                st.plotly_chart(fig_avail, use_container_width=True)
            else:
                st.caption("No own-carrier seat availability telemetry in this window.")

        with c_right:
            st.markdown("#### ⚖️ Fare vs. Travel Time Positioning")
            plot_df = df.dropna(subset=["price_as"]).copy()
            if not plot_df.empty:
                plot_df["Group"] = plot_df["is_own"].map(
                    {True: "Own Enterprise", False: "Competitor"}
                )
                fig_comp = px.scatter(
                    plot_df,
                    x="duration_min",
                    y="price_as",
                    color="Group",
                    symbol="cabin",
                    hover_data=["operator", "stops", "layover_min", "avail_seats"],
                    color_discrete_map={
                        "Own Enterprise": "#00cc96",
                        "Competitor": "#ef553b",
                    },
                    labels={
                        "duration_min": "Total Travel Time (min)",
                        "price_as": "Fare (AS$)",
                    },
                )
                fig_comp.update_layout(
                    height=330,
                    margin=dict(l=10, r=10, t=20, b=20),
                )
                st.plotly_chart(fig_comp, use_container_width=True)
            else:
                st.caption("No fare data available for scatter plotting.")

        # --- MARKDOWN REPORT EXPANDER & DOWNLOAD ---
        md_report = generate_route_markdown_report(
            route_str=route_str,
            bundle=bundle,
            df=df,
            selected_classes=selected_classes,
            avail_stats=avail_stats,
            metrics=metrics_dict,
        )
        with st.expander(f"📄 View / Download Full Markdown Report ({route_str})", expanded=False):
            st.markdown(md_report)
            st.download_button(
                f"📥 Download {route_str}_report.md",
                data=md_report,
                file_name=f"{route_str}_competitiveness_report.md",
                mime="text/markdown",
                key=f"dl_md_{route_str}",
            )

        st.markdown("---")
