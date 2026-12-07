"""
Aurora Air HK — Distribution System & ORS Route Competitiveness Analyzer
Features:
1. Local airports.json ingestion from repo root (0 API calls spent on airport ID lookups)
2. Strict pageSize=50 enforcement + Sliding-Window Rate Limiter (Max 5 requests per 60 seconds)
3. Automatic AIRLINESIM_TOKEN authentication (no UI key prompt)
4. Exact GET /api/v2/distribution-system/trips query format:
   originId, destinationId, serviceClass, searchType=ONEWAY, capacity=0,
   maxStops, useGroundNetwork, matchInboundCarrier=false, page=0, pageSize=50
5. Sidebar controls: Enterprise ID, Airline IATA Code (e.g. FA), maxStops (0/1/2), useGroundNetwork toggle
6. One-by-one route queue with per-route opt-out cabin toggles (Y, C, F)
7. Time-bucketed availability (0-24h, 24-48h, 48-72h), Time-Weighted Avail, Booking Velocity & Spill Risk
8. Per-route Executive Summary Dashboard + full Markdown Report generator
"""

import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlencode

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# --- CONSTANTS ---
DEFAULT_API_BASE = "https://paine.airlinesim.aero"
MAX_PAGE_SIZE = 50
MAX_REQUESTS_PER_MINUTE = 5
RATE_WINDOW_SECONDS = 61.0  # 60s rolling window + 1s safety buffer
AIRPORTS_JSON_PATH = "airports.json"

ALL_CLASSES = ["Economy (Y)", "Business (C)", "First (F)"]
CLASS_CODE_MAP = {
    "Economy (Y)": "Y",
    "Business (C)": "C",
    "First (F)": "F",
}

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Aurora Air HK — Route Competitiveness & ORS Analyzer",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --- TOKEN RETRIEVAL ---
def get_airlinesim_token() -> str:
    """Reads AIRLINESIM_TOKEN from Streamlit secrets or environment variables."""
    try:
        if "AIRLINESIM_TOKEN" in st.secrets:
            return str(st.secrets["AIRLINESIM_TOKEN"]).strip()
    except Exception:
        pass
    return os.environ.get("AIRLINESIM_TOKEN", "").strip()


# --- LOCAL AIRPORTS.JSON LOADER ---
@st.cache_data(show_spinner=False)
def load_local_airports_index(filepath: str = AIRPORTS_JSON_PATH) -> Dict[str, Dict[str, Any]]:
    """
    Loads airports.json from the repository root and indexes every airport by 3-letter IATA code.
    Supports list-of-dicts, dict-keyed maps, and AirlineSim API wrapper payloads ({'data': [...]}).
    """
    if not os.path.exists(filepath):
        return {}

    with open(filepath, "r", encoding="utf-8-sig") as f:
        raw = json.load(f)

    records: List[Dict[str, Any]] = []
    if isinstance(raw, list):
        records = [x for x in raw if isinstance(x, dict)]
    elif isinstance(raw, dict):
        if isinstance(raw.get("data"), list):
            records.extend(x for x in raw["data"] if isinstance(x, dict))
        if isinstance(raw.get("included"), list):
            for inc in raw["included"]:
                if isinstance(inc, dict) and isinstance(inc.get("resources"), dict):
                    records.extend(
                        v for v in inc["resources"].values() if isinstance(v, dict)
                    )
        if not records:
            for k, v in raw.items():
                if isinstance(v, dict):
                    item = dict(v)
                    if "iataCode" not in item and len(str(k).strip()) == 3:
                        item["iataCode"] = str(k).strip().upper()
                    records.append(item)

    iata_index: Dict[str, Dict[str, Any]] = {}
    for ap in records:
        iata = str(
            ap.get("iataCode") or ap.get("iata") or ap.get("code") or ""
        ).strip().upper()
        if len(iata) == 3 and ap.get("id") is not None:
            iata_index[iata] = {
                **ap,
                "id": int(ap["id"]),
                "iataCode": iata,
            }

    return iata_index


# --- SLIDING-WINDOW RATE LIMITER (5 REQUESTS / 60 SECONDS) ---
def wait_for_rate_limit_slot(
    label: str = "API request",
    status_placeholder: Optional[Any] = None,
) -> None:
    """
    Ensures no more than 5 API calls occur within any rolling 61-second window.
    Displays a live countdown timer if pacing is required.
    """
    if "api_call_timestamps" not in st.session_state:
        st.session_state.api_call_timestamps = []

    now = time.monotonic()
    st.session_state.api_call_timestamps = [
        ts for ts in st.session_state.api_call_timestamps if (now - ts) < RATE_WINDOW_SECONDS
    ]

    if len(st.session_state.api_call_timestamps) >= MAX_REQUESTS_PER_MINUTE:
        oldest_ts = min(st.session_state.api_call_timestamps)
        wait_sec = RATE_WINDOW_SECONDS - (now - oldest_ts)
        if wait_sec > 0:
            rem = int(wait_sec) + 1
            for s in range(rem, 0, -1):
                msg = (
                    f"⏳ Rate limit guard (max 5 req/min): waiting **{s}s** "
                    f"before `{label}`..."
                )
                if status_placeholder is not None:
                    status_placeholder.warning(msg)
                time.sleep(1.0)
            if status_placeholder is not None:
                status_placeholder.empty()

    st.session_state.api_call_timestamps.append(time.monotonic())


# --- QUANTITY & MONEY PARSERS (OPENAPI v3 SPEC) ---
def parse_money_as(val: Any) -> Optional[float]:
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


# --- RATE-LIMITED API CLIENT ---
def api_get_rate_limited(
    url: str,
    token: str,
    params: Optional[Dict[str, Any]] = None,
    label: str = "API request",
    status_placeholder: Optional[Any] = None,
) -> Dict[str, Any]:
    headers = {
        "X-Api-Key": token,
        "Accept": "application/json",
    }
    wait_for_rate_limit_slot(label=label, status_placeholder=status_placeholder)
    resp = requests.get(url, headers=headers, params=params, timeout=25)

    if resp.status_code == 429:
        retry_after = int(resp.headers.get("Retry-After", "60"))
        wait_s = min(max(retry_after, 5), 65)
        for s in range(wait_s, 0, -1):
            if status_placeholder is not None:
                status_placeholder.warning(
                    f"🛑 Server returned `429 Too Many Requests`. Cooling down **{s}s**..."
                )
            time.sleep(1.0)
        if status_placeholder is not None:
            status_placeholder.empty()
        st.session_state.api_call_timestamps.append(time.monotonic())
        resp = requests.get(url, headers=headers, params=params, timeout=25)

    resp.raise_for_status()
    return resp.json()


def resolve_airport_by_iata(
    base_url: str,
    token: str,
    iata_code: str,
    local_airports: Dict[str, Dict[str, Any]],
    status_placeholder: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """
    Resolves a 3-letter IATA code from local airports.json first (0 API requests),
    falling back to /api/v2/airports/search only if not found locally.
    """
    code = iata_code.strip().upper()

    if code in local_airports:
        return local_airports[code]

    if "airport_fallback_cache" not in st.session_state:
        st.session_state.airport_fallback_cache = {}
    if code in st.session_state.airport_fallback_cache:
        return st.session_state.airport_fallback_cache[code]

    url = f"{base_url.rstrip('/')}/api/v2/airports/search"
    payload = api_get_rate_limited(
        url,
        token,
        params={"phrase": code},
        label=f"Fallback airport lookup ({code})",
        status_placeholder=status_placeholder,
    )
    items = payload.get("data", []) if isinstance(payload, dict) else payload

    matched = None
    for ap in items:
        if str(ap.get("iataCode", "")).upper() == code:
            matched = ap
            break
    if not matched and items:
        matched = items[0]

    if matched:
        st.session_state.airport_fallback_cache[code] = matched
    return matched


def query_route_trips_by_class(
    base_url: str,
    token: str,
    origin_iata: str,
    dest_iata: str,
    service_classes: Tuple[str, ...],
    max_stops: int,
    use_ground_network: bool,
    local_airports: Dict[str, Dict[str, Any]],
    page_size: int = MAX_PAGE_SIZE,
    status_placeholder: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Resolves airport IDs from airports.json and executes 1 rate-limited GET per selected serviceClass
    with pageSize capped at 50:
    ?originId=...&destinationId=...&serviceClass=...&searchType=ONEWAY&capacity=0&maxStops=...&useGroundNetwork=...&matchInboundCarrier=false&page=0&pageSize=50
    """
    if "trips_cache" not in st.session_state:
        st.session_state.trips_cache = {}

    effective_page_size = min(int(page_size), MAX_PAGE_SIZE)

    orig_ap = resolve_airport_by_iata(
        base_url, token, origin_iata, local_airports, status_placeholder
    )
    dest_ap = resolve_airport_by_iata(
        base_url, token, dest_iata, local_airports, status_placeholder
    )

    if not orig_ap:
        raise ValueError(f"Could not resolve origin IATA code '{origin_iata}'.")
    if not dest_ap:
        raise ValueError(f"Could not resolve destination IATA code '{dest_iata}'.")

    origin_id = int(orig_ap["id"])
    dest_id = int(dest_ap["id"])
    endpoint_url = f"{base_url.rstrip('/')}/api/v2/distribution-system/trips"

    trips_by_class: Dict[str, List[Dict[str, Any]]] = {}
    request_urls: List[str] = []
    included_enterprises: Dict[str, Dict[str, Any]] = {}
    included_airports: Dict[str, Dict[str, Any]] = {}
    included_flights: Dict[str, Dict[str, Any]] = {}

    for svc_class in service_classes:
        cache_key = (
            origin_id,
            dest_id,
            svc_class,
            int(max_stops),
            bool(use_ground_network),
            effective_page_size,
        )

        q_params = {
            "originId": origin_id,
            "destinationId": dest_id,
            "serviceClass": svc_class,
            "searchType": "ONEWAY",
            "capacity": 0,
            "maxStops": int(max_stops),
            "useGroundNetwork": str(bool(use_ground_network)).lower(),
            "matchInboundCarrier": "false",
            "page": 0,
            "pageSize": effective_page_size,
        }
        full_url = f"{endpoint_url}?{urlencode(q_params)}"
        request_urls.append(full_url)

        if cache_key in st.session_state.trips_cache:
            payload = st.session_state.trips_cache[cache_key]
        else:
            payload = api_get_rate_limited(
                endpoint_url,
                token,
                params=q_params,
                label=f"{origin_iata}-{dest_iata} Class {svc_class}",
                status_placeholder=status_placeholder,
            )
            st.session_state.trips_cache[cache_key] = payload

        if isinstance(payload, list):
            trips_by_class[svc_class] = payload
            continue

        trips_by_class[svc_class] = payload.get("data", [])
        for inc in payload.get("included", []):
            tmpl = inc.get("_template", "")
            res = inc.get("resources", {})
            if tmpl == "/api/v2/enterprises/{id}":
                included_enterprises.update(res)
            elif tmpl == "/api/v2/airports/{id}":
                included_airports.update(res)
            elif tmpl == "/api/v2/flights/{id}":
                included_flights.update(res)

    return {
        "origin_ap": orig_ap,
        "dest_ap": dest_ap,
        "request_urls": request_urls,
        "trips_by_class": trips_by_class,
        "enterprises": included_enterprises,
        "airports": included_airports,
        "flights": included_flights,
    }


# --- TRIP NORMALIZATION & TIME-BUCKETED ANALYTICS ---
def normalize_trip_records(
    bundle: Dict[str, Any],
    enterprise_id: int,
    airline_iata: str,
) -> pd.DataFrame:
    now_utc = datetime.now(timezone.utc)
    trips_by_class = bundle.get("trips_by_class", {})
    enterprises = bundle.get("enterprises", {})
    flights_inc = bundle.get("flights", {})
    target_iata = airline_iata.strip().upper()

    rows: List[Dict[str, Any]] = []
    global_idx = 0

    for svc_class, trips in trips_by_class.items():
        for trip in trips:
            global_idx += 1
            legs = trip.get("legs") or trip.get("segments") or []
            stops = trip.get("stops")
            if stops is None:
                stops = max(0, len(legs) - 1) if legs else 0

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
                    ccode = (
                        ent_obj.get("code")
                        or flt_obj.get("carrierCode")
                        or f"ID:{cid}"
                    )
                    if str(ccode).upper() not in [c.upper() for c in carrier_codes]:
                        carrier_codes.append(str(ccode).upper())
                elif flt_obj.get("carrierCode"):
                    ccode = str(flt_obj["carrierCode"]).upper()
                    if ccode not in carrier_codes:
                        carrier_codes.append(ccode)

            if not carrier_ids and isinstance(trip.get("carrier"), dict):
                cid = trip["carrier"].get("id")
                if cid is not None:
                    carrier_ids.add(int(cid))
                    ent_obj = enterprises.get(str(cid), {})
                    ccode = str(ent_obj.get("code", f"ID:{cid}")).upper()
                    if ccode not in carrier_codes:
                        carrier_codes.append(ccode)

            is_own = (enterprise_id in carrier_ids) or (
                bool(target_iata) and target_iata in carrier_codes
            )
            is_interline = is_own and (len(carrier_ids) > 1 or len(carrier_codes) > 1)
            operator_label = " / ".join(carrier_codes) if carrier_codes else "Unknown"

            dep_str = trip.get("departure") or (legs[0].get("departure") if legs else None)
            arr_str = trip.get("arrival") or (legs[-1].get("arrival") if legs else None)
            dep_dt = parse_iso_utc(dep_str)
            arr_dt = parse_iso_utc(arr_str)

            hours_ahead = (
                (dep_dt - now_utc).total_seconds() / 3600.0 if dep_dt else 36.0
            )

            dur_min = parse_duration_min(trip.get("duration") or trip.get("travelTime"))
            if dur_min is None and dep_dt and arr_dt:
                dur_min = (arr_dt - dep_dt).total_seconds() / 60.0
            if dur_min is None:
                dur_min = 0.0

            layover_min = parse_duration_min(
                trip.get("transferTime") or trip.get("layoverTime")
            )
            if layover_min is None and len(legs) > 1:
                sum_leg_dur = sum(
                    parse_duration_min(s.get("duration")) or 0.0 for s in legs
                )
                if sum_leg_dur > 0 and dur_min >= sum_leg_dur:
                    layover_min = dur_min - sum_leg_dur
                else:
                    layover_min = 0.0
            elif layover_min is None:
                layover_min = 0.0

            price_as = parse_money_as(
                trip.get("price") or trip.get("fare") or trip.get("totalPrice")
            )
            avail = (
                trip.get("availableSeats")
                if trip.get("availableSeats") is not None
                else trip.get("availability", trip.get("seatsAvailable", trip.get("seats")))
            )
            cap = trip.get("capacity") or trip.get("totalSeats")

            offers = trip.get("offers") or trip.get("fares") or []
            if isinstance(offers, dict):
                offers = list(offers.values())
            if offers and isinstance(offers[0], dict):
                if price_as is None:
                    price_as = parse_money_as(
                        offers[0].get("price") or offers[0].get("fare")
                    )
                if avail is None:
                    avail = (
                        offers[0].get("availableSeats")
                        if offers[0].get("availableSeats") is not None
                        else offers[0].get("availability", offers[0].get("seats"))
                    )
                if cap is None:
                    cap = offers[0].get("capacity") or offers[0].get("totalSeats")

            ors_score = trip.get("rating") or trip.get("score") or trip.get("orsScore")

            rows.append(
                {
                    "trip_idx": global_idx,
                    "is_own": is_own,
                    "is_interline": is_interline,
                    "is_ground": is_ground,
                    "operator": operator_label,
                    "stops": int(stops),
                    "cabin": svc_class,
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

    dedup = valid.drop_duplicates(subset=["dep_utc", "cabin", "operator"])

    b1 = dedup[(dedup["hours_ahead"] >= 0) & (dedup["hours_ahead"] <= 24)]
    b2 = dedup[(dedup["hours_ahead"] > 24) & (dedup["hours_ahead"] <= 48)]
    b3 = dedup[(dedup["hours_ahead"] > 48) & (dedup["hours_ahead"] <= 72)]
    near = dedup[(dedup["hours_ahead"] >= 0) & (dedup["hours_ahead"] <= 36)]

    a1 = float(b1["avail_seats"].mean()) if not b1.empty else None
    m1 = int(b1["avail_seats"].min()) if not b1.empty else None
    a2 = float(b2["avail_seats"].mean()) if not b2.empty else None
    a3 = float(b3["avail_seats"].mean()) if not b3.empty else None

    weights, vals = [], []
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
    metrics: Dict[str, Any],
) -> str:
    orig_ap = bundle["origin_ap"]
    dest_ap = bundle["dest_ap"]
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    urls_md = "\n".join(f"  - `{u}`" for u in bundle.get("request_urls", []))

    lines = [
        f"# Route Competitiveness & ORS Report: {route_str}",
        f"- **Generated:** {now_str}",
        f"- **Origin:** {orig_ap.get('iataCode')} (ID: {orig_ap.get('id')}) — {orig_ap.get('longName', '')}",
        f"- **Destination:** {dest_ap.get('iataCode')} (ID: {dest_ap.get('id')}) — {dest_ap.get('longName', '')}",
        f"- **Evaluated Cabins:** {', '.join(selected_classes)}",
        "- **API Queries Executed:**",
        urls_md,
        "",
        "## 1. Executive Summary",
        f"- **Total Market Offers:** {metrics['total_itineraries']} (Own: {metrics['own_itineraries']} | Competitors: {metrics['comp_itineraries']} | Share: {metrics['itinerary_share_pct']:.1f}%)",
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


# --- LOAD LOCAL AIRPORTS.JSON ---
local_airports_db = load_local_airports_index(AIRPORTS_JSON_PATH)

# --- SESSION STATE INITIALIZATION ---
if "route_configs" not in st.session_state:
    st.session_state.route_configs = [
        {"route": "HKG-TPE", "classes": list(ALL_CLASSES)},
    ]


# --- SIDEBAR: SETTINGS ---
with st.sidebar:
    st.header("🏢 Airline & Enterprise")
    enterprise_id = st.number_input("Enterprise ID", min_value=1, value=3313, step=1)
    airline_iata = (
        st.text_input("Airline IATA Code", value="FA", max_chars=3).strip().upper()
    )

    st.markdown("---")
    st.header("🧭 Distribution Search Rules")
    max_stops = st.selectbox(
        "Max Stops (`maxStops`)",
        options=[0, 1, 2],
        index=1,
        help="0 = Nonstop only, 1 = Up to 1 connection, 2 = Up to 2 connections.",
    )
    use_ground_network = st.toggle(
        "Use Ground Network (`useGroundNetwork`)",
        value=True,
        help="Include surface/ground transfer connections in /api/v2/distribution-system/trips.",
    )

    st.markdown("---")
    if local_airports_db:
        st.caption(f"🗄️ `airports.json`: **{len(local_airports_db):,}** airports loaded locally")
    else:
        st.caption("⚠️ `airports.json` not found in repo root (using API fallback)")

    now_m = time.monotonic()
    recent_calls = [
        ts for ts in st.session_state.get("api_call_timestamps", [])
        if (now_m - ts) < RATE_WINDOW_SECONDS
    ]
    st.caption(
        f"⏱️ Rate Limit Guard: **{len(recent_calls)} / {MAX_REQUESTS_PER_MINUTE}** requests used in last 60s"
    )
    if st.button("🔄 Clear Results Cache", use_container_width=True):
        st.session_state.trips_cache = {}
        st.rerun()


# --- MAIN HEADER ---
st.title(f"{airline_iata or 'Aurora Air HK'} — Route Competitiveness & ORS Analyzer")
st.caption(
    "One-by-one O&D Distribution Analysis (pageSize=50, 5 req/min paced), Time-Bucketed Seat Availability & Competitor Benchmarking"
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
    new_route_input = (
        st.text_input(
            "Add Route (Format: ORIGIN-DEST, e.g., SYD-LHR, MEL-MAN, HKG-TPE)",
            placeholder="e.g. SYD-LHR",
            key="new_route_text",
        )
        .strip()
        .upper()
    )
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
            st.warning(
                "Enter a valid 3-letter IATA pair separated by a hyphen (e.g. `SYD-LHR`)."
            )

if not st.session_state.route_configs:
    st.info(
        "No routes queued yet. Enter an O&D pair above (e.g. `SYD-LHR`) and click **Add Route**."
    )
else:
    total_planned_calls = sum(len(r["classes"]) for r in st.session_state.route_configs)
    est_wait_min = max(0, (total_planned_calls - 1) // MAX_REQUESTS_PER_MINUTE)
    st.markdown(
        f"**Queued Routes & Cabin Selection** *(All 3 classes enabled by default — uncheck to opt out | "
        f"Planned trips API calls: **{total_planned_calls}**"
        f"{f' · ~{est_wait_min} min pacing' if est_wait_min > 0 else ''})*:"
    )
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
run_clicked = st.button(
    "🚀 Analyze All Queued Routes", type="primary", use_container_width=True
)

rate_status_box = st.empty()

if run_clicked or st.session_state.get("analysis_active", False):
    st.session_state.analysis_active = True

    for cfg in st.session_state.route_configs:
        route_str = cfg["route"]
        selected_classes = cfg["classes"]
        orig_iata, dest_iata = route_str.split("-")

        st.markdown(f"## 📊 Route Dashboard: `{route_str}`")

        if not selected_classes:
            st.warning(
                f"All cabin classes were opted out for `{route_str}`. Enable at least one class above."
            )
            st.markdown("---")
            continue

        selected_codes = tuple(CLASS_CODE_MAP[c] for c in selected_classes)

        try:
            with st.spinner(
                f"Fetching {route_str} ({', '.join(selected_codes)}) with pageSize=50 & 5 req/min rate limiter..."
            ):
                bundle = query_route_trips_by_class(
                    base_url=DEFAULT_API_BASE,
                    token=token,
                    origin_iata=orig_iata,
                    dest_iata=dest_iata,
                    service_classes=selected_codes,
                    max_stops=int(max_stops),
                    use_ground_network=bool(use_ground_network),
                    local_airports=local_airports_db,
                    page_size=MAX_PAGE_SIZE,
                    status_placeholder=rate_status_box,
                )
        except Exception as exc:
            st.error(f"Failed to fetch `{route_str}`: {exc}")
            st.markdown("---")
            continue

        with st.expander(f"🔗 Verified GET Request URLs for {route_str}"):
            for u in bundle["request_urls"]:
                st.code(u, language="text")

        df = normalize_trip_records(bundle, int(enterprise_id), airline_iata)

        if df.empty:
            st.warning(
                f"No matching itineraries returned for `{route_str}` with `maxStops={max_stops}` and cabins `{', '.join(selected_codes)}`."
            )
            st.markdown("---")
            continue

        df_own = df[df["is_own"]]
        df_comp = df[~df["is_own"]]

        total_itin = len(df)
        own_itin = len(df_own)
        comp_itin = len(df_comp)
        itin_share = (own_itin / total_itin * 100.0) if total_itin > 0 else 0.0

        own_avg_price = (
            float(df_own["price_as"].mean())
            if not df_own["price_as"].dropna().empty
            else 0.0
        )
        comp_avg_price = (
            float(df_comp["price_as"].mean())
            if not df_comp["price_as"].dropna().empty
            else 0.0
        )
        price_diff_as = (
            (own_avg_price - comp_avg_price)
            if (own_avg_price and comp_avg_price)
            else 0.0
        )
        price_diff_pct = (
            ((price_diff_as / comp_avg_price) * 100.0) if comp_avg_price else 0.0
        )

        own_avg_dur = float(df_own["duration_min"].mean()) if not df_own.empty else 0.0
        comp_avg_dur = (
            float(df_comp["duration_min"].mean()) if not df_comp.empty else 0.0
        )
        dur_diff_min = (
            (own_avg_dur - comp_avg_dur) if (own_avg_dur and comp_avg_dur) else 0.0
        )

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

        if own_itin == 0:
            rec = f"Unserved by {airline_iata} in this window — evaluate market entry using competitor fare/time benchmarks."
        elif spill is not None and spill >= 40 and price_diff_pct <= 0:
            rec = "High near-term spill risk (≥40% of 0–36h flights nearly full) while priced at or below competitors — consider raising fares or upgauging capacity."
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
            "Offer Share",
            f"{itin_share:.1f}%",
            f"{own_itin} own / {comp_itin} comp",
        )
        k2.metric(
            "Fare vs. Competitors",
            f"AS$ {own_avg_price:,.0f}" if own_avg_price else "No Own Fare",
            (
                f"{price_diff_as:+,.0f} AS$ ({price_diff_pct:+.1f}%)"
                if (own_avg_price and comp_avg_price)
                else "—"
            ),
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

        # --- VISUAL ANALYTICS ---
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
                    {True: f"Own ({airline_iata})", False: "Competitor"}
                )
                fig_comp = px.scatter(
                    plot_df,
                    x="duration_min",
                    y="price_as",
                    color="Group",
                    symbol="cabin",
                    hover_data=["operator", "stops", "layover_min", "avail_seats"],
                    color_discrete_map={
                        f"Own ({airline_iata})": "#00cc96",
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
            metrics=metrics_dict,
        )
        with st.expander(
            f"📄 View / Download Full Markdown Report ({route_str})", expanded=False
        ):
            st.markdown(md_report)
            st.download_button(
                f"📥 Download {route_str}_report.md",
                data=md_report,
                file_name=f"{route_str}_competitiveness_report.md",
                mime="text/markdown",
                key=f"dl_md_{route_str}",
            )

        st.markdown("---")
