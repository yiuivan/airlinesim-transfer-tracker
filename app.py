import json
import os
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
import streamlit as st

# -----------------------------------------------------------------------------
# Page Configuration & Constants
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Aurora Air HK | Transfer & Connection Analyzer",
    page_icon="✈️",
    layout="wide",
)

API_BASE_URL = "https://paine.airlinesim.aero/api/v2/distribution-system/trips"
MAX_RATE_LIMIT_RETRIES = 10
MIN_SECONDS_BETWEEN_CALLS = 12.2  # Keeps burst rate strictly <= 5 calls / 60s
CACHE_TTL_SECONDS = 600
DEFAULT_MY_CARRIER_ID = 3313  # Aurora Air HK (FA)


# -----------------------------------------------------------------------------
# Data Loading & Pure Cached HTTP Client
# -----------------------------------------------------------------------------
@st.cache_resource
def load_airports(filepath: str = "airports.json") -> Tuple[Dict[str, Any], Dict[int, str]]:
    """Load airports.json once into memory without re-serializing on every rerun."""
    if not os.path.exists(filepath):
        return {}, {}

    with open(filepath, "r", encoding="utf-8") as f:
        iata_map: Dict[str, Any] = json.load(f)

    id_to_iata: Dict[int, str] = {}
    for iata, info in iata_map.items():
        if isinstance(info, dict) and "id" in info:
            id_to_iata[int(info["id"])] = iata.upper()

    return iata_map, id_to_iata


def get_api_key() -> str:
    """Retrieve AIRLINESIM_TOKEN from Streamlit secrets."""
    try:
        token = st.secrets["AIRLINESIM_TOKEN"]
        if not token or not str(token).strip():
            raise ValueError("Empty token")
        return str(token).strip()
    except Exception:
        st.error(
            "Missing or empty `AIRLINESIM_TOKEN` in Streamlit Secrets. "
            "Open **App Settings → Secrets** and add:\n\n"
            '```toml\nAIRLINESIM_TOKEN = "your_token_here"\n```'
        )
        st.stop()


def wait_with_progress(wait_seconds: float, status_placeholder, label: str) -> None:
    """Display a live countdown progress bar outside of cached functions."""
    total_wait = max(0.25, float(wait_seconds))
    progress_bar = status_placeholder.progress(0.0, text=f"{label} ({total_wait:.1f}s)...")
    start_time = time.time()
    while True:
        elapsed = time.time() - start_time
        remaining = max(0.0, total_wait - elapsed)
        if remaining <= 0:
            break
        progress_bar.progress(
            min(1.0, elapsed / total_wait),
            text=f"{label}: {remaining:.1f}s remaining...",
        )
        time.sleep(min(0.2, remaining))
    progress_bar.empty()


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _pure_cached_get(url: str, params_tuple: Tuple[Tuple[str, Any], ...], _api_key: str) -> Dict[str, Any]:
    """
    Pure cached HTTP GET: contains NO UI elements or st.session_state mutations
    so Streamlit replays cached responses cleanly and reliably.
    """
    headers = {
        "X-Api-Key": _api_key,
        "Accept": "application/json",
        "User-Agent": "AuroraAirHK-TransferAnalyzer/1.0",
    }
    params = dict(params_tuple)
    resp = requests.get(url, headers=headers, params=params, timeout=(5, 15))

    # Parse JSON body even on HTTP 429 so retryAfter can be inspected by the caller
    try:
        body = resp.json()
    except ValueError:
        body = None

    if resp.status_code == 429 or (isinstance(body, dict) and body.get("code") == "rate_limit_exceeded"):
        retry_after = 12.0
        if isinstance(body, dict) and body.get("retryAfter") is not None:
            retry_after = float(body["retryAfter"])
        else:
            header_retry = resp.headers.get("Retry-After")
            if header_retry and header_retry.isdigit():
                retry_after = float(header_retry)
        # Raise a custom exception so @st.cache_data does NOT cache rate-limit errors
        raise RateLimitError(retry_after=retry_after)

    resp.raise_for_status()
    return body if isinstance(body, dict) else {}


class RateLimitError(Exception):
    def __init__(self, retry_after: float):
        self.retry_after = retry_after
        super().__init__(f"Rate limit exceeded (retryAfter={retry_after}s)")


def fetch_trips_page(
    origin_id: int,
    destination_id: int,
    service_class: str,
    max_stops: int,
    use_ground_network: bool,
    match_inbound_carrier: bool,
    capacity: int,
    page: int,
    page_size: int,
    api_key: str,
    status_placeholder,
) -> Dict[str, Any]:
    """
    Orchestrates cache lookup, 12.2s baseline pacing on uncached calls,
    and automatic retry using server `retryAfter` if a 429 still occurs.
    """
    params = {
        "originId": origin_id,
        "destinationId": destination_id,
        "serviceClass": service_class,
        "searchType": "ONEWAY",
        "capacity": capacity,
        "maxStops": max_stops,
        "useGroundNetwork": str(use_ground_network).lower(),
        "matchInboundCarrier": str(match_inbound_carrier).lower(),
        "page": page,
        "pageSize": page_size,
    }
    params_tuple = tuple(sorted(params.items()))

    if "cache_timestamps" not in st.session_state:
        st.session_state["cache_timestamps"] = {}

    now = time.time()
    cached_at = st.session_state["cache_timestamps"].get(params_tuple)
    is_cached = cached_at is not None and (now - cached_at) < CACHE_TTL_SECONDS

    # Only pace when we actually need to hit the network (cache miss)
    if not is_cached:
        last_call_ts = st.session_state.get("last_http_call_ts", 0.0)
        elapsed_since_last = now - last_call_ts
        if last_call_ts > 0 and elapsed_since_last < MIN_SECONDS_BETWEEN_CALLS:
            pace_wait = MIN_SECONDS_BETWEEN_CALLS - elapsed_since_last
            wait_with_progress(pace_wait, status_placeholder, "⏱️ Pacing next API call")

    for attempt in range(1, MAX_RATE_LIMIT_RETRIES + 1):
        try:
            if not is_cached:
                st.session_state["last_http_call_ts"] = time.time()

            payload = _pure_cached_get(API_BASE_URL, params_tuple, api_key)
            st.session_state["cache_timestamps"][params_tuple] = time.time()
            return payload

        except RateLimitError as rl_err:
            is_cached = False
            if attempt >= MAX_RATE_LIMIT_RETRIES:
                raise RuntimeError(f"Rate limit exceeded after {MAX_RATE_LIMIT_RETRIES} retries.")
            wait_with_progress(
                rl_err.retry_after + 0.3,
                status_placeholder,
                f"⏳ Rate limited (retry {attempt}/{MAX_RATE_LIMIT_RETRIES})",
            )

    raise RuntimeError("Unexpected exit from fetch retry loop.")


# -----------------------------------------------------------------------------
# Response Parsing & Sideloaded Resource Resolution
# -----------------------------------------------------------------------------
def parse_included_resources(included_list: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {
        "enterprises": {},
        "airports": {},
        "flights": {},
        "aircraft": {},
        "alliances": {},
    }

    for block in included_list or []:
        template = block.get("_template", "")
        resources = block.get("resources", {})
        if "enterprises" in template:
            lookup["enterprises"].update(resources)
        elif "airports" in template:
            lookup["airports"].update(resources)
        elif "flights" in template:
            lookup["flights"].update(resources)
        elif "aircraft-types" in template:
            lookup["aircraft"].update(resources)
        elif "alliances" in template:
            lookup["alliances"].update(resources)

    return lookup


def parse_iso_dt(dt_str: Optional[str]) -> Optional[datetime]:
    if not dt_str:
        return None
    return datetime.fromisoformat(dt_str.replace("Z", "+00:00"))


def format_minutes(total_minutes: float) -> str:
    mins = int(round(total_minutes))
    hours, rem = divmod(mins, 60)
    return f"{hours}h {rem:02d}m" if hours > 0 else f"{rem}m"


def parse_trips_response(
    raw_json: Dict[str, Any],
    sector_label: str,
    service_class: str,
    id_to_iata: Dict[int, str],
    my_carrier_id: int,
) -> List[Dict[str, Any]]:
    included = parse_included_resources(raw_json.get("included", []))
    enterprises = included["enterprises"]
    airports = included["airports"]
    flights = included["flights"]
    aircraft = included["aircraft"]
    alliances = included["alliances"]

    def resolve_airport(airport_id: int) -> str:
        ap_obj = airports.get(str(airport_id))
        if ap_obj and ap_obj.get("iataCode"):
            return ap_obj["iataCode"]
        return id_to_iata.get(airport_id, f"ID:{airport_id}")

    def resolve_carrier(carrier_id: int) -> Tuple[str, str, str]:
        ent = enterprises.get(str(carrier_id), {})
        code = ent.get("code", f"#{carrier_id}")
        name = ent.get("name", f"Enterprise {carrier_id}")
        alliance_obj = ent.get("alliance")
        alliance_name = ""
        if isinstance(alliance_obj, dict) and alliance_obj.get("id"):
            al_id = str(alliance_obj["id"])
            alliance_name = alliances.get(al_id, {}).get("name", f"Alliance {al_id}")
        return code, name, alliance_name

    rows: List[Dict[str, Any]] = []
    my_alliance_name = resolve_carrier(my_carrier_id)[2]

    for trip in raw_json.get("data", []):
        itineraries = trip.get("itineraries", [])
        if not itineraries:
            continue

        all_segments: List[Dict[str, Any]] = []
        itin_carrier_ids: List[int] = []
        for itin in itineraries:
            c_id = itin.get("carrier", {}).get("id")
            if c_id is not None:
                itin_carrier_ids.append(int(c_id))
            for seg in itin.get("segments", []):
                all_segments.append(seg)

        if not all_segments:
            continue

        leg_codes: List[str] = []
        leg_carriers: List[str] = []
        leg_carrier_ids: List[int] = []
        leg_aircraft: List[str] = []
        via_airports: List[str] = []
        layover_mins_list: List[float] = []
        route_nodes: List[str] = [resolve_airport(all_segments[0]["origin"]["id"])]

        for idx, seg in enumerate(all_segments):
            dest_iata = resolve_airport(seg["destination"]["id"])
            route_nodes.append(dest_iata)
            if idx < len(all_segments) - 1:
                via_airports.append(dest_iata)
                arr_dt = parse_iso_dt(seg.get("arrival"))
                next_dep_dt = parse_iso_dt(all_segments[idx + 1].get("departure"))
                if arr_dt and next_dep_dt:
                    layover_mins_list.append((next_dep_dt - arr_dt).total_seconds() / 60.0)

            flight_id = str(seg.get("flight", {}).get("id", ""))
            flight_info = flights.get(flight_id, {})
            flight_code = flight_info.get("code", f"FLT {flight_id}")
            leg_codes.append(flight_code)

            seg_carrier_id = flight_info.get("carrier", {}).get("id")
            if seg_carrier_id is None and itin_carrier_ids:
                seg_carrier_id = itin_carrier_ids[min(idx, len(itin_carrier_ids) - 1)]

            if seg_carrier_id is not None:
                seg_carrier_id = int(seg_carrier_id)
                leg_carrier_ids.append(seg_carrier_id)
                c_code, _, _ = resolve_carrier(seg_carrier_id)
                leg_carriers.append(c_code)

            equip_id = str(flight_info.get("equipment", {}).get("id", ""))
            equip_info = aircraft.get(equip_id, {})
            leg_aircraft.append(equip_info.get("code", equip_id))

        stops = max(0, len(all_segments) - 1)
        unique_carrier_ids = list(dict.fromkeys(leg_carrier_ids or itin_carrier_ids))
        primary_carrier_id = unique_carrier_ids[0] if unique_carrier_ids else -1
        primary_code, primary_name, primary_alliance = resolve_carrier(primary_carrier_id)

        if unique_carrier_ids and all(cid == my_carrier_id for cid in unique_carrier_ids):
            operator_group = "My Airline (Online)"
        elif my_carrier_id in unique_carrier_ids:
            operator_group = "My Airline + Interline"
        elif my_alliance_name and primary_alliance == my_alliance_name:
            operator_group = f"Alliance ({my_alliance_name})"
        else:
            operator_group = "Competitor"

        elapsed_sec = trip.get("elapsedJourneyTime", {}).get("value", 0)
        total_duration_min = elapsed_sec / 60.0
        millesimal = trip.get("totalPrice", {}).get("millesimal", 0)
        price = millesimal / 1000.0
        availability = trip.get("availability", 0)

        dep_dt = parse_iso_dt(all_segments[0].get("departure"))
        arr_dt = parse_iso_dt(all_segments[-1].get("arrival"))

        total_layover_min = sum(layover_mins_list) if layover_mins_list else 0.0
        layover_str = (
            " + ".join(format_minutes(m) for m in layover_mins_list)
            if layover_mins_list
            else "Direct"
        )

        carrier_display = (
            f"{primary_code} ({primary_name})"
            if len(unique_carrier_ids) <= 1
            else " / ".join(dict.fromkeys(leg_carriers))
        )

        rows.append(
            {
                "Sector": sector_label,
                "Class": service_class,
                "Group": operator_group,
                "Carrier": carrier_display,
                "Carrier Code": primary_code,
                "Routing": " → ".join(route_nodes),
                "Via": ", ".join(via_airports) if via_airports else "Non-stop",
                "Stops": stops,
                "Flights": " / ".join(leg_codes),
                "Aircraft": " / ".join(leg_aircraft),
                "Departure_DT": dep_dt,
                "Departure (UTC)": dep_dt.strftime("%Y-%m-%d %H:%M") if dep_dt else "",
                "Arrival (UTC)": arr_dt.strftime("%Y-%m-%d %H:%M") if arr_dt else "",
                "Total Duration": format_minutes(total_duration_min),
                "Duration (min)": round(total_duration_min, 1),
                "Transfer Time": layover_str,
                "Transfer (min)": round(total_layover_min, 1),
                "Price (AS$)": price,
                "Seats Avail": availability,
                "Booking Codes": "/".join(s.get("bookingCode", "") for s in all_segments),
            }
        )

    return rows


def validate_route_table(
    edited_df: pd.DataFrame, iata_map: Dict[str, Any]
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Validate each row in the route editor table and expand every valid row into
    two directional one-way queries (Origin -> Destination and Destination -> Origin).
    """
    valid_tasks: List[Dict[str, Any]] = []
    errors: List[str] = []
    seen_directions = set()

    for idx, row in edited_df.iterrows():
        row_num = int(idx) + 1
        orig = str(row.get("Origin") or "").strip().upper()
        dest = str(row.get("Destination") or "").strip().upper()

        if not orig and not dest:
            continue

        if orig not in iata_map:
            errors.append(f"Row {row_num}: Unknown Origin IATA code `{orig}`.")
            continue
        if dest not in iata_map:
            errors.append(f"Row {row_num}: Unknown Destination IATA code `{dest}`.")
            continue
        if orig == dest:
            errors.append(f"Row {row_num}: Origin and Destination cannot both be `{orig}`.")
            continue

        classes: List[str] = []
        if bool(row.get("Y")):
            classes.append("Y")
        if bool(row.get("C")):
            classes.append("C")
        if bool(row.get("F")):
            classes.append("F")

        if not classes:
            errors.append(f"Row {row_num} ({orig}-{dest}): Select at least one cabin class (Y, C, or F).")
            continue

        directions = [
            (orig, dest, int(iata_map[orig]["id"]), int(iata_map[dest]["id"])),
            (dest, orig, int(iata_map[dest]["id"]), int(iata_map[orig]["id"])),
        ]

        for d_orig, d_dest, d_orig_id, d_dest_id in directions:
            if (d_orig, d_dest) in seen_directions:
                errors.append(f"Row {row_num}: Duplicate directional sector `{d_orig}-{d_dest}` ignored.")
                continue

            seen_directions.add((d_orig, d_dest))
            valid_tasks.append(
                {
                    "orig": d_orig,
                    "dest": d_dest,
                    "sector": f"{d_orig}-{d_dest}",
                    "orig_id": d_orig_id,
                    "dest_id": d_dest_id,
                    "classes": classes,
                }
            )

    return valid_tasks, errors


# -----------------------------------------------------------------------------
# Per-Route Analytics Renderer
# -----------------------------------------------------------------------------
def render_route_dashboard(route_df: pd.DataFrame, route_pag_df: pd.DataFrame, sector_name: str) -> None:
    """Render isolated KPIs and comparative tables for a single directional route."""
    if route_df.empty:
        st.info(f"No itineraries match the current filters for **{sector_name}**.")
        return

    # Flag itineraries departing within the first 24 hours of this sector's CRS window
    valid_deps = route_df["Departure_DT"].dropna()
    if not valid_deps.empty:
        window_start = valid_deps.min()
        cutoff_24h = window_start + timedelta(hours=24)
        route_df["Within_24h"] = route_df["Departure_DT"].apply(
            lambda dt: bool(dt is not None and dt < cutoff_24h)
        )
    else:
        route_df["Within_24h"] = False

    route_df["Seats_24h"] = route_df["Seats Avail"].where(route_df["Within_24h"], 0)

    my_df = route_df[route_df["Group"].str.startswith("My Airline")]
    comp_df = route_df[~route_df["Group"].str.startswith("My Airline")]

    # Per-Route Key Metrics
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Itineraries", len(route_df))
    k2.metric(
        "My Airline Options",
        len(my_df),
        delta=f"{(len(my_df) / len(route_df) * 100):.1f}% share" if len(route_df) else "0%",
    )
    k3.metric(
        "My Transfer Connections",
        int((my_df["Stops"] > 0).sum()),
    )
    k4.metric(
        "My Avg Fare vs Market",
        f"AS$ {my_df['Price (AS$)'].mean():,.0f}" if not my_df.empty else "N/A",
        delta=(
            f"{my_df['Price (AS$)'].mean() - comp_df['Price (AS$)'].mean():+,.0f} vs comp"
            if (not my_df.empty and not comp_df.empty)
            else None
        ),
        delta_color="inverse",
    )
    k5.metric(
        "My Avg Transfer Wait",
        format_minutes(my_df[my_df["Stops"] > 0]["Transfer (min)"].mean())
        if not my_df[my_df["Stops"] > 0].empty
        else "N/A",
    )

    tab_bench, tab_hubs, tab_all, tab_meta = st.tabs(
        [
            "📊 Carrier Benchmark",
            "🔄 Transfer Hub & Layover Analysis",
            "📋 All Itineraries Explorer",
            "📑 API Pagination Coverage",
        ]
    )

    with tab_bench:
        st.subheader(f"My Airline vs. Competitors — {sector_name}")
        summary = (
            route_df.groupby(["Class", "Group", "Carrier"], as_index=False)
            .agg(
                Itineraries=("Flights", "count"),
                Direct=("Stops", lambda s: int((s == 0).sum())),
                Connecting=("Stops", lambda s: int((s > 0).sum())),
                Min_Fare=("Price (AS$)", "min"),
                Avg_Fare=("Price (AS$)", "mean"),
                Avg_Duration_Min=("Duration (min)", "mean"),
                Avg_Transfer_Min=("Transfer (min)", lambda s: s[s > 0].mean() if (s > 0).any() else 0.0),
                Open_Seats_24h=("Seats_24h", "sum"),
                Open_Seats_Sum=("Seats Avail", "sum"),
            )
            .sort_values(["Class", "Group", "Avg_Fare"])
        )
        summary["Avg Duration"] = summary["Avg_Duration_Min"].apply(format_minutes)
        summary["Avg Layover"] = summary["Avg_Transfer_Min"].apply(
            lambda m: format_minutes(m) if m > 0 else "—"
        )
        summary["Min Fare"] = summary["Min_Fare"].map(lambda x: f"AS$ {x:,.0f}")
        summary["Avg Fare"] = summary["Avg_Fare"].map(lambda x: f"AS$ {x:,.0f}")

        display_cols = [
            "Class",
            "Group",
            "Carrier",
            "Itineraries",
            "Direct",
            "Connecting",
            "Min Fare",
            "Avg Fare",
            "Avg Duration",
            "Avg Layover",
            "Open_Seats_24h",
            "Open_Seats_Sum",
        ]
        st.dataframe(
            summary[display_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Open_Seats_24h": st.column_config.NumberColumn(
                    "-24h Open Seats",
                    help="Remaining open seats departing within the first 24 hours (where active bookings roll in).",
                ),
                "Open_Seats_Sum": st.column_config.NumberColumn(
                    "72h Open Seats",
                    help="Total remaining open seats across the entire returned 72-hour CRS window.",
                ),
            },
        )

    with tab_hubs:
        st.subheader(f"Connecting Itinerary & Hub Efficiency — {sector_name}")
        conn_df = route_df[route_df["Stops"] > 0].copy()
        if conn_df.empty:
            st.info("No multi-segment connecting itineraries found in the current selection (try `maxStops >= 1`).")
        else:
            hub_summary = (
                conn_df.groupby(["Class", "Group", "Carrier", "Via"], as_index=False)
                .agg(
                    Connections=("Flights", "count"),
                    Min_Layover_Min=("Transfer (min)", "min"),
                    Avg_Layover_Min=("Transfer (min)", "mean"),
                    Max_Layover_Min=("Transfer (min)", "max"),
                    Avg_Total_Dur=("Duration (min)", "mean"),
                    Avg_Fare=("Price (AS$)", "mean"),
                    Avail_Options=("Seats Avail", lambda s: int((s > 0).sum())),
                )
                .sort_values(["Class", "Avg_Total_Dur"])
            )
            hub_summary["Min Layover"] = hub_summary["Min_Layover_Min"].apply(format_minutes)
            hub_summary["Avg Layover"] = hub_summary["Avg_Layover_Min"].apply(format_minutes)
            hub_summary["Max Layover"] = hub_summary["Max_Layover_Min"].apply(format_minutes)
            hub_summary["Avg Total Time"] = hub_summary["Avg_Total_Dur"].apply(format_minutes)
            hub_summary["Avg Fare"] = hub_summary["Avg_Fare"].map(lambda x: f"AS$ {x:,.0f}")

            st.dataframe(
                hub_summary[
                    [
                        "Class",
                        "Group",
                        "Carrier",
                        "Via",
                        "Connections",
                        "Avail_Options",
                        "Min Layover",
                        "Avg Layover",
                        "Max Layover",
                        "Avg Total Time",
                        "Avg Fare",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

    with tab_all:
        st.subheader(f"Detailed Itinerary Comparison — {sector_name}")
        sort_by = st.selectbox(
            "Sort itineraries by",
            options=["Duration (min)", "Price (AS$)", "Transfer (min)", "Departure (UTC)", "Seats Avail"],
            index=0,
            key=f"sort_{sector_name}",
        )
        sorted_df = route_df.sort_values(
            by=["Class", sort_by],
            ascending=[True, sort_by != "Seats Avail"],
        )

        table_cols = [
            "Class",
            "Group",
            "Carrier",
            "Routing",
            "Stops",
            "Flights",
            "Aircraft",
            "Departure (UTC)",
            "Arrival (UTC)",
            "Total Duration",
            "Transfer Time",
            "Price (AS$)",
            "Seats Avail",
        ]
        st.dataframe(sorted_df[table_cols], use_container_width=True, hide_index=True)

        csv_data = sorted_df[table_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            f"⬇️ Download {sector_name} Results (CSV)",
            data=csv_data,
            file_name=f"airlinesim_{sector_name.lower()}_analysis.csv",
            mime="text/csv",
            key=f"dl_{sector_name}",
        )

    with tab_meta:
        st.subheader(f"API Pagination & Coverage — {sector_name}")
        if not route_pag_df.empty:
            st.dataframe(route_pag_df, use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# Main Streamlit Application UI
# -----------------------------------------------------------------------------
def main():
    st.title("✈️ AirlineSim Transfer & Connection Analyzer")
    st.caption("Paine Server • Bidirectional O&D Transfer Benchmarking (12.2s Pacing + Auto-Retry)")

    iata_map, id_to_iata = load_airports("airports.json")
    if not iata_map:
        st.error("`airports.json` was not found or is empty in the repository root.")
        st.stop()

    api_key = get_api_key()

    # -------------------------------------------------------------------------
    # Sidebar: Query Parameters & Airline Settings
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Query Parameters")

        my_carrier_id = st.number_input(
            "Your Airline Enterprise ID",
            min_value=1,
            value=DEFAULT_MY_CARRIER_ID,
            step=1,
            help="Enterprise ID used to highlight your own online/interline connections (default: 3313).",
        )

        st.subheader("Routing & Transfer Rules")
        max_stops = st.selectbox(
            "maxStops",
            options=[0, 1, 2, 3],
            index=1,
        )

        use_ground_network = st.toggle(
            "useGroundNetwork",
            value=True,
        )

        match_inbound_carrier = st.toggle(
            "matchInboundCarrier",
            value=False,
        )

        min_capacity = st.number_input(
            "Minimum Capacity (seats)",
            min_value=0,
            max_value=500,
            value=0,
            step=1,
        )

        st.subheader("Pagination & Quota")
        page_size = st.selectbox("Page Size", options=[25, 50, 100], index=1)
        max_pages = st.number_input(
            "Max Pages per Query",
            min_value=1,
            max_value=5,
            value=1,
            help="Each extra page counts as an additional API request.",
        )

        st.divider()
        st.subheader("🛡️ Rate-Limit & Cache")
        now = time.time()
        active_cache_count = sum(
            1 for ts in st.session_state.get("cache_timestamps", {}).values()
            if (now - ts) < CACHE_TTL_SECONDS
        )
        st.metric(label="Active Cached Queries (10m TTL)", value=f"{active_cache_count}")
        st.caption(
            "Uncached requests pace at **12.2s/call** (≤5/min) and auto-retry using `retryAfter` on 429s."
        )
        if st.button("🗑️ Clear API Cache", use_container_width=True):
            _pure_cached_get.clear()
            st.session_state["cache_timestamps"] = {}
            st.toast("API cache cleared.")

    # -------------------------------------------------------------------------
    # Main Input Panel: One Line per Route Pair -> Two One-Way Queries
    # -------------------------------------------------------------------------
    st.subheader("Route Pairs & Cabin Classes")
    st.caption(
        "Each row automatically queries **both directions** as two separate one-way routes "
        "(e.g., `HKG` + `TPE` queries both `HKG-TPE` and `TPE-HKG`)."
    )

    if "route_rows" not in st.session_state:
        st.session_state["route_rows"] = pd.DataFrame(
            [
                {"Origin": "HKG", "Destination": "TPE", "Y": True, "C": True, "F": False},
            ]
        )

    edited_routes = st.data_editor(
        st.session_state["route_rows"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={
            "Origin": st.column_config.TextColumn(
                "Airport A (IATA)",
                help="3-letter IATA airport code (e.g. HKG, SYD)",
                max_chars=3,
                required=True,
                default="",
            ),
            "Destination": st.column_config.TextColumn(
                "Airport B (IATA)",
                help="3-letter IATA airport code (e.g. TPE, LHR)",
                max_chars=3,
                required=True,
                default="",
            ),
            "Y": st.column_config.CheckboxColumn(
                "Economy (Y)",
                default=True,
            ),
            "C": st.column_config.CheckboxColumn(
                "Business (C)",
                default=True,
            ),
            "F": st.column_config.CheckboxColumn(
                "First (F)",
                default=True,
            ),
        },
        key="route_editor",
    )

    valid_tasks, parse_errors = validate_route_table(edited_routes, iata_map)
    for err in parse_errors:
        st.warning(err)

    total_class_pairs = sum(len(t["classes"]) for t in valid_tasks)
    total_planned_queries = total_class_pairs * int(max_pages)

    if total_planned_queries > 0:
        route_breakdown = ", ".join(f"{t['sector']} ({'/'.join(t['classes'])})" for t in valid_tasks)
        st.info(
            f"**Planned Workload:** {len(valid_tasks)} directional route(s) · {total_class_pairs} class query(ies) "
            f"× {max_pages} page(s) = **{total_planned_queries} API call(s)** (12.2s pacing on uncached calls)\n\n"
            f"**Queue:** {route_breakdown}"
        )
    else:
        st.warning("Add at least one valid route pair with one or more selected classes (Y, C, F).")

    run_clicked = st.button(
        "🚀 Run Transfer Analysis",
        type="primary",
        disabled=(total_planned_queries == 0),
        use_container_width=True,
    )

    # -------------------------------------------------------------------------
    # Execution Loop with Pure Caching & Paced Retries
    # -------------------------------------------------------------------------
    if run_clicked and total_planned_queries > 0:
        all_rows: List[Dict[str, Any]] = []
        pagination_meta: List[Dict[str, Any]] = []
        status_box = st.empty()
        overall_progress = st.progress(0.0, text="Initializing API requests...")

        query_index = 0
        for task in valid_tasks:
            sector_label = task["sector"]
            orig_id = task["orig_id"]
            dest_id = task["dest_id"]

            for svc_class in task["classes"]:
                for page_num in range(int(max_pages)):
                    query_index += 1
                    overall_progress.progress(
                        (query_index - 1) / total_planned_queries,
                        text=f"Loading {sector_label} [{svc_class}] (Page {page_num + 1}/{max_pages}) — Query {query_index}/{total_planned_queries}...",
                    )

                    try:
                        payload = fetch_trips_page(
                            origin_id=orig_id,
                            destination_id=dest_id,
                            service_class=svc_class,
                            max_stops=int(max_stops),
                            use_ground_network=use_ground_network,
                            match_inbound_carrier=match_inbound_carrier,
                            capacity=int(min_capacity),
                            page=page_num,
                            page_size=int(page_size),
                            api_key=api_key,
                            status_placeholder=status_box,
                        )
                    except requests.Timeout:
                        st.error(f"Request timed out (>15s) for {sector_label} [{svc_class}].")
                        break
                    except requests.HTTPError as http_err:
                        status_code = http_err.response.status_code if http_err.response is not None else "Unknown"
                        st.error(f"HTTP {status_code} on {sector_label} [{svc_class}]: {http_err}")
                        break
                    except Exception as exc:
                        st.error(f"Request failed on {sector_label} [{svc_class}]: {exc}")
                        break

                    pag = payload.get("pagination", {})
                    if page_num == 0:
                        pagination_meta.append(
                            {
                                "Sector": sector_label,
                                "Class": svc_class,
                                "Returned": len(payload.get("data", [])),
                                "Total Available": pag.get("count", 0),
                                "Total Pages": pag.get("pages", 1),
                            }
                        )

                    parsed_rows = parse_trips_response(
                        raw_json=payload,
                        sector_label=sector_label,
                        service_class=svc_class,
                        id_to_iata=id_to_iata,
                        my_carrier_id=int(my_carrier_id),
                    )
                    all_rows.extend(parsed_rows)

                    if page_num + 1 >= pag.get("pages", 1):
                        break

        overall_progress.empty()
        status_box.empty()

        st.session_state["results_df"] = pd.DataFrame(all_rows)
        st.session_state["pagination_df"] = pd.DataFrame(pagination_meta)
        st.session_state["queried_sectors"] = [t["sector"] for t in valid_tasks]

    # -------------------------------------------------------------------------
    # Per-Route Analytics & Comparative Views
    # -------------------------------------------------------------------------
    if "results_df" in st.session_state and not st.session_state["results_df"].empty:
        df: pd.DataFrame = st.session_state["results_df"].copy()
        pag_df: pd.DataFrame = st.session_state.get("pagination_df", pd.DataFrame())

        st.divider()

        f1, f2, f3 = st.columns(3)
        class_filter = f1.multiselect(
            "Filter Class",
            options=sorted(df["Class"].unique()),
            default=sorted(df["Class"].unique()),
        )
        group_filter = f2.multiselect(
            "Filter Operator Group",
            options=sorted(df["Group"].unique()),
            default=sorted(df["Group"].unique()),
        )
        only_available = f3.checkbox("Only Seats Avail > 0", value=False)

        filtered = df[
            df["Class"].isin(class_filter)
            & df["Group"].isin(group_filter)
        ]
        if only_available:
            filtered = filtered[filtered["Seats Avail"] > 0]

        ordered_sectors = [
            s for s in st.session_state.get("queried_sectors", [])
            if s in df["Sector"].unique()
        ]
        for s in sorted(df["Sector"].unique()):
            if s not in ordered_sectors:
                ordered_sectors.append(s)

        route_tabs = st.tabs([f"🛫 {sector}" for sector in ordered_sectors])
        for tab, sector_name in zip(route_tabs, ordered_sectors):
            with tab:
                route_slice = filtered[filtered["Sector"] == sector_name].copy()
                pag_slice = (
                    pag_df[pag_df["Sector"] == sector_name].copy()
                    if not pag_df.empty
                    else pd.DataFrame()
                )
                render_route_dashboard(route_slice, pag_slice, sector_name)

    elif "results_df" in st.session_state:
        st.warning("The API returned 0 itineraries for the requested sectors and parameters.")


if __name__ == "__main__":
    main()
