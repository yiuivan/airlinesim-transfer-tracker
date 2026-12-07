import json
import os
import re
import time
from datetime import datetime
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
RATE_LIMIT_MAX_CALLS = 5
RATE_LIMIT_WINDOW_SEC = 60.0
DEFAULT_MY_CARRIER_ID = 3313  # Aurora Air HK (FA)


# -----------------------------------------------------------------------------
# Data Loading & Rate-Limited API Client
# -----------------------------------------------------------------------------
@st.cache_data
def load_airports(filepath: str = "airports.json") -> Tuple[Dict[str, Any], Dict[int, str]]:
    """Load airports.json from repo root and build IATA <-> ID lookup maps."""
    if not os.path.exists(filepath):
        st.error(f"`{filepath}` not found in the repository root.")
        return {}, {}

    with open(filepath, "r", encoding="utf-8") as f:
        iata_map: Dict[str, Any] = json.load(f)

    id_to_iata: Dict[int, str] = {}
    for iata, info in iata_map.items():
        if isinstance(info, dict) and "id" in info:
            id_to_iata[int(info["id"])] = iata.upper()

    return iata_map, id_to_iata


def get_api_headers() -> Dict[str, str]:
    """Retrieve AIRLINESIM_TOKEN from Streamlit secrets and attach as X-Api-Key."""
    try:
        token = st.secrets["AIRLINESIM_TOKEN"]
    except Exception:
        st.error(
            "Missing `AIRLINESIM_TOKEN` in Streamlit Secrets. "
            "Add `AIRLINESIM_TOKEN = \"your_token\"` in App Settings → Secrets."
        )
        st.stop()

    return {
        "X-Api-Key": str(token).strip(),
        "Accept": "application/json",
    }


def enforce_rate_limit(status_placeholder) -> None:
    """
    Enforce a strict sliding-window rate limit of 5 requests per 60 seconds.
    Stores timestamps in st.session_state so limits persist across reruns.
    """
    if "api_call_timestamps" not in st.session_state:
        st.session_state["api_call_timestamps"] = []

    now = time.time()
    # Prune timestamps older than the 60s window
    st.session_state["api_call_timestamps"] = [
        ts for ts in st.session_state["api_call_timestamps"]
        if now - ts < RATE_LIMIT_WINDOW_SEC
    ]

    if len(st.session_state["api_call_timestamps"]) >= RATE_LIMIT_MAX_CALLS:
        oldest_ts = min(st.session_state["api_call_timestamps"])
        wait_seconds = (oldest_ts + RATE_LIMIT_WINDOW_SEC) - now + 0.25  # 250ms safety buffer

        if wait_seconds > 0:
            progress_bar = status_placeholder.progress(0, text="Rate limit reached (5/min). Cooling down...")
            start_wait = time.time()
            while True:
                elapsed = time.time() - start_wait
                remaining = max(0.0, wait_seconds - elapsed)
                if remaining <= 0:
                    break
                pct = min(1.0, elapsed / wait_seconds)
                progress_bar.progress(
                    pct,
                    text=f"⏳ Rate limit protection: waiting {remaining:.1f}s before next API call...",
                )
                time.sleep(min(0.25, remaining))
            progress_bar.empty()

        # Re-prune after waiting
        now = time.time()
        st.session_state["api_call_timestamps"] = [
            ts for ts in st.session_state["api_call_timestamps"]
            if now - ts < RATE_LIMIT_WINDOW_SEC
        ]

    # Record the new call timestamp right before firing
    st.session_state["api_call_timestamps"].append(time.time())


@st.cache_data(ttl=600, show_spinner=False)
def _cached_http_get(url: str, params_tuple: Tuple[Tuple[str, Any], ...], token_hash: str) -> Dict[str, Any]:
    """Cached raw HTTP GET call so identical queries don't consume API quota."""
    headers = get_api_headers()
    params = dict(params_tuple)
    resp = requests.get(url, headers=headers, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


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
    status_placeholder,
) -> Dict[str, Any]:
    """
    Wrapper that checks cache first; if cache miss, enforces the 5/min rate limit
    before calling the AirlineSim API.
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
    token_fingerprint = str(hash(st.secrets.get("AIRLINESIM_TOKEN", "")))

    if "fetched_cache_keys" not in st.session_state:
        st.session_state["fetched_cache_keys"] = set()

    cache_key = (API_BASE_URL, params_tuple, token_fingerprint)
    if cache_key not in st.session_state["fetched_cache_keys"]:
        enforce_rate_limit(status_placeholder)
        st.session_state["fetched_cache_keys"].add(cache_key)

    return _cached_http_get(API_BASE_URL, params_tuple, token_fingerprint)


# -----------------------------------------------------------------------------
# Response Parsing & Sideloaded Resource Resolution
# -----------------------------------------------------------------------------
def parse_included_resources(included_list: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Flatten the `included` array into lookup dictionaries by resource template."""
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
    """Transform raw AirlineSim trip JSON objects into flat analytical records."""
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


def parse_sector_inputs(raw_text: str, iata_map: Dict[str, Any]) -> Tuple[List[Tuple[str, str, int, int]], List[str]]:
    """
    Parse user-entered O&D pairs (e.g., 'SYD-LHR, HKG-TPE' or newline-separated)
    and validate against airports.json.
    """
    tokens = [t.strip().upper() for t in re.split(r"[\s,;]+", raw_text) if t.strip()]
    valid_sectors: List[Tuple[str, str, int, int]] = []
    errors: List[str] = []
    seen = set()

    for token in tokens:
        if "-" not in token:
            errors.append(f"Invalid format `{token}` (expected `ORG-DST`, e.g., `HKG-TPE`).")
            continue
        parts = token.split("-")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            errors.append(f"Invalid format `{token}`.")
            continue

        orig, dest = parts[0], parts[1]
        if orig not in iata_map:
            errors.append(f"Unknown origin IATA code `{orig}` in `{token}`.")
            continue
        if dest not in iata_map:
            errors.append(f"Unknown destination IATA code `{dest}` in `{token}`.")
            continue
        if orig == dest:
            errors.append(f"Origin and destination cannot be identical (`{token}`).")
            continue

        if (orig, dest) not in seen:
            seen.add((orig, dest))
            valid_sectors.append((orig, dest, int(iata_map[orig]["id"]), int(iata_map[dest]["id"])))

    return valid_sectors, errors


# -----------------------------------------------------------------------------
# Main Streamlit Application UI
# -----------------------------------------------------------------------------
def main():
    iata_map, id_to_iata = load_airports("airports.json")

    st.title("✈️ AirlineSim Transfer & Connection Analyzer")
    st.caption("Paine Server • Batch O&D Transfer Benchmarking with 5-Query/Min Rate Protection")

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
            help="Enterprise ID used to highlight your own online/interline connections (default: 3313 = Aurora Air HK).",
        )

        st.subheader("Routing & Transfer Rules")
        max_stops = st.selectbox(
            "maxStops",
            options=[0, 1, 2, 3],
            index=1,
            help="Maximum number of intermediate stops allowed (0 = direct only, 1 = up to 1 transfer).",
        )

        use_ground_network = st.toggle(
            "useGroundNetwork",
            value=True,
            help="Allow ground transfers between co-located/nearby airports.",
        )

        match_inbound_carrier = st.toggle(
            "matchInboundCarrier",
            value=False,
            help="Restrict onward segments to match the inbound marketing/operating carrier.",
        )

        min_capacity = st.number_input(
            "Minimum Capacity (seats)",
            min_value=0,
            max_value=500,
            value=0,
            step=1,
            help="Set to 0 to include sold-out flights (useful for full schedule & connection analysis).",
        )

        st.subheader("Pagination & Quota")
        page_size = st.selectbox("Page Size", options=[25, 50, 100], index=1)
        max_pages = st.number_input(
            "Max Pages per Query",
            min_value=1,
            max_value=5,
            value=1,
            help="Each extra page counts as an additional API request toward the 5/min limit.",
        )

        # Live Rate-Limit Gauge
        st.divider()
        st.subheader("🛡️ Rate-Limit Monitor")
        now = time.time()
        recent_calls = [
            ts for ts in st.session_state.get("api_call_timestamps", [])
            if now - ts < RATE_LIMIT_WINDOW_SEC
        ]
        remaining_quota = max(0, RATE_LIMIT_MAX_CALLS - len(recent_calls))
        st.metric(
            label="Available Burst Quota (60s window)",
            value=f"{remaining_quota} / {RATE_LIMIT_MAX_CALLS} calls",
        )
        if recent_calls:
            reset_in = max(0.0, (min(recent_calls) + RATE_LIMIT_WINDOW_SEC) - now)
            st.caption(f"Oldest call expires in **{reset_in:.1f}s**")

    # -------------------------------------------------------------------------
    # Main Input Panel: Multi-Sector Input & Service Class Checkboxes
    # -------------------------------------------------------------------------
    col_input, col_classes = st.columns([2.2, 1.3])

    with col_input:
        sector_text = st.text_area(
            "Enter O&D Sectors (comma, space, or newline separated)",
            value="HKG-TPE, SYD-LHR",
            height=90,
            placeholder="e.g. SYD-LHR, HKG-TPE, NRT-CDG",
        )

    with col_classes:
        st.markdown("**Service Classes (1 query per class/sector)**")
        c1, c2, c3 = st.columns(3)
        chk_y = c1.checkbox("Economy (Y)", value=True)
        chk_c = c2.checkbox("Business (C)", value=True)
        chk_f = c3.checkbox("First (F)", value=True)

        selected_classes: List[str] = []
        if chk_y:
            selected_classes.append("Y")
        if chk_c:
            selected_classes.append("C")
        if chk_f:
            selected_classes.append("F")

    valid_sectors, parse_errors = parse_sector_inputs(sector_text, iata_map)
    for err in parse_errors:
        st.warning(err)

    total_planned_queries = len(valid_sectors) * len(selected_classes) * int(max_pages)
    est_batches = (total_planned_queries - 1) // RATE_LIMIT_MAX_CALLS if total_planned_queries > 0 else 0
    est_wait_sec = est_batches * 60

    info_cols = st.columns([2, 1])
    with info_cols[0]:
        if total_planned_queries > 0:
            eta_note = f" (~{est_wait_sec}s cooldown if uncached)" if est_wait_sec > 0 else " (fits in 1 burst)"
            st.info(
                f"**Planned Workload:** {len(valid_sectors)} sector(s) × {len(selected_classes)} class(es) "
                f"× {max_pages} page(s) = **{total_planned_queries} API query(ies)**{eta_note}."
            )
        else:
            st.warning("Enter at least one valid sector and select at least one service class.")

    run_clicked = st.button(
        "🚀 Run Transfer Analysis",
        type="primary",
        disabled=(total_planned_queries == 0),
        use_container_width=True,
    )

    # -------------------------------------------------------------------------
    # Execution Loop with Rate-Limit Guard
    # -------------------------------------------------------------------------
    if run_clicked and total_planned_queries > 0:
        all_rows: List[Dict[str, Any]] = []
        pagination_meta: List[Dict[str, Any]] = []
        status_box = st.empty()
        overall_progress = st.progress(0, text="Starting batch lookup...")

        query_index = 0
        for orig, dest, orig_id, dest_id in valid_sectors:
            sector_label = f"{orig}-{dest}"
            for svc_class in selected_classes:
                for page_num in range(int(max_pages)):
                    query_index += 1
                    overall_progress.progress(
                        (query_index - 1) / total_planned_queries,
                        text=f"Fetching {sector_label} [{svc_class}] (Page {page_num + 1}/{max_pages}) — Query {query_index}/{total_planned_queries}...",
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
                            status_placeholder=status_box,
                        )
                    except requests.HTTPError as http_err:
                        st.error(f"HTTP Error on {sector_label} [{svc_class}]: {http_err}")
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

    # -------------------------------------------------------------------------
    # Analytics & Comparative Views
    # -------------------------------------------------------------------------
    if "results_df" in st.session_state and not st.session_state["results_df"].empty:
        df: pd.DataFrame = st.session_state["results_df"].copy()
        pag_df: pd.DataFrame = st.session_state.get("pagination_df", pd.DataFrame())

        st.divider()

        f1, f2, f3, f4 = st.columns(4)
        sector_filter = f1.multiselect(
            "Filter Sector",
            options=sorted(df["Sector"].unique()),
            default=sorted(df["Sector"].unique()),
        )
        class_filter = f2.multiselect(
            "Filter Class",
            options=sorted(df["Class"].unique()),
            default=sorted(df["Class"].unique()),
        )
        group_filter = f3.multiselect(
            "Filter Operator Group",
            options=sorted(df["Group"].unique()),
            default=sorted(df["Group"].unique()),
        )
        only_available = f4.checkbox("Only Seats Avail > 0", value=False)

        filtered = df[
            df["Sector"].isin(sector_filter)
            & df["Class"].isin(class_filter)
            & df["Group"].isin(group_filter)
        ]
        if only_available:
            filtered = filtered[filtered["Seats Avail"] > 0]

        my_df = filtered[filtered["Group"].str.startswith("My Airline")]
        comp_df = filtered[~filtered["Group"].str.startswith("My Airline")]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Itineraries", len(filtered))
        k2.metric(
            "My Airline Options",
            len(my_df),
            delta=f"{(len(my_df)/len(filtered)*100):.1f}% share" if len(filtered) else "0%",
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
                "📊 Sector & Carrier Benchmark",
                "🔄 Transfer Hub & Layover Analysis",
                "📋 All Itineraries Explorer",
                "📑 API Pagination Coverage",
            ]
        )

        with tab_bench:
            st.subheader("My Airline vs. Competitors by Sector & Class")
            if filtered.empty:
                st.info("No itineraries match the current filters.")
            else:
                summary = (
                    filtered.groupby(["Sector", "Class", "Group", "Carrier"], as_index=False)
                    .agg(
                        Itineraries=("Flights", "count"),
                        Direct=("Stops", lambda s: int((s == 0).sum())),
                        Connecting=("Stops", lambda s: int((s > 0).sum())),
                        Min_Fare=("Price (AS$)", "min"),
                        Avg_Fare=("Price (AS$)", "mean"),
                        Avg_Duration_Min=("Duration (min)", "mean"),
                        Avg_Transfer_Min=("Transfer (min)", lambda s: s[s > 0].mean() if (s > 0).any() else 0.0),
                        Open_Seats_Sum=("Seats Avail", "sum"),
                    )
                    .sort_values(["Sector", "Class", "Group", "Avg_Fare"])
                )
                summary["Avg Duration"] = summary["Avg_Duration_Min"].apply(format_minutes)
                summary["Avg Layover"] = summary["Avg_Transfer_Min"].apply(
                    lambda m: format_minutes(m) if m > 0 else "—"
                )
                summary["Min Fare"] = summary["Min_Fare"].map(lambda x: f"AS$ {x:,.0f}")
                summary["Avg Fare"] = summary["Avg_Fare"].map(lambda x: f"AS$ {x:,.0f}")

                display_cols = [
                    "Sector",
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
                    "Open_Seats_Sum",
                ]
                st.dataframe(summary[display_cols], use_container_width=True, hide_index=True)

        with tab_hubs:
            st.subheader("Connecting Itinerary & Hub Efficiency Breakdown")
            conn_df = filtered[filtered["Stops"] > 0].copy()
            if conn_df.empty:
                st.info("No multi-segment connecting itineraries found in the current selection (try `maxStops >= 1`).")
            else:
                hub_summary = (
                    conn_df.groupby(["Sector", "Class", "Group", "Carrier", "Via"], as_index=False)
                    .agg(
                        Connections=("Flights", "count"),
                        Min_Layover_Min=("Transfer (min)", "min"),
                        Avg_Layover_Min=("Transfer (min)", "mean"),
                        Max_Layover_Min=("Transfer (min)", "max"),
                        Avg_Total_Dur=("Duration (min)", "mean"),
                        Avg_Fare=("Price (AS$)", "mean"),
                        Avail_Options=("Seats Avail", lambda s: int((s > 0).sum())),
                    )
                    .sort_values(["Sector", "Class", "Avg_Total_Dur"])
                )
                hub_summary["Min Layover"] = hub_summary["Min_Layover_Min"].apply(format_minutes)
                hub_summary["Avg Layover"] = hub_summary["Avg_Layover_Min"].apply(format_minutes)
                hub_summary["Max Layover"] = hub_summary["Max_Layover_Min"].apply(format_minutes)
                hub_summary["Avg Total Time"] = hub_summary["Avg_Total_Dur"].apply(format_minutes)
                hub_summary["Avg Fare"] = hub_summary["Avg_Fare"].map(lambda x: f"AS$ {x:,.0f}")

                st.dataframe(
                    hub_summary[
                        [
                            "Sector",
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
            st.subheader("Detailed Itinerary Comparison Table")
            sort_by = st.selectbox(
                "Sort itineraries by",
                options=["Duration (min)", "Price (AS$)", "Transfer (min)", "Departure (UTC)", "Seats Avail"],
                index=0,
            )
            sorted_df = filtered.sort_values(by=["Sector", "Class", sort_by], ascending=[True, True, sort_by != "Seats Avail"])

            table_cols = [
                "Sector",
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
                "⬇️ Download Filtered Results (CSV)",
                data=csv_data,
                file_name="airlinesim_transfer_analysis.csv",
                mime="text/csv",
            )

        with tab_meta:
            st.subheader("API Pagination & Coverage Check")
            st.caption(
                "AirlineSim returns results ordered by departure/relevance up to `pageSize`. "
                "If `Total Available` exceeds `Returned`, increase `Max Pages per Query` in the sidebar."
            )
            if not pag_df.empty:
                st.dataframe(pag_df, use_container_width=True, hide_index=True)

    elif "results_df" in st.session_state:
        st.warning("The API returned 0 itineraries for the requested sectors and parameters.")


if __name__ == "__main__":
    main()
