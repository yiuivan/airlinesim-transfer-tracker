import os
import time
import json
import datetime
import requests
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AirlineSim HKG Route & Transfer Analyzer", layout="wide")

# Read API key from Streamlit Cloud Secrets or environment variables
AS_API_KEY = st.secrets.get("AIRLINESIM_TOKEN", os.environ.get("AIRLINESIM_TOKEN", "")).strip()
BASE_URL = "https://paine.airlinesim.aero/api/v2/distribution-system/trips"
AIRPORTS_FILE = "airports.json"


@st.cache_data
def load_airports():
    with open(AIRPORTS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def build_lookup(included_list):
    return {g.get("_template", ""): g.get("resources", {}) for g in included_list}


def parse_trips(raw_json, my_airline_code, my_enterprise_id, deduplicate=True):
    lookup = build_lookup(raw_json.get("included", []))
    airports = lookup.get("/api/v2/airports/{id}", {})
    enterprises = lookup.get("/api/v2/enterprises/{id}", {})
    flights = lookup.get("/api/v2/flights/{id}", {})
    aircraft = lookup.get("/api/v2/aircraft-types/{id}", {})

    rows = []
    seen = {}

    for idx, trip in enumerate(raw_json.get("data", []), start=1):
        itin = trip["itineraries"][0]
        carrier_id = itin["carrier"]["id"]
        carrier_code = enterprises.get(str(carrier_id), {}).get("code", str(carrier_id))
        is_mine = (carrier_id == my_enterprise_id) or (carrier_code == my_airline_code)

        seg_codes, flight_nums, equip_list = [], [], []
        via_hkg = False
        for seg in itin.get("segments", []):
            orig = airports.get(str(seg["origin"]["id"]), {}).get("iataCode", "?")
            dest = airports.get(str(seg["destination"]["id"]), {}).get("iataCode", "?")
            if "HKG" in (orig, dest):
                via_hkg = True
            if not seg_codes:
                seg_codes.append(orig)
            seg_codes.append(dest)

            if seg.get("flight"):
                f_obj = flights.get(str(seg["flight"]["id"]), {})
                flight_nums.append(f_obj.get("code", "?"))
                eq_id = str(f_obj.get("equipment", {}).get("id", ""))
                equip_list.append(aircraft.get(eq_id, {}).get("code", "?"))
            else:
                flight_nums.append("GROUND")
                equip_list.append("GND")

        layover_min = 0
        if len(itin.get("segments", [])) == 2:
            arr_1 = datetime.datetime.fromisoformat(itin["segments"][0]["arrival"].replace("Z", "+00:00"))
            dep_2 = datetime.datetime.fromisoformat(itin["segments"][1]["departure"].replace("Z", "+00:00"))
            layover_min = int((dep_2 - arr_1).total_seconds() // 60)

        routing_str = "-".join(seg_codes)
        flights_str = "/".join(flight_nums)
        equip_str = "/".join(equip_list)
        hours = round(itin["elapsedJourneyTime"]["value"], 2)
        fare_as = round(itin["fare"]["totalPrice"]["millesimal"] / 1000, 2)
        fare_code = itin["fare"]["code"]
        avail = trip["availability"]

        dedup_key = (carrier_code, flights_str, layover_min, fare_as)
        if deduplicate and dedup_key in seen:
            seen[dedup_key]["72h Freq"] += 1
            seen[dedup_key]["Max Avail"] = max(seen[dedup_key]["Max Avail"], avail)
            continue

        row = {
            "ORS Rank": idx,
            "Carrier": carrier_code,
            "Routing": routing_str,
            "Flights": flights_str,
            "Equip": equip_str,
            "Total Time (h)": hours,
            "Layover (m)": layover_min,
            "Fare (AS)": fare_as,
            "Booking Code": fare_code,
            "Max Avail": avail,
            "72h Freq": 1,
            "_is_mine": is_mine,
            "_via_hkg": via_hkg,
        }
        seen[dedup_key] = row
        rows.append(row)

    return raw_json.get("pagination", {}).get("count", 0), rows


def fetch_trips(origin_id, dest_id, service_class, max_stops, plating_carrier_id=None, status_box=None):
    headers = {"accept": "application/json", "X-Api-Key": AS_API_KEY}
    params = {
        "originId": origin_id,
        "destinationId": dest_id,
        "serviceClass": service_class,
        "searchType": "ONEWAY",
        "capacity": 0,  # Set to 0 to include sold-out flights (Avail=0) for capacity/upgauge checks
        "maxStops": max_stops,
        "useGroundNetwork": "true",
        "sort": "neutral",
        "page": 0,
        "pageSize": 50,
    }
    if plating_carrier_id:
        params["platingCarrierIds"] = plating_carrier_id

    for attempt in range(1, 6):
        resp = requests.get(BASE_URL, headers=headers, params=params, timeout=30)
        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", 15))
            wait_sec = max(retry_after + 3, 10 * attempt)
            if status_box:
                status_box.warning(f"Rate limited by AirlineSim API (429). Waiting {wait_sec}s before retry...")
            time.sleep(wait_sec)
            continue
        resp.raise_for_status()
        return resp.json()

    raise RuntimeError("Exceeded retry limit due to 429 rate limits. Please try again shortly.")


# --- Sidebar Configuration ---
st.sidebar.header("Parameters")
my_code = st.sidebar.text_input("Airline Code", value="FA").strip().upper()
my_id = st.sidebar.number_input("Enterprise ID", value=3313, step=1)
service_class = st.sidebar.selectbox("Cabin Class", ["Y", "C", "F"], index=0)
max_stops = st.sidebar.selectbox("Max Stops (0 = Nonstop Only, 1 = Connecting)", [1, 0], index=0)
dedup = st.sidebar.checkbox("Merge Duplicate Flights in 72h Window", value=True)
include_sold_out = st.sidebar.checkbox("Show Sold-Out Flights (Avail = 0)", value=True)

st.title("AirlineSim HKG Route & Transfer Analyzer")
st.caption("Enter origin and destination IATA codes to query live Paine ORS data and generate a clean report.")

airports_db = load_airports()

col1, col2, col3 = st.columns([2, 2, 1])
with col1:
    orig_input = st.text_input("Origin IATA (comma-separated for multiple)", value="TPE, SYD").upper()
with col2:
    dest_input = st.text_input("Destination IATA (comma-separated for multiple)", value="HKG, LHR").upper()
with col3:
    bidirectional = st.checkbox("Include Return Direction", value=True)

if st.button("Run Query & Generate Report", type="primary"):
    if not AS_API_KEY:
        st.error("AIRLINESIM_TOKEN is missing. Add it to Streamlit Cloud Secrets or your environment variables.")
        st.stop()

    orig_list = [x.strip() for x in orig_input.split(",") if x.strip()]
    dest_list = [x.strip() for x in dest_input.split(",") if x.strip()]

    pairs = []
    for o in orig_list:
        for d in dest_list:
            if o != d and (o, d) not in pairs:
                pairs.append((o, d))
            if bidirectional and o != d and (d, o) not in pairs:
                pairs.append((d, o))

    if not pairs:
        st.warning("Please enter at least one valid origin-destination airport pair.")
        st.stop()

    progress = st.progress(0)
    status_box = st.empty()
    md_export_lines = [f"# AirlineSim Route Analysis Digest ({datetime.date.today().isoformat()}) | Class: {service_class}\n"]

    for idx, (o_code, d_code) in enumerate(pairs):
        if o_code not in airports_db or d_code not in airports_db:
            st.warning(f"Airport code not found in airports.json: {o_code} or {d_code}. Skipping.")
            continue

        status_box.info(f"Querying {o_code} -> {d_code} ({idx + 1}/{len(pairs)})...")
        raw_market = fetch_trips(
            airports_db[o_code]["id"], airports_db[d_code]["id"], service_class, max_stops, status_box=status_box
        )
        total_opts, market_rows = parse_trips(raw_market, my_code, my_id, deduplicate=dedup)
        time.sleep(12)  # Respect per-account API rate limit

        if not include_sold_out:
            market_rows = [r for r in market_rows if r["Max Avail"] > 0]

        # Run dedicated carrier query if your airline is not in the Top 50
        mine_rows = [r for r in market_rows if r["_is_mine"]]
        if not mine_rows:
            raw_mine = fetch_trips(
                airports_db[o_code]["id"], airports_db[d_code]["id"], service_class, max_stops,
                plating_carrier_id=my_id, status_box=status_box
            )
            _, mine_rows = parse_trips(raw_mine, my_code, my_id, deduplicate=dedup)
            time.sleep(12)

        st.subheader(f"{o_code} -> {d_code} (Total Market Options: {total_opts})")
        display_cols = [
            "ORS Rank", "Carrier", "Routing", "Flights", "Equip",
            "Total Time (h)", "Layover (m)", "Fare (AS)", "Booking Code", "Max Avail", "72h Freq"
        ]

        df_market = pd.DataFrame(market_rows)[display_cols] if market_rows else pd.DataFrame(columns=display_cols)
        st.markdown("**Top 15 ORS Market Benchmark**")
        st.dataframe(df_market.head(15), use_container_width=True, hide_index=True)

        st.markdown(f"**{my_code} Plated Options**")
        if mine_rows:
            df_mine = pd.DataFrame(mine_rows)[display_cols]
            st.dataframe(df_mine, use_container_width=True, hide_index=True)
        else:
            st.info(f"No {my_code} flights found for {o_code} -> {d_code} under current filters.")

        # Build clean Markdown block (without currency symbols) for easy AI follow-up analysis
        md_export_lines.append(f"## {o_code}-{d_code}_{service_class} (Total Market Options: {total_opts})")
        md_export_lines.append(df_market.head(15).to_markdown(index=False))
        md_export_lines.append(f"\n### {my_code} Plated Options")
        md_export_lines.append(pd.DataFrame(mine_rows)[display_cols].to_markdown(index=False) if mine_rows else "None")
        md_export_lines.append("\n---\n")

        progress.progress((idx + 1) / len(pairs))

    status_box.success("Query complete!")
    full_md = "\n".join(md_export_lines)
    st.subheader("One-Click Copy Markdown Digest")
    st.code(full_md, language="markdown")
