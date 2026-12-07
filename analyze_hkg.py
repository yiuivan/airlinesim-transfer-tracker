import os
import time
import json
import datetime
import requests

AS_API_KEY = os.environ["AIRLINESIM_TOKEN"].strip()

MY_AIRLINE_CODE = "FA"      # Your airline's IATA/ICAO code
MY_ENTERPRISE_ID = 3313     # Your numeric enterprise ID in Paine

BASE_URL = "https://paine.airlinesim.aero/api/v2/distribution-system/trips"
AIRPORTS_FILE = "airports.json"
HEADERS = {
    "accept": "application/json",
    "X-Api-Key": AS_API_KEY,
}

# Target HKG transfer city pairs
ROUTES = [
    {"origin": "SYD", "destination": "LHR", "serviceClass": "Y"},
    {"origin": "LHR", "destination": "SYD", "serviceClass": "Y"},
    {"origin": "MEL", "destination": "LHR", "serviceClass": "Y"},
    {"origin": "LHR", "destination": "MEL", "serviceClass": "Y"},
    {"origin": "BNE", "destination": "LHR", "serviceClass": "Y"},
    {"origin": "LHR", "destination": "BNE", "serviceClass": "Y"},
    {"origin": "TPE", "destination": "LHR", "serviceClass": "Y"},
    {"origin": "LHR", "destination": "TPE", "serviceClass": "Y"},
]


def load_airports():
    with open(AIRPORTS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def build_lookup(included_list):
    return {g.get("_template", ""): g.get("resources", {}) for g in included_list}


def parse_trips(raw_json):
    lookup = build_lookup(raw_json.get("included", []))
    airports = lookup.get("/api/v2/airports/{id}", {})
    enterprises = lookup.get("/api/v2/enterprises/{id}", {})
    flights = lookup.get("/api/v2/flights/{id}", {})
    aircraft = lookup.get("/api/v2/aircraft-types/{id}", {})

    parsed = []
    for idx, trip in enumerate(raw_json.get("data", []), start=1):
        legs_summary = []
        involves_hkg = False
        involves_me = False

        for itin in trip.get("itineraries", []):
            carrier_id = itin["carrier"]["id"]
            carrier_code = enterprises.get(str(carrier_id), {}).get("code", str(carrier_id))
            if carrier_id == MY_ENTERPRISE_ID or carrier_code == MY_AIRLINE_CODE:
                involves_me = True

            seg_codes, flight_nums, equip_list = [], [], []
            for seg in itin.get("segments", []):
                orig = airports.get(str(seg["origin"]["id"]), {}).get("iataCode", "?")
                dest = airports.get(str(seg["destination"]["id"]), {}).get("iataCode", "?")
                if "HKG" in (orig, dest):
                    involves_hkg = True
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

            legs_summary.append({
                "carrier": carrier_code,
                "routing": "-".join(seg_codes),
                "flights": "/".join(flight_nums),
                "aircraft": "/".join(equip_list),
                "hours": round(itin["elapsedJourneyTime"]["value"], 2),
                "layoverMin": layover_min,
                "avail": itin["availability"],
                "fareAS": round(itin["fare"]["totalPrice"]["millesimal"] / 1000, 2),
                "fareCode": itin["fare"]["code"],
            })

        parsed.append({
            "rank": idx,
            "totalAS": round(trip["totalPrice"]["millesimal"] / 1000, 2),
            "tripAvail": trip["availability"],
            "viaHKG": involves_hkg,
            "myAirline": involves_me,
            "legs": legs_summary,
        })

    return {
        "totalMarketOptions": raw_json.get("pagination", {}).get("count", 0),
        "trips": parsed,
    }


def fetch_trips(origin_id, dest_id, service_class, plating_carrier_id=None, max_retries=6):
    params = {
        "originId": origin_id,
        "destinationId": dest_id,
        "serviceClass": service_class,
        "searchType": "ONEWAY",
        "capacity": 1,
        "maxStops": 1,
        "useGroundNetwork": "true",
        "sort": "neutral",
        "page": 0,
        "pageSize": 50,
    }
    if plating_carrier_id:
        params["platingCarrierIds"] = plating_carrier_id

    for attempt in range(1, max_retries + 1):
        resp = requests.get(BASE_URL, headers=HEADERS, params=params, timeout=30)
        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", 15))
            wait_sec = max(retry_after + 3, 10 * attempt)
            print(f"Rate limited (429). Waiting {wait_sec}s before retry {attempt}/{max_retries}...", flush=True)
            time.sleep(wait_sec)
            continue
        resp.raise_for_status()
        return resp.json()

    raise RuntimeError(f"Exceeded {max_retries} retries due to 429 rate limits.")


def format_trip_row(t, rank_override=None):
    leg = t["legs"][0]
    rank_label = rank_override if rank_override else f"#{t['rank']}"
    tag = " **[MY AIRLINE]**" if t["myAirline"] else (" *(via HKG)*" if t["viaHKG"] else "")
    return (
        f"| {rank_label} | {leg['carrier']}{tag} | {leg['routing']} | {leg['flights']} | "
        f"{leg['aircraft']} | {leg['hours']}h | {leg['layoverMin']}m | "
        f"{leg['fareAS']:.2f} ({leg['fareCode']}) | {t['tripAvail']} |"
    )


def build_markdown_digest(today, market_data):
    lines = [
        f"# AirlineSim HKG Transfer Digest — {today}",
        f"**Airline:** `{MY_AIRLINE_CODE}` (ID `{MY_ENTERPRISE_ID}`) | **World:** Paine | **Search:** ONEWAY `neutral` ORS order",
        "",
    ]

    for label, bundle in market_data.items():
        top50 = bundle["top50Market"]
        mine = bundle["myAirlineOptions"]
        lines.append(f"## {label} (Total Bookable Market Options: {top50['totalMarketOptions']})")
        lines.append("")
        lines.append("### Top 15 ORS Market Benchmark")
        lines.append("| ORS Rank | Carrier | Routing | Flights | Equip | Total Time | Layover | Fare (AS$) | Avail |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for t in top50["trips"][:15]:
            lines.append(format_trip_row(t))

        lines.append("")
        lines.append(f"### {MY_AIRLINE_CODE} Plated Itineraries (All Bookable Options)")
        if not mine["trips"]:
            lines.append(f"*No bookable {MY_AIRLINE_CODE} itineraries found on {label}.*")
        else:
            lines.append("| Market Rank | Carrier | Routing | Flights | Equip | Total Time | Layover | Fare (AS$) | Avail |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            # Match against top50 rank if present
            top50_lookup = {
                (t["legs"][0]["flights"], t["legs"][0]["fareAS"]): t["rank"]
                for t in top50["trips"]
            }
            for idx, t in enumerate(mine["trips"], start=1):
                key = (t["legs"][0]["flights"], t["legs"][0]["fareAS"])
                m_rank = f"#{top50_lookup[key]}" if key in top50_lookup else f">50 (#{idx} own)"
                lines.append(format_trip_row(t, rank_override=m_rank))

        lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines)


def main():
    today = datetime.date.today().isoformat()
    os.makedirs("data", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    airports_db = load_airports()
    market_report_input = {}

    for route in ROUTES:
        orig_code = route["origin"].upper()
        dest_code = route["destination"].upper()
        if orig_code not in airports_db or dest_code not in airports_db:
            print(f"Skipping {orig_code}-{dest_code}: missing from {AIRPORTS_FILE}", flush=True)
            continue

        orig_id = airports_db[orig_code]["id"]
        dest_id = airports_db[dest_code]["id"]
        label = f"{orig_code}-{dest_code}_{route['serviceClass']}"
        print(f"Querying {label}...", flush=True)

        # 1. Top 50 market benchmark
        raw_market = fetch_trips(orig_id, dest_id, route["serviceClass"])
        parsed_market = parse_trips(raw_market)
        time.sleep(13)

        # 2. Dedicated carrier query if not already captured in Top 50
        already_in_top50 = any(t["myAirline"] for t in parsed_market["trips"])
        if already_in_top50:
            parsed_mine = {
                "totalMarketOptions": parsed_market["totalMarketOptions"],
                "trips": [t for t in parsed_market["trips"] if t["myAirline"]],
            }
        else:
            raw_mine = fetch_trips(orig_id, dest_id, route["serviceClass"], plating_carrier_id=MY_ENTERPRISE_ID)
            parsed_mine = parse_trips(raw_mine)
            time.sleep(13)

        market_report_input[label] = {
            "top50Market": parsed_market,
            "myAirlineOptions": parsed_mine,
        }

    # Save full JSON snapshot
    json_path = f"data/{today}_all_routes_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(market_report_input, f, indent=2)

    # Save clean Markdown digest for pasting into Gemini
    digest_path = f"reports/{today}_hkg_digest.md"
    digest_md = build_markdown_digest(today, market_report_input)
    with open(digest_path, "w", encoding="utf-8") as f:
        f.write(digest_md)

    print(f"Saved {json_path} and {digest_path}", flush=True)


if __name__ == "__main__":
    main()
