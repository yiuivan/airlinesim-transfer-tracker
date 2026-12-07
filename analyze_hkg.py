import os
import json
import datetime
import requests
from google import genai

AS_API_TOKEN = os.environ["AIRLINESIM_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
MY_AIRLINE_CODE = "AAH"  # <-- Replace with your airline code

BASE_URL = "https://paine.airlinesim.aero/api/v2/distribution-system/trips"
AIRPORTS_FILE = "airports.json"
HEADERS = {
    "accept": "application/json",
    "Authorization": f"Bearer {AS_API_TOKEN}",
}

# Define your target HKG transfer city pairs using standard IATA codes
ROUTES = [
    {"origin": "SYD", "destination": "LHR", "serviceClass": "Y"},
    {"origin": "LHR", "destination": "SYD", "serviceClass": "Y"},
    # {"origin": "MEL", "destination": "CDG", "serviceClass": "Y"},
    # {"origin": "NRT", "destination": "FRA", "serviceClass": "C"},
]

def load_airports():
    if os.path.exists(AIRPORTS_FILE):
        with open(AIRPORTS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_airports(airports_db):
    with open(AIRPORTS_FILE, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(airports_db.items())), f, indent=2)

def harvest_included_airports(raw_json, airports_db):
    """Automatically adds any new airports seen in `included` to airports.json."""
    updated = False
    for group in raw_json.get("included", []):
        if group.get("_template") == "/api/v2/airports/{id}":
            for ap in group.get("resources", {}).values():
                code = ap.get("iataCode", "").upper()
                if code and code not in airports_db:
                    airports_db[code] = {
                        "id": ap["id"],
                        "name": ap.get("shortName", ""),
                        "countryId": ap.get("country", {}).get("id"),
                    }
                    updated = True
    return updated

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
            carrier_id = str(itin["carrier"]["id"])
            carrier_code = enterprises.get(carrier_id, {}).get("code", carrier_id)
            if carrier_code == MY_AIRLINE_CODE:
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

                f_obj = flights.get(str(seg["flight"]["id"]), {})
                flight_nums.append(f_obj.get("code", "?"))
                eq_id = str(f_obj.get("equipment", {}).get("id", ""))
                equip_list.append(aircraft.get(eq_id, {}).get("code", "?"))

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
            "orsRank": idx,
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

def fetch_trips(origin_id, dest_id, service_class):
    params = {
        "originId": origin_id,
        "destinationId": dest_id,
        "serviceClass": service_class,
        "searchType": "ONE_WAY",  # Gives a clean 1-way leaderboard per direction
        "capacity": 1,
        "maxStops": 1,
        "useGroundNetwork": "true",
        "matchInboundCarrier": "false",
        "page": 0,
        "pageSize": 50,
    }
    resp = requests.get(BASE_URL, headers=HEADERS, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()

def main():
    today = datetime.date.today().isoformat()
    os.makedirs("data", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    airports_db = load_airports()
    airports_modified = False
    clean_market_data = {}

    for route in ROUTES:
        orig_code = route["origin"].upper()
        dest_code = route["destination"].upper()

        if orig_code not in airports_db or dest_code not in airports_db:
            print(f"Skipping {orig_code}-{dest_code}: missing airport ID in {AIRPORTS_FILE}")
            continue

        route_label = f"{orig_code}-{dest_code}_{route['serviceClass']}"
        print(f"Fetching {route_label}...")

        raw = fetch_trips(airports_db[orig_code]["id"], airports_db[dest_code]["id"], route["serviceClass"])
        if harvest_included_airports(raw, airports_db):
            airports_modified = True

        parsed = parse_trips(raw)
        clean_market_data[route_label] = parsed

        with open(f"data/{today}_{route_label}.json", "w", encoding="utf-8") as f:
            json.dump(parsed, f, indent=2)

    if airports_modified:
        save_airports(airports_db)
        print(f"Updated {AIRPORTS_FILE} with newly discovered airports.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""
You are an AirlineSim revenue management and hub-and-spoke analyst.
Analyze today's ({today}) ONE_WAY ORS distribution system search results for my airline ({MY_AIRLINE_CODE}) developing transfer traffic at HKG.

Note: `orsRank` reflects the exact order returned by AirlineSim's ORS engine (1 = highest preference).

For each directional city pair:
1. Identify where my airline (`myAirline: true`) or HKG routings (`viaHKG: true`) rank compared to competing hubs.
2. Compare fares (`fareAS`), layover times (`layoverMin`), equipment, and seat availability (`avail`).
3. Recommend concrete price-index adjustments or wave-timing tweaks to capture higher ORS rank without leaving yield on the table.

Market Data:
{json.dumps(clean_market_data, indent=2)}
"""

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt,
    )

    report_path = f"reports/{today}_hkg_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# HKG Transfer Pricing & ORS Report ({today})\n\n")
        f.write(response.text)

    print(f"Saved {report_path}")

if __name__ == "__main__":
    main()
