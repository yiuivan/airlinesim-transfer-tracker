import os
import time
import json
import datetime
import requests
from google import genai

AS_API_KEY = os.environ["AIRLINESIM_TOKEN"].strip()
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()

MY_AIRLINE_CODE = "FA"      # <-- Replace with your airline's IATA/ICAO code
MY_ENTERPRISE_ID = 3313      # <-- Replace with your numeric enterprise ID in Paine

BASE_URL = "https://paine.airlinesim.aero/api/v2/distribution-system/trips"
AIRPORTS_FILE = "airports.json"
HEADERS = {
    "accept": "application/json",
    "X-Api-Key": AS_API_KEY,
}

# Add your target HKG transfer city pairs here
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
            # Wait at least Retry-After + 3s, scaling up if the rolling window hasn't cleared yet
            wait_sec = max(retry_after + 3, 10 * attempt)
            print(f"Rate limited (429). Waiting {wait_sec}s before retry {attempt}/{max_retries}...")
            time.sleep(wait_sec)
            continue
        resp.raise_for_status()
        return resp.json()

    raise RuntimeError(f"Exceeded {max_retries} retries due to 429 rate limits.")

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
            print(f"Skipping {orig_code}-{dest_code}: missing from {AIRPORTS_FILE}")
            continue

        orig_id = airports_db[orig_code]["id"]
        dest_id = airports_db[dest_code]["id"]
        label = f"{orig_code}-{dest_code}_{route['serviceClass']}"
        print(f"Querying {label}...")

        # 1. Top 50 market benchmark
        raw_market = fetch_trips(orig_id, dest_id, route["serviceClass"])
        parsed_market = parse_trips(raw_market)
        time.sleep(13)

        # 2. Only run dedicated carrier query if your airline didn't appear in Top 50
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

# Save combined input snapshot first so data is preserved regardless of LLM status
    with open(f"data/{today}_all_routes_summary.json", "w", encoding="utf-8") as f:
        json.dump(market_report_input, f, indent=2)

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""
You are an AirlineSim revenue management and hub-and-spoke network analyst.
Analyze today's ({today}) ONEWAY ORS distribution system results for my airline ({MY_AIRLINE_CODE}, ID {MY_ENTERPRISE_ID}) developing transfer traffic via HKG.

Each directional O&D pair contains:
- `top50Market`: Top 50 bookable itineraries sorted by AirlineSim's `neutral` ORS preference order.
- `myAirlineOptions`: All bookable itineraries plated by my airline on this O&D pair.

For each city pair:
1. Compare my airline's HKG itineraries against the top competing hubs (e.g., SIN, KUL, CGK, DOH, DXB, DEL) on fare (`fareAS`), total journey time (`hours`), layover duration (`layoverMin`), equipment, and ORS rank.
2. Identify whether my itineraries appear in `top50Market` and what is holding back rank or load factor (e.g., price index too high, long bank layover, or competitor nonstops).
3. Recommend specific price-index adjustments or wave-bank timing tweaks to capture higher transfer share at HKG without sacrificing yield.

Market Data:
{json.dumps(market_report_input, indent=2)}
"""

    candidate_models = [
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
    ]

    report_text = None
    used_model = None

    for model_name in candidate_models:
        for attempt in range(1, 4):
            try:
                print(f"Generating report with {model_name} (attempt {attempt}/3)...")
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                report_text = response.text
                used_model = model_name
                break
            except Exception as e:
                print(f"{model_name} failed on attempt {attempt}: {e}")
                time.sleep(10 * attempt)
        if report_text:
            break

    if not report_text:
        raise RuntimeError("All fallback Gemini models were unavailable after retries.")

    report_path = f"reports/{today}_hkg_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# HKG Transfer Pricing & ORS Report ({today})\n")
        f.write(f"*Generated by `{used_model}`*\n\n")
        f.write(report_text)

    print(f"Saved {report_path}")

if __name__ == "__main__":
    main()
