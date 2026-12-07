import os
import time
import json
import datetime
import requests
from google import genai
from google.genai import types

AS_API_KEY = os.environ["AIRLINESIM_TOKEN"].strip()
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()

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
        resp = requests.get(BASE
