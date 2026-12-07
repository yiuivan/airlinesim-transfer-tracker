import os
import json
import requests

AS_API_KEY = os.environ["AIRLINESIM_TOKEN"].strip()
BASE_URL = "https://paine.airlinesim.aero/api/v2/airports"
HEADERS = {
    "accept": "application/json",
    "X-Api-Key": AS_API_KEY,
}

def main():
    iata_to_id = {}
    page = 0
    page_size = 1000  # Max allowed by /api/v2/airports

    while True:
        resp = requests.get(
            BASE_URL,
            headers=HEADERS,
            params={"page": page, "pageSize": page_size},
            timeout=30,
        )
        if not resp.ok:
            print(f"API Error {resp.status_code}: {resp.text}")
        resp.raise_for_status()
        payload = resp.json()

        items = payload.get("data", [])
        if not items:
            break

        for ap in items:
            code = ap.get("iataCode")
            ap_id = ap.get("id")
            if code and ap_id:
                iata_to_id[code.upper()] = {
                    "id": ap_id,
                    "name": ap.get("shortName", ""),
                    "countryId": ap.get("country", {}).get("id"),
                    "minTransferMin": (ap.get("minimumTransferTime") or {}).get("value"),
                    "paxLevel": ap.get("passengerTrafficLevel"),
                }

        pagination = payload.get("pagination", {})
        if page + 1 >= pagination.get("pages", 1):
            break
        page += 1

    with open("airports.json", "w", encoding="utf-8") as f:
        json.dump(dict(sorted(iata_to_id.items())), f, indent=2)

    print(f"Saved {len(iata_to_id)} airports to airports.json")

if __name__ == "__main__":
    main()
