import requests
import pandas as pd
from bs4 import BeautifulSoup

def scrape_intel_wikipedia():
    url = "https://en.wikipedia.org/wiki/List_of_Intel_processors"
    print("Fetching Wikipedia master page...")

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/123.0.0.0 Safari/537.36"
    }

    resp = requests.get(url, headers=headers)  # <-- add headers
    resp.raise_for_status()
    
    soup = BeautifulSoup(resp.text, "html.parser")
    tables = soup.find_all("table", {"class": "wikitable"})
    print(f"Found {len(tables)} wikitable rows. Extracting candidate SKUs...")

    rows = []
    for table in tables:
        for row in table.find_all("tr")[1:]:
            cols = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
            if not cols:
                continue
            if any(str(y) in " ".join(cols) for y in range(2010, 2026)):
                rows.append(cols)

    print(f"Extracted {len(rows)} candidate entries (after filter).")
    return rows

if __name__ == "__main__":
    intel_data = scrape_intel_wikipedia()
    df = pd.DataFrame(intel_data)
    df.to_csv("intel_all_skus_2010_2025.csv", index=False, encoding="utf-8")
    print(f"✅ Saved {len(df)} Intel CPU entries to intel_all_skus_2010_2025.csv")
