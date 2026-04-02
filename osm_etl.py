"""
ETL Pipeline — OpenStreetMap Nominatim API → SQLite
----------------------------------------------------
Extract : Fetch place data for Indian cities via OSM Nominatim API
Transform: Clean, rename, cast, and filter with Pandas
Load     : Write cleaned data into a local SQLite database

Run:
    pip install requests pandas
    python osm_etl.py
"""

import requests
import pandas as pd
import sqlite3
import logging
import time

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Config ─────────────────────────────────────────────────────────────────────
CITIES = [
    "Bangalore", "Mumbai", "Delhi", "Chennai", "Hyderabad",
    "Kolkata", "Pune", "Ahmedabad", "Jaipur", "Surat",
    "Lucknow", "Kanpur", "Nagpur", "Visakhapatnam", "Bhopal",
]

BASE_URL = "https://nominatim.openstreetmap.org/search"

HEADERS = {
    # Nominatim requires a descriptive User-Agent — do not leave this blank
    "User-Agent": "osm-etl-portfolio/1.0 (learning project)"
}

DB_PATH = "osm_places.db"
TABLE_NAME = "indian_cities"


# ── EXTRACT ────────────────────────────────────────────────────────────────────
def extract(cities: list[str]) -> pd.DataFrame:
    """
    Query Nominatim for each city and collect raw API responses.
    Returns a DataFrame of raw results (one row per city hit).
    """
    log.info(f"Starting extract for {len(cities)} cities...")
    records = []

    for city in cities:
        params = {
            "q": f"{city}, India",
            "format": "json",
            "limit": 1,          # top result only
            "addressdetails": 1, # include structured address fields
        }

        try:
            response = requests.get(BASE_URL, params=params, headers=HEADERS, timeout=10)
            response.raise_for_status()
            data = response.json()

            if data:
                result = data[0]
                result["queried_city"] = city  # track what we asked for
                records.append(result)
                log.info(f"  OK  {city}")
            else:
                log.warning(f"  NO RESULT  {city}")

        except requests.RequestException as e:
            log.error(f"  FAILED  {city}: {e}")

        # Nominatim rate limit: 1 request per second (required by their policy)
        time.sleep(1.1)

    raw_df = pd.DataFrame(records)
    log.info(f"Extract complete — {len(raw_df)} records fetched.")
    return raw_df


# ── TRANSFORM ──────────────────────────────────────────────────────────────────
def transform(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and reshape the raw DataFrame.
    - Select only the columns we need
    - Rename to human-readable names
    - Cast lat/lon to float
    - Drop rows missing critical fields
    - Add a derived 'place_rank_category' column
    """
    log.info("Starting transform...")

    if raw_df.empty:
        log.error("No data to transform — raw DataFrame is empty.")
        return pd.DataFrame()

    # Select relevant columns (all present in Nominatim response)
    columns_needed = [
        "queried_city", "display_name", "lat", "lon",
        "type", "class", "importance", "place_id",
    ]

    # Keep only columns that actually exist in the response
    columns_present = [c for c in columns_needed if c in raw_df.columns]
    df = raw_df[columns_present].copy()

    # Rename columns to cleaner names
    df.rename(columns={
        "queried_city":  "city_name",
        "display_name":  "full_address",
        "lat":           "latitude",
        "lon":           "longitude",
        "type":          "place_type",
        "class":         "place_class",
        "importance":    "osm_importance_score",
        "place_id":      "osm_place_id",
    }, inplace=True)

    # Cast lat/lon from string → float (Nominatim returns them as strings)
    df["latitude"]  = pd.to_numeric(df["latitude"],  errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

    # Cast importance score to float
    if "osm_importance_score" in df.columns:
        df["osm_importance_score"] = pd.to_numeric(
            df["osm_importance_score"], errors="coerce"
        ).round(4)

    # Drop rows where lat/lon could not be parsed (critical fields)
    before = len(df)
    df.dropna(subset=["latitude", "longitude"], inplace=True)
    dropped = before - len(df)
    if dropped:
        log.warning(f"  Dropped {dropped} rows with missing lat/lon.")

    # Derived column: bucket importance score into a human-readable tier
    def rank_category(score):
        if pd.isna(score):
            return "unknown"
        if score >= 0.7:
            return "major"
        if score >= 0.5:
            return "significant"
        return "minor"

    if "osm_importance_score" in df.columns:
        df["city_tier"] = df["osm_importance_score"].apply(rank_category)

    # Reset index cleanly
    df.reset_index(drop=True, inplace=True)

    log.info(f"Transform complete — {len(df)} clean records ready.")
    return df


# ── LOAD ───────────────────────────────────────────────────────────────────────
def load(df: pd.DataFrame, db_path: str, table_name: str) -> None:
    """
    Write the cleaned DataFrame into a SQLite database.
    Uses 'replace' strategy — safe to re-run the script multiple times.
    """
    log.info(f"Starting load into '{db_path}' → table '{table_name}'...")

    if df.empty:
        log.error("Nothing to load — DataFrame is empty.")
        return

    try:
        conn = sqlite3.connect(db_path)

        df.to_sql(
            name=table_name,
            con=conn,
            if_exists="replace",  # drop + recreate on each run (idempotent)
            index=False,
        )

        # Verify by reading back row count
        count = pd.read_sql(f"SELECT COUNT(*) AS n FROM {table_name}", conn).iloc[0]["n"]
        log.info(f"Load complete — {count} rows written to '{table_name}'.")

        # Show a quick preview query to prove it works
        preview = pd.read_sql(
            f"""
            SELECT city_name, latitude, longitude, city_tier, osm_importance_score
            FROM {table_name}
            ORDER BY osm_importance_score DESC
            LIMIT 5
            """,
            conn,
        )
        log.info(f"Top 5 cities by OSM importance score:\n{preview.to_string(index=False)}")

        conn.close()

    except sqlite3.Error as e:
        log.error(f"Database error: {e}")


# ── MAIN (Orchestrator) ────────────────────────────────────────────────────────
def main():
    log.info("=" * 55)
    log.info("OSM ETL Pipeline starting")
    log.info("=" * 55)

    # Step 1 — Extract
    raw_df = extract(CITIES)

    # Step 2 — Transform
    clean_df = transform(raw_df)

    # Step 3 — Load
    load(clean_df, DB_PATH, TABLE_NAME)

    log.info("=" * 55)
    log.info("Pipeline finished successfully.")
    log.info("=" * 55)


if __name__ == "__main__":
    main()
