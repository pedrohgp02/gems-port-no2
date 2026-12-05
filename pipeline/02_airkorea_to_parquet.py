# step 02, turns AirKorea's 394 MB excel file of final 2024 hourly data into one tidy parquet, run it once
# calamine reads the xlsx way faster than openpyxl, all 12 monthly sheets take about a minute
# only NO2 comes out, the file has five other pollutants too but nothing in the pipeline uses them
# AirKorea stamps each hour by its END, so 2024070110 is the average from 09 to 10 KST
# hour_start_utc is the start of that hour in UTC, which is what 06 matches each GEMS pixel time against

import time
import numpy as np
import pandas as pd
from python_calamine import CalamineWorkbook
from common import AIRKOREA_XLSX, AIRKOREA_HOURLY, STATIONS_RAW

# the Korean column headers we need, mapped to our names
COLS = {"측정소코드": "code", "측정소명": "name", "망": "network", "주소": "addr", "측정일시": "stamp", "이산화질소(NO2)": "no2_ppm"}

t0 = time.time()
wb = CalamineWorkbook.from_path(str(AIRKOREA_XLSX))
parts = []
meta = []
for sh in wb.sheet_names:
    # one sheet per month, read whole and then cut down to the columns in COLS
    rows = wb.get_sheet_by_name(sh).to_python()
    header = [str(h).strip() for h in rows[0]]
    idx = {COLS[h]: i for i, h in enumerate(header) if h in COLS}
    body = rows[1:]
    df = pd.DataFrame({c: [r[i] for r in body] for c, i in idx.items()})

    # drop blank rows, and turn station codes read as floats (111121.0) back into plain text
    df = df[df.code.astype(str).str.strip() != ""]
    df["code"] = df.code.astype(str).str.replace(r"\.0$", "", regex=True)

    # blank cells come through as empty strings, so anything that isn't a number becomes NaN
    df["no2_ppm"] = pd.to_numeric(df.no2_ppm, errors="coerce").astype(np.float32)

    # the stamp is YYYYMMDDHH with hours running 1 to 24, hour 24 is midnight of the next day, and adding hours to the date handles that for free
    stamp = pd.to_numeric(df.stamp, errors="coerce").astype("Int64").astype(str)
    day = pd.to_datetime(stamp.str[:8], format="%Y%m%d", errors="coerce")
    hh = pd.to_numeric(stamp.str[8:10], errors="coerce")
    time_kst_end = day + pd.to_timedelta(hh, unit="h")
    df["hour_start_utc"] = (time_kst_end - pd.Timedelta(hours=1)).dt.tz_localize("Asia/Seoul").dt.tz_convert("UTC")

    meta.append(df[["code", "name", "network", "addr"]].drop_duplicates("code", keep="last"))
    parts.append(df[["code", "hour_start_utc", "no2_ppm"]])
    print(f"{sh.strip():>10}  rows {len(df):>7,}  stations {df.code.nunique()}  {time.time() - t0:.0f}s", flush=True)
    # each sheet is millions of cells, so free it before reading the next one
    del rows, body

hourly = pd.concat(parts, ignore_index=True)
hourly["code"] = hourly.code.astype("category")

# AirKorea sometimes marks invalid hours with negative numbers, and NO2 above 1 ppm isn't real either
hourly.loc[hourly.no2_ppm < 0, "no2_ppm"] = np.nan
hourly.loc[hourly.no2_ppm > 1, "no2_ppm"] = np.nan

# everything after this works in ppb
hourly["no2_ppb"] = (hourly.no2_ppm * 1000).astype(np.float32)
hourly = hourly.drop(columns="no2_ppm")
hourly.to_parquet(AIRKOREA_HOURLY, index=False)

# one row per station, and if a station moved or changed network during the year, the last month's info wins
st = pd.concat(meta, ignore_index=True).drop_duplicates("code", keep="last").reset_index(drop=True)
st.to_parquet(STATIONS_RAW, index=False)

print(f"\nwrote {AIRKOREA_HOURLY.name}  {len(hourly):,} rows  {time.time() - t0:.0f}s")
print(f"wrote {STATIONS_RAW.name}  {len(st)} stations")
print("\nstations per network type")
print(st.network.value_counts().to_string())
print("\nNO2 ppb summary", hourly.no2_ppb.describe().round(1).to_dict())
