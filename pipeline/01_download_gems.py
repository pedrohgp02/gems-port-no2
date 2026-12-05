# step 01, downloads every GEMS L2 NO2 scan over Korea, but only the parts of each file we actually use
# a full file is about 275 MB and two thirds of that is the 3D averaging kernel, which nothing here needs
# so instead of downloading whole files, h5py reads just the 2D fields straight off the server, a small slice of each file
# the sun and view angles stay on the server too, common.view_geometry rebuilds them from position and time
# every pixel inside the Korea box is kept with its flags, the strict QC (common.QC) only gets applied later, in 06 and 07
# the server only answers from the institution's network, and a full year takes days, so this runs on its own before run_all.sh
# usage  python pipeline/01_download_gems.py 202407 202406   (no months means MONTHS below)

import sys
import re
import time
import socket
import threading
import h5py
import paramiko
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from common import GEMS_HOST, GEMS_PORT, GEMS_USER, GEMS_PASS, GEMS_BASE, GEMS_DIR, KOREA, view_geometry

# stop right away with a clear message if the login isn't in the shell, instead of a confusing connection error later
if not (GEMS_HOST and GEMS_USER and GEMS_PASS):
    sys.exit("set GEMS_HOST, GEMS_PORT, GEMS_USER and GEMS_PASS in your shell to download GEMS")

# the months to get when you don't name any
MONTHS = ["202407"]

# the server throttles parallel connections hard, two at once turned out to be the sweet spot
WORKERS = 2

# reads go in 32 KB blocks, the biggest single request paramiko's sftp will send
BLOCK = 1 << 15

# GEMS stores its pixel times as seconds since this moment, the J2000 epoch
J2000 = pd.Timestamp("2000-01-01 12:00:00", tz="UTC")

# scan file names carry the date, the time slot in UTC and the sector, like GK2_GEMS_L2_20240701_0345_NO2_FC_DPRO_ORI.nc
FNAME = re.compile(r"GK2_GEMS_L2_(\d{8})_(\d{4})_NO2_([A-Za-z\-]+)_DPRO_ORI\.nc")

# the 2D fields we keep, the name inside the file mapped to our column name
GEO = {"Latitude": "lat", "Longitude": "lon"}
DAT = {"ColumnAmountNO2Trop": "no2_trop", "CloudFraction": "cloud_fraction", "AmfTrop": "amf_trop", "Reflectivity440": "reflectivity440", "FinalAlgorithmFlags": "flag", "AlgorithmQualityFlags": "algo_flag"}

# midday scans go first, so a half-finished month already covers every day, and the edges of the day fill in after
SLOT_ORDER = ["0345", "0145", "0545", "0245", "0445", "0045", "0645", "0745", "2345"]


class RemoteFile:
    """
    A file-like wrapper so h5py can read a file that sits on the sftp server.
    h5py only ever asks for small byte ranges, so this fetches them in 32 KB blocks and keeps every block it has seen in a cache.
    """

    def __init__(self, f, size):
        self.f = f
        self.size = size
        self.pos = 0
        self.cache = {}

    def seek(self, off, whence=0):
        # whence works like a normal file, 0 counts from the start, 1 from where we are, 2 from the end
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos = self.pos + off
        else:
            self.pos = self.size + off
        return self.pos

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True

    def fetch(self, blocks):
        """Download every block we don't have yet in one readv, which sends all the requests at once instead of waiting on each one over a slow link."""
        missing = sorted(b for b in set(blocks) if b not in self.cache)
        if not missing:
            return
        requests = [(b * BLOCK, min(BLOCK, self.size - b * BLOCK)) for b in missing]
        for b, data in zip(missing, self.f.readv(requests)):
            self.cache[b] = data

    def prefetch(self, ranges):
        """Fetch every block a list of (offset, length) byte ranges touches, all in one go."""
        self.fetch([b for off, n in ranges for b in range(off // BLOCK, (off + n - 1) // BLOCK + 1)])

    def read(self, n=-1):
        """Read n bytes from where we are, or everything left when n is negative."""
        end = self.size if n < 0 else min(self.pos + n, self.size)
        if end <= self.pos:
            return b""
        b0 = self.pos // BLOCK
        b1 = (end - 1) // BLOCK
        self.fetch(range(b0, b1 + 1))
        buf = b"".join(self.cache[b] for b in range(b0, b1 + 1))
        out = buf[self.pos - b0 * BLOCK:end - b0 * BLOCK]
        self.pos = end
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def connect():
    """Open one sftp session, with a keepalive and a read timeout, so a dropped link raises an error and gets retried instead of hanging forever."""
    sock = socket.create_connection((GEMS_HOST, GEMS_PORT), timeout=60)
    t = paramiko.Transport(sock)
    # a huge window and rekey limits, so long reads don't keep stalling on paramiko's small defaults
    t.default_window_size = 2147483647
    t.packetizer.REKEY_BYTES = pow(2, 40)
    t.packetizer.REKEY_PACKETS = pow(2, 40)
    t.connect(username=GEMS_USER, password=GEMS_PASS)
    t.set_keepalive(30)
    s = paramiko.SFTPClient.from_transport(t)
    s.get_channel().settimeout(120)
    return t, s


def read_scan(sftp, path, stamp, sector):
    """Read one scan off the server and return every pixel inside the Korea box, with its flags, angles and measurement time."""
    size = sftp.stat(path).st_size
    rf = sftp.open(path, "rb")
    r = RemoteFile(rf, size)
    h = h5py.File(r, "r")
    try:
        g = h["Geolocation Fields"]
        d = h["Data Fields"]

        # find where every chunk of the fields we need sits inside the file, then pull them all in one stream
        dsets = [g[k] for k in list(GEO) + ["Time"]] + [d[k] for k in DAT]
        ranges = []
        for ds in dsets:
            if ds.chunks is None:
                ranges.append((ds.id.get_offset(), ds.id.get_storage_size()))
            else:
                ranges += [(ci.byte_offset, ci.size) for ci in (ds.id.get_chunk_info(i) for i in range(ds.id.get_num_chunks()))]
        r.prefetch([x for x in ranges if x[0] is not None and x[1] > 0])

        # keep only the pixels inside the Korea box
        lat = g["Latitude"][:]
        lon = g["Longitude"][:]
        la0, la1, lo0, lo1 = KOREA
        m = (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)
        if not m.any():
            return pd.DataFrame()
        iy, ix = np.where(m)
        out = {"lat": lat[m], "lon": lon[m]}
        for k, c in DAT.items():
            out[c] = d[k][:][m]
        tsec = g["Time"][:]
    finally:
        # close h5py before the sftp handle, the other way round segfaults on exit
        h.close()
        rf.close()

    df = pd.DataFrame(out)
    # each pixel's row and column in the scan image, nothing downstream needs them but they let you rebuild the image
    df["iy"] = iy.astype(np.int16)
    df["ix"] = ix.astype(np.int16)
    # GEMS sweeps the scene column by column, so each image column has its own measurement time, in seconds since J2000
    df["pixel_time_utc"] = J2000 + pd.to_timedelta(tsec[ix], unit="s")
    df["scan_time_utc"] = stamp
    df["sector"] = sector
    df["sza"], df["vza"], df["glint"], df["amf_geo"] = view_geometry(df.lat.to_numpy(), df.lon.to_numpy(), df.pixel_time_utc)

    # float32 halves the file size and is plenty of precision for these fields
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)

    # missing values come through as -1e30, turn them into NaN
    for c in ["no2_trop", "cloud_fraction", "amf_trop", "reflectivity440"]:
        df.loc[df[c] < -1e29, c] = np.nan
    return df


# each worker thread keeps its own sftp session, since one paramiko session can't be shared safely between threads
local = threading.local()


def sftp():
    """This thread's sftp session, opened the first time the thread needs one."""
    if getattr(local, "s", None) is None:
        local.t, local.s = connect()
    return local.s


def reset():
    """Drop this thread's session after an error, so the next sftp() call opens a fresh one."""
    try:
        local.s.close()
        local.t.close()
    except Exception:
        pass
    local.s = None


def done(ym, fn):
    """True when a scan is already on disk, as a parquet, or as an .empty marker when it had no pixels over Korea."""
    stem = GEMS_DIR / ym / fn
    return stem.with_suffix(".parquet").exists() or stem.with_suffix(".empty").exists()


def slot_rank(fn):
    """Where a scan's time slot sits in SLOT_ORDER, slots that aren't in the list go last."""
    hhmm = FNAME.match(fn).group(2)
    return SLOT_ORDER.index(hhmm) if hhmm in SLOT_ORDER else 99


def do_file(ym, day, fn):
    """Download one scan into data/gems_scans/<month>/, retrying a dropped connection up to three times. Returns a one-line log message."""
    out = GEMS_DIR / ym / fn.replace(".nc", ".parquet")
    empty = GEMS_DIR / ym / fn.replace(".nc", ".empty")
    mt = FNAME.match(fn)
    stamp = pd.to_datetime(mt.group(1) + mt.group(2), format="%Y%m%d%H%M", utc=True)
    # the sector code without its suffix, so FC-ETC becomes FC
    sector = mt.group(3).split("-")[0]
    t0 = time.time()
    for attempt in range(3):
        try:
            df = read_scan(sftp(), f"{GEMS_BASE}/{ym}/{day}/{fn}", stamp, sector)
            break
        except Exception as e:
            print("retry", fn, attempt, repr(e)[:120], flush=True)
            reset()
            time.sleep(5)
    else:
        return f"FAILED {fn}"

    if len(df):
        # write under a temp name first and rename it, so a killed run never leaves half a file behind
        tmp = out.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.rename(out)
    else:
        # an empty marker, so the next run knows this scan has nothing over Korea and doesn't ask for it again
        empty.write_text("no korea pixels")
    good = int((df.flag == 0).sum()) if len(df) else 0
    return f"{fn}  korea_px={len(df)}  good={good}  {time.time() - t0:.0f}s"


def run(ex, todo):
    """One pass over a list of scans, printing progress, and handing back the ones that failed so they can get another go."""
    failed = []
    t0 = time.time()
    futs = {ex.submit(do_file, *x): x for x in todo}
    for i, fut in enumerate(as_completed(futs), 1):
        try:
            msg = fut.result()
        except Exception as e:
            msg = "scan failed " + repr(e)[:200]
        if msg.startswith(("FAILED", "scan failed")):
            failed.append(futs[fut])
        el = (time.time() - t0) / 60
        print(f"[{i}/{len(todo)}  {el:.0f} min  eta {el / i * (len(todo) - i):.0f} min]  {msg}", flush=True)
    return failed


if __name__ == "__main__":
    months = sys.argv[1:] or MONTHS

    # list every scan file on the server for those months
    t, s = connect()
    tasks = []
    for ym in months:
        (GEMS_DIR / ym).mkdir(parents=True, exist_ok=True)
        try:
            days = sorted(s.listdir(f"{GEMS_BASE}/{ym}"))
        except IOError:
            print("no folder for", ym)
            continue
        for d in days:
            tasks += [(ym, d, fn) for fn in s.listdir(f"{GEMS_BASE}/{ym}/{d}") if FNAME.match(fn)]
    s.close()
    t.close()

    # midday slots first, then by month and day, and skip whatever is already on disk
    tasks.sort(key=lambda x: (slot_rank(x[2]), x[0], x[1]))
    todo = [x for x in tasks if not done(x[0], x[2])]
    print(len(tasks), "scans across", months, "|", len(todo), "still to get", flush=True)

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        failed = run(ex, todo)
        # the server sometimes drops a whole stretch of scans, so those get two more goes after a pause
        for _ in range(2):
            if not failed:
                break
            print(f"\n{len(failed)} scans failed, waiting 10 min and trying them again", flush=True)
            time.sleep(600)
            failed = run(ex, failed)
    print("finished", months, "|", f"{len(failed)} scans still missing, rerun the same command later to get them" if failed else "nothing missing")
