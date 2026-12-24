"""One hour per day: read only Parquet footers and report min/max pod state per row group. Hard cap 20 MB."""
import io, json, re, struct, sys, threading, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
from tempra import asi
CAP, used, lock, TAIL = 20_000_000, 0, threading.Lock(), 80_000
def states(md):
    j = [md.row_group(0).column(k).path_in_schema for k in range(md.num_columns)].index("state_public")
    out = set()
    for i in range(md.num_row_groups):
        s = md.row_group(i).column(j).statistics
        if s is None or not s.has_min_max: return None
        out |= {s.min, s.max}
        if s.null_count: out.add("null")
    return sorted(out)
print("local day 0 check:", states(pq.ParquetFile("data/asi-raw/day=0-hour=01.parquet").metadata), flush=True)
def get(a, b):
    global used
    for k in range(8):
        with lock:
            if used + b - a + 1 > CAP: raise SystemExit("20 MB cap reached")
            used += b - a + 1
        try:
            with urllib.request.urlopen(urllib.request.Request(asi.URL, headers={"Range": f"bytes={a}-{b}"}), timeout=30) as r:
                assert r.status == 206; return r.read()
        except (OSError, AssertionError): time.sleep(1 + k)
    raise RuntimeError("failed")
remote = asi.RangeFile(asi.URL)
z = zipfile.ZipFile(io.BufferedReader(remote, 1 << 16)); used += remote.downloaded
allm = sorted(z.infolist(), key=lambda i: i.header_offset)
end = {a.filename: b.header_offset for a, b in zip(allm, allm[1:])}; end[allm[-1].filename] = z.start_dir
files = {tuple(map(int, re.findall(r"=(\d+)", i.filename))): i for i in allm if i.filename.endswith(".parquet")}
def one(day):
    hour = (day * 7 + 12) % 24; i = files[day, hour]; e = end[i.filename]
    b = get(e - TAIL, e - 1)
    if b[-4:] != b"PAR1": return dict(day=day, hour=hour, error="no footer")
    n = struct.unpack("<I", b[-8:-4])[0] + 8
    if n > TAIL: b = get(e - n, e - TAIL - 1) + b
    md = pq.read_metadata(io.BytesIO(b"PAR1" + b[-n:]))
    return dict(day=day, hour=hour, rows=md.num_rows, states=states(md))
days = sorted({d for d, _ in files})
with ThreadPoolExecutor(6) as p: out = list(p.map(one, days))
summary = {}
for r in out: k = str(r.get("states", r.get("error"))); summary[k] = summary.get(k, 0) + 1
rep = dict(method="min/max of state_public in Parquet footers, one hour per day", days=len(days), rows_covered=sum(r.get("rows", 0) for r in out), requested_mb=round(used/1e6, 2), summary=summary, sampled=out)
open(sys.argv[1], "w", encoding="utf-8").write(json.dumps(rep, indent=1) + "\n")
print(json.dumps({k: v for k, v in rep.items() if k != "sampled"}, indent=1)); print([r for r in out if r.get("states") != ["Unknown"]][:20])
