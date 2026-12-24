"""Read the actual state_public values for a few hours whose footer shows Standby. Cap 4 MB."""
import io, json, struct, threading, urllib.request, zipfile, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
from tempra import asi
used=0; lock=threading.Lock()
def get(a,b):
    global used
    for k in range(6):
        with lock:
            used+=b-a+1
            if used>4_000_000: raise SystemExit("cap")
        try:
            with urllib.request.urlopen(urllib.request.Request(asi.URL,headers={"Range":f"bytes={a}-{b}"}),timeout=30) as r:
                assert r.status==206; return r.read()
        except (OSError,AssertionError): time.sleep(1+k)
    raise RuntimeError
rem=asi.RangeFile(asi.URL); z=zipfile.ZipFile(io.BufferedReader(rem,1<<16)); used+=rem.downloaded
m=sorted(z.infolist(),key=lambda i:i.header_offset); end={a.filename:b.header_offset for a,b in zip(m,m[1:])}
class Sparse(io.RawIOBase):
    def __init__(s,start,size,tail): s.start,s.size,s.tail,s.p=start,size,tail,0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o+(0,s.p,s.size)[w]; return s.p
    def read(s,n=-1):
        e=s.size if n is None or n<0 else min(s.size,s.p+n); a=s.p; s.p=e; t=s.size-len(s.tail)
        return s.tail[a-t:e-t] if a>=t else get(s.start+a,s.start+e-1)
def one(day):
    r=next(x for x in S if x["day"]==day); n=f"asi_opensource_pod_hourly/day={day}/hour={r['hour']:02d}/part-000.parquet"; i=z.getinfo(n); e=end[n]
    f=pq.ParquetFile(Sparse(e-i.file_size,i.file_size,get(e-80000,e-1)))
    t=f.read(columns=["state_public"],use_threads=False)["state_public"].value_counts().to_pylist()
    return dict(day=day,hour=r["hour"],values={d["values"]:d["counts"] for d in t})
rep=json.load(open(sys.argv[1])); S=rep["sampled"]
with ThreadPoolExecutor(4) as p: rep["exact_values"]=list(p.map(one,[109,125,141,157,173,184]))
rep["exact_values_mb"]=round(used/1e6,2); open(sys.argv[1],"w",encoding="utf-8").write(json.dumps(rep,indent=1)+"\n"); print(rep["exact_values"],used/1e6)
