# partie2_compression_maint_par.py
import json, pickle, time, os
from pathlib import Path
from collections import defaultdict
from multiprocessing import Pool
import math, copy

OUT = Path("ir_tp_part2")
OUT.mkdir(exist_ok=True)

# load preproc corpus created in partie1 (or create sample if missing)
corpus_path = Path("ir_tp_part1/corpus.json")
preproc_path = Path("ir_tp_part1/preproc.json")
if preproc_path.exists():
    with open(preproc_path, "r", encoding="utf-8") as f:
        preproc = json.load(f)
else:
    # fallback: small sample
    preproc = {i: ["sample","text","doc"] for i in range(20)}

# Build plain inverted index (term -> sorted list of docIDs)
def build_inverted_index(corpus_tokens):
    inv = defaultdict(set)
    for doc_id_str, tokens in corpus_tokens.items():
        doc_id = int(doc_id_str)
        for t in tokens:
            inv[t].add(doc_id)
    return {t: sorted(list(s)) for t,s in inv.items()}

inv = build_inverted_index(preproc)

# === Compression : gap + variable-byte ===
def vb_encode_number(n):
    parts = []
    while True:
        parts.insert(0, n % 128)
        if n < 128:
            break
        n = n // 128
    parts[-1] += 128
    return bytes(parts)

def vb_encode_list(nums):
    out = bytearray()
    for n in nums:
        out.extend(vb_encode_number(n))
    return bytes(out)

def compress_index(inv_index):
    comp = {}
    for term, postings in inv_index.items():
        gaps = []
        prev = 0
        for p in postings:
            gaps.append(p - prev)
            prev = p
        comp[term] = vb_encode_list(gaps)
    return comp

def vb_decode_stream(b):
    nums = []
    n = 0
    for byte in b:
        if byte >= 128:
            n = n*128 + (byte-128)
            nums.append(n)
            n = 0
        else:
            n = n*128 + byte
    return nums

def decompress_postings(encoded):
    gaps = vb_decode_stream(encoded)
    postings = []
    prev = 0
    for g in gaps:
        prev += g
        postings.append(prev)
    return postings

# Save plain and compressed representations, measure sizes
with open(OUT/"inv_plain.pkl","wb") as f:
    pickle.dump(inv, f)
plain_size = os.path.getsize(OUT/"inv_plain.pkl")

# compressed to one binary file (simple format)
comp = compress_index(inv)
with open(OUT/"inv_compressed.bin","wb") as f:
    for term, enc in comp.items():
        term_b = term.encode("utf-8")
        f.write(len(term_b).to_bytes(2,"big"))
        f.write(term_b)
        f.write(len(enc).to_bytes(4,"big"))
        f.write(enc)
comp_size = os.path.getsize(OUT/"inv_compressed.bin")

# === Maintenance ===
# Naive (copy on write)
def add_document(index, doc_id, tokens):
    idx = copy.deepcopy(index)
    for t in tokens:
        lst = idx.get(t)
        if lst is None:
            idx[t] = [doc_id]
        else:
            if doc_id not in lst:
                lst.append(doc_id)
                lst.sort()
    return idx

def delete_document(index, doc_id):
    idx = copy.deepcopy(index)
    to_remove = []
    for t, postings in idx.items():
        if doc_id in postings:
            postings.remove(doc_id)
        if len(postings)==0:
            to_remove.append(t)
    for t in to_remove:
        del idx[t]
    return idx

# Buffered maintenance (pratique réelle) : keep small 'delta' in memory
class BufferedIndex:
    def __init__(self, base_index):
        self.base = {k: list(v) for k,v in base_index.items()}
        self.delta_add = defaultdict(list)  # term -> list of docIDs to add
        self.delta_del = set()              # docIDs deleted
    def add(self, doc_id, tokens):
        for t in tokens:
            if doc_id not in self.delta_add[t] and doc_id not in self.base.get(t,[]):
                self.delta_add[t].append(doc_id)
    def delete(self, doc_id):
        self.delta_del.add(doc_id)
    def merge(self):
        # apply delta_add and delta_del to base
        for t, adds in self.delta_add.items():
            lst = set(self.base.get(t,[]))
            for d in adds:
                if d not in self.delta_del:
                    lst.add(d)
            if lst:
                self.base[t] = sorted(lst)
            elif t in self.base:
                del self.base[t]
        # remove deleted docs
        for t in list(self.base.keys()):
            self.base[t] = [d for d in self.base[t] if d not in self.delta_del]
            if not self.base[t]:
                del self.base[t]
        # clear deltas
        self.delta_add.clear()
        self.delta_del.clear()

# measure naive add/delete times
import time
new_tokens = ["recherche","elasticsearch","tp"]
N=50
t_add = []
t_del = []
for i in range(N):
    start = time.perf_counter()
    idx2 = add_document(inv, 1000+i, new_tokens)
    t_add.append(time.perf_counter()-start)
    start = time.perf_counter()
    idx3 = delete_document(idx2, 1000+i)
    t_del.append(time.perf_counter()-start)

avg_add_ms = (sum(t_add)/len(t_add))*1000
avg_del_ms = (sum(t_del)/len(t_del))*1000

# measure buffered maintenance (cheap)
buf = BufferedIndex(inv)
start = time.perf_counter()
for i in range(50):
    buf.add(2000+i, new_tokens)
buf.merge()
buf_time = (time.perf_counter()-start)

# === Parallélisation ===
# split docs into chunks and build partial indexes in parallel
doc_items = [(int(k), v) for k,v in preproc.items()]

def partial_build(chunk):
    p = defaultdict(set)
    for doc_id, tokens in chunk:
        for t in tokens:
            p[t].add(doc_id)
    return {t: sorted(list(s)) for t,s in p.items()}

def merge_all(partials):
    merged = defaultdict(set)
    for part in partials:
        for t, postings in part.items():
            merged[t].update(postings)
    return {t: sorted(list(s)) for t,s in merged.items()}

# serial time
start = time.perf_counter()
serial = build_inverted_index(preproc)
time_serial = time.perf_counter()-start

# parallel function
from multiprocessing import cpu_count, Pool
def time_parallel(workers):
    chunks = [[] for _ in range(workers)]
    for i, item in enumerate(doc_items):
        chunks[i % workers].append(item)
    start = time.perf_counter()
    with Pool(processes=workers) as p:
        partials = p.map(partial_build, chunks)
    merged = merge_all(partials)
    elapsed = time.perf_counter()-start
    return elapsed, merged

# test 2 and 4 workers (if env supports)
parallel_results = {}
for w in [2,4]:
    try:
        t, m = time_parallel(w)
        parallel_results[w] = {"time":t, "index":m}
    except Exception as e:
        parallel_results[w] = {"error": str(e)}

# save metrics
metrics = {
    "plain_size_bytes": plain_size,
    "compressed_size_bytes": comp_size,
    "avg_add_ms_naive": avg_add_ms,
    "avg_del_ms_naive": avg_del_ms,
    "buffer_merge_time_s": buf_time,
    "time_serial_s": time_serial,
    "time_parallel_2_s": parallel_results.get(2,{}).get("time"),
    "time_parallel_4_s": parallel_results.get(4,{}).get("time")
}

with open(OUT/"metrics.json","w",encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

print("Metrics saved to", OUT/"metrics.json")
print(metrics)
