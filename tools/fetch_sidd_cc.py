"""Download a subset of SIDD-CC RAW (Hugging Face MhdMohammadi/SIDD-CC, a re-release of SIDD, Abdelhamed, Lin & Brown,
CVPR 2018, linked from the official SIDD page; licence: SIDD terms of use, MIT per the official page).
Purpose (paper 2, author approved 4 Dec 2026): measure the true sensor noise against a clean reference (mean of ~150 frames)
to tighten the noise limit of near-lossless RAW coding. Not a detection dataset.

Subset: one noisy/clean pair (+ metadata) per training instance, the lowest image index (rule, not choice), plus the READMEs and
scene list. Every file is checked against the SHA-256 published by the Hub (LFS oid); resumable (HTTP Range); one file at a time.

    nice -n 10 python3 tools/fetch_sidd_cc.py /media/PortableHDD/06_Datasets/SIDD_CC_raw_subset
"""
import collections, hashlib, json, os, sys, time, urllib.request

REPO = "MhdMohammadi/SIDD-CC"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main?recursive=true"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
UA = {"User-Agent": "research-download/1.0"}


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def fetch(path, size, oid, out):
    dst = os.path.join(out, path); os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst) == size and (oid is None or sha256(dst) == oid):
        return "ok-existing"
    part = dst + ".part"
    for attempt in range(8):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > size:
            os.remove(part); have = 0
        try:
            req = urllib.request.Request(URL + path, headers=dict(UA, **({"Range": f"bytes={have}-"} if have else {})))
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:                       # server ignored Range: start over
                    f.truncate(0)
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            if os.path.getsize(part) == size:
                break
        except Exception as e:                                       # network error: back off and resume
            log("retry", path, attempt, repr(e)[:120]); time.sleep(min(300, 15 * 2 ** attempt))
    if os.path.getsize(part) != size:
        raise RuntimeError(f"size mismatch {path}")
    if oid and sha256(part) != oid:
        os.remove(part); raise RuntimeError(f"sha256 mismatch {path}")
    os.replace(part, dst)
    return "downloaded"


def main(out):
    os.makedirs(out, exist_ok=True)
    tree = json.load(urllib.request.urlopen(urllib.request.Request(API, headers=UA), timeout=60))
    files = [x for x in tree if x["type"] == "file"]
    by_inst = collections.defaultdict(list)
    for x in files:
        if x["path"].startswith("Raw/train/Data/"):
            by_inst[x["path"].split("/")[3]].append(x)
    pick = [x for x in files if x["path"] in ("README.md", "Raw/README.md", "Raw/train/Scene_Instances.txt")]
    for inst, xs in sorted(by_inst.items()):
        idx = min(x["path"].rsplit("_", 1)[1] for x in xs)
        pick += [x for x in xs if x["path"].endswith("_" + idx)]
    total = sum(x["size"] for x in pick)
    log(f"{len(by_inst)} instances, {len(pick)} files, {total / 1e9:.2f} GB -> {out}")
    json.dump([dict(path=x["path"], size=x["size"], sha256=(x.get("lfs") or {}).get("oid")) for x in pick],
              open(os.path.join(out, "MANIFEST.json"), "w"), indent=1)
    done = 0
    for i, x in enumerate(pick):
        st = fetch(x["path"], x["size"], (x.get("lfs") or {}).get("oid"), out); done += x["size"]
        log(f"[{i + 1}/{len(pick)}] {st} {x['path']} ({done / 1e9:.2f}/{total / 1e9:.2f} GB)")
    open(os.path.join(out, "DONE"), "w").write(time.strftime("%F %T") + " all files sha256-verified\n")
    log("done, all verified")


if __name__ == "__main__":
    main(sys.argv[1])
