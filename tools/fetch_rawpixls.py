"""Development sample of real sensor RAW for paper 2: CC0 files from raw.pixls.us (one file per camera model).

Selection (fixed, seed 0): CC0 licence only; one file per (maker, model); full-resolution modes only (no sRAW / mRAW / small /
medium); no Fujifilm (mostly X-Trans), Sigma (Foveon) or monochrome bodies; files <= 40 MB; at most PER_MAKER per maker, N in all.
Every file is checked against the sha256 the site publishes. A manifest (maker, model, mode, licence, sha256, file) is written.
Uses only the standard library.

    python3 -I tools/fetch_rawpixls.py --out /media/PortableHDD/06_Datasets/rawpixls_cc0_sample --n 150
    (3 Dec run: --n 10000 --per-maker 10000 --max-gb 9.5, i.e. as many camera models as fit in 9.5 GB)
"""
import argparse, hashlib, html, json, os, random, re, time, urllib.parse, urllib.request

INDEX = "https://raw.pixls.us/json/getrepository.php?set=all"
SKIP_MAKERS = {"fujifilm", "sigma"}
SKIP_MODE = re.compile(r"\b(s ?raw|m ?raw|small|medium|monochrom)", re.I)
SKIP_MODEL = re.compile(r"monochrom", re.I)


def get(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "research-raw-sample/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--per-maker", type=int, default=15); ap.add_argument("--max-mb", type=float, default=40)
    ap.add_argument("--max-gb", type=float, default=None, help="stop adding files once the sample reaches this size")
    g = ap.parse_args()
    os.makedirs(g.out, exist_ok=True)
    rows = json.loads(get(INDEX))["data"]
    cand, seen = [], set()
    for maker, model, mode, mp, _, lic, date, fcell, _ in rows:
        if "zero" not in lic or maker.lower() in SKIP_MAKERS or SKIP_MODE.search(mode or "") or SKIP_MODEL.search(model):
            continue
        m = re.search(r"href='([^']+)'", fcell); sha = re.search(r"sha256 Checksum'>([0-9a-f]{64})", fcell)
        mb = re.search(r"\(([\d.]+)MB\)", fcell)
        if not (m and sha and mb) or float(mb.group(1)) > g.max_mb:
            continue
        key = (maker.lower(), model.lower())
        if key in seen:
            continue
        seen.add(key)
        cand.append(dict(maker=maker, model=model, mode=mode, mp=mp, date=date, url=html.unescape(m.group(1)).replace("\\/", "/"),
                         sha256=sha.group(1), mb=float(mb.group(1)), licence="CC0 1.0"))
    rnd = random.Random(0); rnd.shuffle(cand)
    fname = lambda c: re.sub(r"[^\w.\-]+", "_", os.path.basename(urllib.parse.unquote(c["url"])))
    cand.sort(key=lambda c: not os.path.exists(os.path.join(g.out, fname(c))))   # files already here first (stable)
    pick, per, tot = [], {}, 0.0
    for c in cand:
        k = c["maker"].lower()
        if g.max_gb is not None and tot + c["mb"] > g.max_gb * 1024:
            continue
        if per.get(k, 0) < g.per_maker and len(pick) < g.n:
            pick.append(c); per[k] = per.get(k, 0) + 1; tot += c["mb"]
    print(f"{len(cand)} candidates, {len(pick)} picked, {sum(c['mb'] for c in pick):.0f} MB", flush=True)
    man = []
    for i, c in enumerate(pick):
        name = os.path.basename(urllib.parse.unquote(c["url"]))
        dst = os.path.join(g.out, re.sub(r"[^\w.\-]+", "_", name))
        if not (os.path.exists(dst) and hashlib.sha256(open(dst, "rb").read()).hexdigest() == c["sha256"]):
            url = urllib.parse.quote(c["url"], safe=":/")
            for attempt in range(3):
                try:
                    data = get(url, timeout=300)
                    if hashlib.sha256(data).hexdigest() == c["sha256"]:
                        open(dst, "wb").write(data); break
                    print("sha256 mismatch", name, flush=True)
                except Exception as e:
                    print("retry", name, e, flush=True); time.sleep(10)
            else:
                print("FAILED", name, flush=True); continue
        c["file"] = os.path.basename(dst); man.append(c)
        print(f"{i + 1}/{len(pick)} {c['maker']} {c['model']} {c['mb']} MB", flush=True)
    json.dump(man, open(os.path.join(g.out, "MANIFEST.json"), "w"), indent=1)
    print(f"done: {len(man)} files verified", flush=True)


if __name__ == "__main__":
    main()
