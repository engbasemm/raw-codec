"""Read a zip on Google Drive (public link) without downloading it: HTTP Range requests behind a seekable file object, so
zipfile reads only the central directory and the members asked for. Used for a subset of NOD (Morawski et al., BMVC 2021).

    python3 -I tools/remote_zip.py list <drive_file_id> > list.tsv
    python3 -I tools/remote_zip.py get <drive_file_id> <out_dir> <names.txt>     # resumable: existing, CRC-verified files are kept
"""
import io, os, re, sys, time, urllib.request, zipfile, zlib


def resolve(fid):
    page = urllib.request.urlopen(f"https://drive.google.com/uc?export=download&id={fid}", timeout=60).read().decode("utf-8", "ignore")
    act = re.search(r'action="([^"]+)"', page).group(1); uuid = re.search(r'name="uuid" value="([^"]*)"', page).group(1)
    return f"{act}?id={fid}&export=download&confirm=t&uuid={uuid}"


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        r = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60)
        self.size = int(r.headers["Content-Range"].split("/")[1])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off); return self.pos

    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0: return b""
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
                b = urllib.request.urlopen(req, timeout=120).read()
                if len(b) == n: break
            except Exception as e:
                print("retry", attempt, repr(e)[:100], file=sys.stderr); time.sleep(min(300, 10 * 2 ** attempt))
        else:
            raise IOError("range read failed")
        self.pos += n; return b

    def readinto(self, buf):
        b = self.read(len(buf)); buf[:len(b)] = b; return len(b)


def main():
    cmd, fid = sys.argv[1], sys.argv[2]
    z = zipfile.ZipFile(io.BufferedReader(RangeFile(resolve(fid)), buffer_size=8 << 20))
    if cmd == "list":
        for i in z.infolist():
            print(f"{i.filename}\t{i.file_size}\t{i.compress_size}\t{i.compress_type}")
        return
    out, names = sys.argv[3], [l.strip() for l in open(sys.argv[4]) if l.strip()]
    tot = sum(z.getinfo(n).file_size for n in names); done = 0
    for k, n in enumerate(names):
        i = z.getinfo(n); dst = os.path.join(out, n); os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst) and os.path.getsize(dst) == i.file_size and zlib.crc32(open(dst, "rb").read()) == i.CRC:
            done += i.file_size; continue
        with z.open(i) as src, open(dst + ".part", "wb") as f:      # zipfile checks the CRC at the end of the member
            while True:
                b = src.read(8 << 20)
                if not b: break
                f.write(b)
        os.replace(dst + ".part", dst); done += i.file_size
        print(time.strftime("%F %T"), f"[{k + 1}/{len(names)}] {n} ({done / 1e9:.2f}/{tot / 1e9:.2f} GB)", flush=True)
    open(os.path.join(out, "DONE"), "w").write(time.strftime("%F %T") + f" {len(names)} files, CRC-verified\n")


if __name__ == "__main__":
    main()
