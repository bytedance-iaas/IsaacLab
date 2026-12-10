"""Copy nvcr.io/nvidia/isaac-lab:3.0.0 into the Volcengine registry with its largest layer split up.

The pipeline's push step cannot handle a layer above 8 GiB, and the official image keeps all of /isaac-sim in
one 9.8 GiB layer. This script works on the registry blobs directly, so it needs about 30 GB of disk and no
container runtime; only the Python standard library is used.

    python docker/relayer_base_image.py prep   # download, split, verify, write the new config and manifest
    python docker/relayer_base_image.py push   # upload; credentials are read from ~/.docker/config.json

prep downloads every blob (anonymous pull), splits each layer above LIMIT into PARTS consecutive layers with the
member order kept, and checks that every member (attributes and content hash) is unchanged. All other layers and
the image config are kept as they are. The working directory is RELAYER_DIR (default /workspace/relayer).
"""
import base64, gzip, hashlib, json, os, re, sys, tarfile, time, urllib.error, urllib.parse, urllib.request

SRC_REG, SRC_REPO, SRC_TAG = "nvcr.io", "nvidia/isaac-lab", "3.0.0"
DST_REG, DST_REPO, DST_TAG = "iaas-us-cn-beijing.cr.volces.com", "physicalai/isaac-lab-base", "3.0.0"
W = os.environ.get("RELAYER_DIR", "/workspace/relayer")
B = W + "/blobs"
LIMIT = 6 * 2**30
PARTS = 8
ACCEPT = ("application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json,"
          "application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


opener = urllib.request.build_opener(NoRedirect)


def req(url, method="GET", headers=None, data=None, timeout=120):
    r = urllib.request.Request(url, method=method, headers=headers or {}, data=data)
    try:
        return opener.open(r, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308):
            return e
        raise


# ---------- source (anonymous) ----------
_src_tok, _src_t = None, 0


def src_h():
    global _src_tok, _src_t
    if _src_tok is None or time.time() - _src_t > 120:
        _src_t = time.time()
        _src_tok = json.load(urllib.request.urlopen(
            f"https://{SRC_REG}/proxy_auth?scope=repository:{SRC_REPO}:pull", timeout=30))["token"]
    return {"Authorization": "Bearer " + _src_tok, "Accept": ACCEPT}


def src_manifest():
    m = json.load(req(f"https://{SRC_REG}/v2/{SRC_REPO}/manifests/{SRC_TAG}", headers=src_h()))
    if "manifests" in m:
        d = [x for x in m["manifests"] if x.get("platform", {}).get("architecture") == "amd64"][0]["digest"]
        m = json.load(req(f"https://{SRC_REG}/v2/{SRC_REPO}/manifests/{d}", headers=src_h()))
    return m


def blob_ok(digest, size):
    p = f"{B}/{digest[7:]}"
    return os.path.exists(p) and os.path.getsize(p) == size


CHUNK = 256 << 20


def fetch_ranged(digest, size, p, conns=8):
    """Parallel ranged download into chunk files (resumable), then concatenate and verify."""
    import concurrent.futures as cf
    n = (size + CHUNK - 1) // CHUNK

    def one(i):
        cp = f"{p}.c{i}"
        want = min(CHUNK, size - i * CHUNK)
        if os.path.exists(cp) and os.path.getsize(cp) == want:
            return
        for attempt in range(10):
            try:
                r = req(f"https://{SRC_REG}/v2/{SRC_REPO}/blobs/{digest}", headers=src_h())
                url = r.headers["Location"]
                rng = f"bytes={i * CHUNK}-{i * CHUNK + want - 1}"
                rr = urllib.request.urlopen(urllib.request.Request(url, headers={"Range": rng}), timeout=120)
                with open(cp + ".tmp", "wb") as f:
                    while True:
                        c = rr.read(4 << 20)
                        if not c:
                            break
                        f.write(c)
                if os.path.getsize(cp + ".tmp") != want:
                    raise RuntimeError("short chunk")
                os.rename(cp + ".tmp", cp)
                return
            except Exception as e:
                log("retry chunk", digest[:19], i, attempt, e)
                time.sleep(5)
        raise SystemExit(f"chunk failed {digest} {i}")

    done = 0
    with cf.ThreadPoolExecutor(conns) as ex:
        for _ in ex.map(one, range(n)):
            done += 1
            if done % 8 == 0:
                log("chunks", digest[:19], done, "/", n)
    h = hashlib.sha256()
    with open(p + ".part", "wb") as f:
        for i in range(n):
            with open(f"{p}.c{i}", "rb") as c:
                while True:
                    b = c.read(8 << 20)
                    if not b:
                        break
                    h.update(b)
                    f.write(b)
    if "sha256:" + h.hexdigest() != digest:
        raise SystemExit("digest mismatch " + digest)
    for i in range(n):
        os.remove(f"{p}.c{i}")
    os.rename(p + ".part", p)
    return p


def fetch_blob(digest, size):
    p = f"{B}/{digest[7:]}"
    if blob_ok(digest, size):
        return p
    if size > CHUNK:
        return fetch_ranged(digest, size, p)
    for attempt in range(6):
        try:
            r = req(f"https://{SRC_REG}/v2/{SRC_REPO}/blobs/{digest}", headers=src_h())
            if getattr(r, "code", 200) in (301, 302, 303, 307, 308):
                r = urllib.request.urlopen(r.headers["Location"], timeout=300)
            h = hashlib.sha256()
            with open(p + ".part", "wb") as f:
                while True:
                    c = r.read(8 << 20)
                    if not c:
                        break
                    h.update(c)
                    f.write(c)
            if "sha256:" + h.hexdigest() != digest:
                raise RuntimeError("digest mismatch")
            os.rename(p + ".part", p)
            return p
        except Exception as e:
            log("retry", digest[:19], attempt, e)
            time.sleep(10)
    raise SystemExit("download failed " + digest)


# ---------- split ----------
FIELD_PAX = {"path", "linkpath", "size", "uid", "gid", "uname", "gname", "mtime", "atime", "ctime"}


def member_key(m):
    # mode & 0o7777: the source tars carry file-type bits in the mode field, tarfile writes permission bits only;
    # pax keys that only restate header fields are compared through those fields.
    pax = {k: v for k, v in m.pax_headers.items() if k not in FIELD_PAX}
    return (m.name, m.type, m.size, m.mode & 0o7777, m.uid, m.gid, m.uname, m.gname, int(m.mtime), m.linkname,
            m.devmajor, m.devminor, json.dumps(pax, sort_keys=True))


def scan(path):
    recs = []
    with tarfile.open(path, "r|gz") as t:
        for m in t:
            h = None
            if m.isreg():
                f = t.extractfile(m)
                hh = hashlib.sha256()
                while True:
                    c = f.read(8 << 20)
                    if not c:
                        break
                    hh.update(c)
                h = hh.hexdigest()
            recs.append((member_key(m), h))
    return recs


class HashW:
    def __init__(self, f):
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def write(self, b):
        self.h.update(b)
        self.n += len(b)
        return self.f.write(b)

    def flush(self):
        self.f.flush()

    def close(self):
        pass


def split(path, recs, tag):
    sizes = [r[0][2] if r[0][1] in (tarfile.REGTYPE, tarfile.AREGTYPE) else 0 for r in recs]
    total = sum(sizes)
    cut, acc, k = [], 0, 1
    for i, s in enumerate(sizes):  # part index per member
        if acc >= total * k / PARTS and k < PARTS:
            k += 1
        cut.append(k - 1)
        acc += s
    # hard links must stay with their target
    where = {}
    for i, (key, _) in enumerate(recs):
        where.setdefault(key[0], cut[i])
        if key[1] == tarfile.LNKTYPE and where.get(key[9], -1) != cut[i]:
            raise SystemExit(f"hard link across parts: {key[0]} -> {key[9]}")
    parts = []
    with tarfile.open(path, "r|gz") as src:
        cur, out = -1, None
        for i, m in enumerate(src):
            if cut[i] != cur:
                if out:
                    parts.append(close_part(*out))
                cur = cut[i]
                raw = open(f"{W}/{tag}.p{cur}.tgz", "wb")
                cw = HashW(raw)
                gz = gzip.GzipFile(fileobj=cw, mode="wb", compresslevel=4, mtime=0)
                uw = HashW(gz)
                t = tarfile.open(fileobj=uw, mode="w|", format=tarfile.PAX_FORMAT)
                out = (t, uw, gz, cw, raw, f"{W}/{tag}.p{cur}.tgz")
            t = out[0]
            t.addfile(m, src.extractfile(m) if m.isreg() else None)
        parts.append(close_part(*out))
    return parts


def close_part(t, uw, gz, cw, raw, p):
    t.close()
    gz.close()
    raw.close()
    d = "sha256:" + cw.h.hexdigest()
    os.rename(p, f"{B}/{d[7:]}")
    log("part", d[:19], "%.2f GiB gz, %.2f GiB raw" % (cw.n / 2**30, uw.n / 2**30))
    return {"digest": d, "size": cw.n, "diff_id": "sha256:" + uw.h.hexdigest()}


def prep():
    os.makedirs(B, exist_ok=True)
    m = src_manifest()
    cfg_raw = fetch_blob(m["config"]["digest"], m["config"]["size"])
    cfg = json.load(open(cfg_raw))
    for i, l in enumerate(m["layers"]):
        fetch_blob(l["digest"], l["size"])
        log("have", i, l["digest"][:19], "%.2f GiB" % (l["size"] / 2**30))
    new_layers, new_diff, new_hist = [], [], []
    hist = cfg["history"]
    nonempty = [j for j, h in enumerate(hist) if not h.get("empty_layer")]
    assert len(nonempty) == len(m["layers"]) == len(cfg["rootfs"]["diff_ids"])
    split_at = {}
    for i, l in enumerate(m["layers"]):
        if l["size"] <= LIMIT:
            new_layers.append(l)
            new_diff.append(cfg["rootfs"]["diff_ids"][i])
            continue
        p = f"{B}/{l['digest'][7:]}"
        log("scan", i)
        recs = scan(p)
        log("split", i, len(recs), "members")
        pj = f"{W}/L{i}.parts.json"
        if os.path.exists(pj) and all(os.path.exists(f"{B}/{q['digest'][7:]}") for q in json.load(open(pj))):
            parts = json.load(open(pj))
            log("reuse parts", i)
        else:
            parts = split(p, recs, f"L{i}")
            json.dump(parts, open(pj, "w"))
        log("verify", i)
        got = []
        for q in parts:
            got += scan(f"{B}/{q['digest'][7:]}")
        if got != recs:
            bad = next(j for j in range(min(len(got), len(recs))) if got[j] != recs[j]) if len(got) == len(recs) else "count"
            raise SystemExit(f"verify failed at {bad}: {recs[bad] if bad != 'count' else (len(got), len(recs))}")
        log("verified", len(got), "members")
        for q in parts:
            new_layers.append({"mediaType": l["mediaType"], "digest": q["digest"], "size": q["size"]})
            new_diff.append(q["diff_id"])
        split_at[nonempty[i]] = len(parts)
    for j, h in enumerate(hist):
        if j in split_at:
            for k in range(split_at[j]):
                h2 = dict(h)
                h2["comment"] = f"re-layered part {k + 1}/{split_at[j]}"
                new_hist.append(h2)
        else:
            new_hist.append(h)
    cfg["rootfs"]["diff_ids"] = new_diff
    cfg["history"] = new_hist
    cb = json.dumps(cfg, separators=(",", ":")).encode()
    cd = "sha256:" + hashlib.sha256(cb).hexdigest()
    open(f"{B}/{cd[7:]}", "wb").write(cb)
    man = {k: v for k, v in m.items() if k not in ("layers", "config")}
    man["config"] = dict(m["config"], digest=cd, size=len(cb))
    man["layers"] = new_layers
    json.dump(man, open(f"{W}/manifest.json", "w"), indent=1)
    log("PREP_DONE", len(new_layers), "layers, largest %.2f GiB" % (max(l["size"] for l in new_layers) / 2**30))


# ---------- destination ----------
_dst_tok = None


def dst_h(extra=None):
    global _dst_tok
    if _dst_tok is None:
        auth = json.load(open(os.path.expanduser("~/.docker/config.json")))["auths"][DST_REG]["auth"]
        try:
            req(f"https://{DST_REG}/v2/")
            _dst_tok = ("Basic", auth)
        except urllib.error.HTTPError as e:
            wa = e.headers.get("WWW-Authenticate", "")
            if wa.lower().startswith("basic"):
                _dst_tok = ("Basic", auth)
            else:
                p = dict(re.findall(r'(\w+)="([^"]*)"', wa))
                q = urllib.parse.urlencode({"service": p.get("service", ""),
                                            "scope": f"repository:{DST_REPO}:pull,push"})
                r = json.load(req(p["realm"] + "?" + q, headers={"Authorization": "Basic " + auth}))
                _dst_tok = ("Bearer", r.get("token") or r["access_token"])
    h = {"Authorization": f"{_dst_tok[0]} {_dst_tok[1]}"}
    h.update(extra or {})
    return h


def push_blob(d, size):
    base = f"https://{DST_REG}/v2/{DST_REPO}"
    try:
        req(base + f"/blobs/{d}", "HEAD", dst_h())
        return "exists"
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    for attempt in range(5):
        try:
            r = req(base + "/blobs/uploads/", "POST", dst_h({"Content-Length": "0"}), data=b"")
            loc = urllib.parse.urljoin(base + "/", r.headers["Location"])
            loc += ("&" if "?" in loc else "?") + "digest=" + urllib.parse.quote(d)
            with open(f"{B}/{d[7:]}", "rb") as f:
                req(loc, "PUT", dst_h({"Content-Length": str(size), "Content-Type": "application/octet-stream"}),
                    data=f, timeout=3600)
            return "pushed"
        except Exception as e:
            log("retry push", d[:19], attempt, e)
            global _dst_tok
            _dst_tok = None
            time.sleep(10)
    raise SystemExit("push failed " + d)


def push():
    man = json.load(open(f"{W}/manifest.json"))
    for l in man["layers"] + [man["config"]]:
        log(push_blob(l["digest"], l["size"]), l["digest"][:19], "%.2f GiB" % (l["size"] / 2**30))
    body = json.dumps(man).encode()
    req(f"https://{DST_REG}/v2/{DST_REPO}/manifests/{DST_TAG}", "PUT",
        dst_h({"Content-Type": man["mediaType"]}), data=body)
    log("PUSH_DONE", "sha256:" + hashlib.sha256(body).hexdigest())


if __name__ == "__main__":
    {"prep": prep, "push": push}[sys.argv[1]]()
