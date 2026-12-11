"""Re-render the dashboard from the payload inside the current build (python -m hsa.rerender).

For a template edit. export.run() rebuilds the master sheet, the cell-type counts and every table
before it writes the page, so using it to ship a design change also ships whatever the data did
since the last build. This reads the payload out of the published index.html, pours it into the
current template, and encrypts the result: the numbers are byte-identical, only the page changes.

`--refresh headline review` recomputes just those parts from the current tables (both are read-only
counts) and leaves the rest of the payload as it was built. That is for a fix to how something is
counted, where a full export would also rewrite the master sheet.

It never writes a plaintext page. Without .dashboard_password it stops.
"""
import base64
import json
import re

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from .config import ROOT
from .export import DASH, page_html
from .protect import PASSWORD_FILE, protect

BLOB = re.compile(r'\{"salt":\s*"[^"]+",\s*"iv":\s*"[^"]+",\s*"ct":\s*"[^"]+",\s*"iter":\s*\d+\}')
DATA = re.compile(r'(<script type="application/json" id="hsa-data">)(.*?)(</script>)', re.S)


def decrypt(html: str, password: str) -> str:
    m = BLOB.search(html)
    if not m:
        raise SystemExit("index.html holds no encrypted payload; refusing to guess")
    p = json.loads(m.group(0))
    key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=base64.b64decode(p["salt"]),
                     iterations=p["iter"]).derive(password.encode())
    return AESGCM(key).decrypt(base64.b64decode(p["iv"]), base64.b64decode(p["ct"]), None).decode()


def run(refresh=()) -> None:
    if not PASSWORD_FILE.exists():
        raise SystemExit("no .dashboard_password: a re-render would have to write a plaintext page")
    pw = PASSWORD_FILE.read_text().strip()
    page = DASH / "index.html"
    old = decrypt(page.read_text(), pw)
    payload = DATA.search(old).group(2)
    data = json.loads(payload.replace("<\\/", "</"))          # it must still be the data, whole
    if refresh:
        from . import export
        fresh = {"headline": export.headline, "review": export.review_summary}
        for k in refresh:
            if k not in fresh:
                raise SystemExit(f"cannot refresh {k!r}; choose from {sorted(fresh)}")
            new = fresh[k]()
            if not new:
                raise SystemExit(f"{k} came back empty; nothing written")
            data[k] = new
        payload = json.dumps(data, default=str).replace("</", "<\\/")
    full, favicon, login_logo = page_html(payload)
    locked = protect(full, favicon, login_logo)
    if not locked or "AES-GCM" not in locked or payload[:200] in locked:
        raise SystemExit("the page did not encrypt; nothing written")
    assert DATA.search(decrypt(locked, pw)).group(2) == payload, "round trip changed the payload"
    page.write_text(locked)
    what = f"refreshed: {', '.join(refresh)}" if refresh else "unchanged"
    print(f"re-rendered {page} from its own payload ({len(payload):,} bytes of data, {what})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", nargs="*", default=[], help="headline and/or review")
    run(tuple(ap.parse_args().refresh))
