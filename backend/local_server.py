"""Run the Web Risk pilot on loopback with a local TLS certificate."""

import argparse
import os
from pathlib import Path
import ssl

from backend.webrisk_service import DailyQuota, LocalServer, WebRiskClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--api-key-file", type=Path)
    args = parser.parse_args()
    key = os.environ.get("SECUREX_WEBRISK_API_KEY", "").strip()
    if not key and args.api_key_file is not None:
        key = args.api_key_file.read_text(encoding="utf-8-sig").strip()
    token = (args.runtime / "client-token.txt").read_text(encoding="ascii").strip()
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    tls.load_cert_chain(args.runtime / "server.crt", args.runtime / "server.key")
    with LocalServer(("127.0.0.1", args.port), WebRiskClient(key), token,
                     quota=DailyQuota(args.runtime / "daily-usage.sqlite3")) as server:
        server.tls = tls
        print(f"SecureX local HTTPS backend listening on port {server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
