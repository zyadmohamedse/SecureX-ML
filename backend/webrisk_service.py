"""Authenticated, bounded URL reputation lookup for the local SecureX pilot."""

from collections import deque
from datetime import datetime, timedelta, timezone
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import socket
import sqlite3
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_BODY = 16384
MAX_RESPONSE = 65536
TIMEOUT = 5
DAILY_LIMIT = 50


class UpstreamUnavailable(Exception):
    """The provider did not supply a usable reputation verdict."""


class QuotaUnavailable(Exception):
    """The quota could not be checked or recorded."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def validate_url(value):
    if not isinstance(value, str) or not value or len(value) > 2048:
        raise ValueError("invalid_url")
    if "\\" in value or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError("invalid_url")
    try:
        parts = urlsplit(value)
        value.encode("utf-8")
        host = parts.hostname
        port = parts.port
        if parts.scheme not in {"http", "https"} or not host or parts.username is not None:
            raise ValueError("invalid_url")
        if port is not None and not 1 <= port <= 65535:
            raise ValueError("invalid_url")
        host = host.rstrip(".").lower()
        if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
            raise ValueError("private_destination")
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            address = None
        if address is not None and not address.is_global:
            raise ValueError("private_destination")
    except (ValueError, UnicodeError) as error:
        raise ValueError("invalid_url") from error
    return value


class WebRiskClient:
    def __init__(self, api_key=None, authorize=None):
        if authorize is None:
            if not api_key or not api_key.isascii() or any(char.isspace() for char in api_key):
                raise ValueError("A server-side Web Risk API key is required")
            self.authorize = lambda request: request.add_header("X-Goog-Api-Key", api_key)
        else:
            if api_key is not None:
                raise ValueError("Supply only one Web Risk credential")
            self.authorize = authorize
        self.http = build_opener(NoRedirect())

    def lookup(self, url):
        query = urlencode({"uri": url, "threatTypes": "SOCIAL_ENGINEERING"})
        request = Request("https://webrisk.googleapis.com/v1/uris:search?" + query)
        try:
            self.authorize(request)
            with self.http.open(request, timeout=TIMEOUT) as response:
                payload = response.read(MAX_RESPONSE + 1)
            if len(payload) > MAX_RESPONSE:
                raise UpstreamUnavailable()
            data = json.loads(payload)
        except (HTTPError, URLError, OSError, ValueError, UnicodeError) as error:
            raise UpstreamUnavailable() from error
        if data == {}:
            return {"status": "no_match", "threat_types": []}
        if isinstance(data, dict) and isinstance(data.get("threat"), dict):
            types = data["threat"].get("threatTypes")
            if isinstance(types, list) and "SOCIAL_ENGINEERING" in types:
                return {"status": "match", "threat_types": ["SOCIAL_ENGINEERING"]}
        raise UpstreamUnavailable()


class LookupBudget:
    """One process-wide budget for this single-client local pilot."""

    def __init__(self, per_minute=60, total=1000):
        self.per_minute = per_minute
        self.total = total
        self.times = deque()
        self.lock = threading.Lock()

    def acquire(self):
        with self.lock:
            now = time.monotonic()
            while self.times and now - self.times[0] >= 60:
                self.times.popleft()
            if self.total <= 0 or len(self.times) >= self.per_minute:
                return False
            self.total -= 1
            self.times.append(now)
            return True


class DailyQuota:
    """Persistent quota for one authenticated pilot user per runtime directory."""

    def __init__(self, path=":memory:", clock=None):
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS daily_usage (day TEXT PRIMARY KEY, used INTEGER)")

    def read(self, consume=False):
        with self.lock, self.db:
            today = self.clock().astimezone(timezone.utc).date()
            day = today.isoformat()
            if consume:
                changed = self.db.execute(
                    "INSERT INTO daily_usage VALUES (?, 1) ON CONFLICT(day) DO UPDATE "
                    "SET used = used + 1 WHERE used < ?", (day, DAILY_LIMIT)).rowcount
            count = self.db.execute("SELECT used FROM daily_usage WHERE day = ?", (day,)).fetchone()
            reset = datetime.combine(today + timedelta(days=1), datetime.min.time(), timezone.utc)
            return (not consume or bool(changed)), {
                "limit": DAILY_LIMIT, "remaining": DAILY_LIMIT - (count[0] if count else 0),
                "reset_at": int(reset.timestamp()),
            }

    def close(self):
        with self.lock:
            self.db.close()


def unique_object(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError("duplicate_field")
        data[key] = value
    return data


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, provider, token, budget=None, quota=None):
        if len(token) < 32 or not token.isascii() or any(char.isspace() for char in token):
            raise ValueError("A strong local client token is required")
        self.provider = provider
        self.token = ("Bearer " + token).encode("ascii")
        self.budget = budget if budget is not None else LookupBudget()
        self.slots = threading.BoundedSemaphore(8)
        self.tls = None
        super().__init__(address, LookupHandler)
        self.quota = quota or DailyQuota()

    def server_close(self):
        super().server_close()
        self.quota.close()

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(TIMEOUT)
        if self.tls is not None:
            try:
                connection = self.tls.wrap_socket(connection, server_side=True)
            except OSError:
                connection.close()
                raise
        return connection, address

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()

    def handle_error(self, request, client_address):
        # Request bodies, URLs, and authorization headers stay out of diagnostics.
        pass


class LookupHandler(BaseHTTPRequestHandler):
    server_version = "SecureXLocal"
    sys_version = ""

    def log_message(self, format, *args):
        pass

    def reply(self, status, body):
        length = self.headers.get("Content-Length", "")
        if (not getattr(self, "body_consumed", False) and length.isdigit()
                and len(length) <= 6 and int(length) <= MAX_BODY):
            try:
                self.rfile.read(int(length))
            except OSError:
                pass
            self.body_consumed = True
        encoded = json.dumps(body, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self):
        if self.path != "/v1/url-reputation/quota":
            self.reply(405, {"error": "method_not_allowed"})
        elif self.authorized():
            try:
                quota = self.server.quota.read()[1]
            except QuotaUnavailable:
                self.reply(503, {"status": "unavailable"})
            else:
                self.reply(200, {"quota": quota})

    def authorized(self):
        authorization = self.headers.get_all("Authorization") or []
        if len(authorization) == 1 and compare_digest(authorization[0].encode("utf-8"), self.server.token):
            return True
        self.reply(401, {"error": "unauthorized"})
        return False

    def do_POST(self):
        if self.path != "/v1/url-reputation":
            self.reply(404, {"error": "not_found"})
            return
        if not self.authorized():
            return
        sizes = self.headers.get_all("Content-Length") or []
        if (len(sizes) != 1 or len(sizes[0]) > 6 or not sizes[0].isdigit()
                or "Transfer-Encoding" in self.headers):
            self.reply(400, {"error": "invalid_body_length"})
            return
        size = int(sizes[0])
        if not 0 < size <= MAX_BODY:
            self.reply(413, {"error": "body_too_large"})
            return
        if self.headers.get_content_type() != "application/json":
            self.reply(415, {"error": "json_required"})
            return
        try:
            self.body_consumed = True
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError("incomplete_body")
            data = json.loads(body, object_pairs_hook=unique_object)
            if not isinstance(data, dict) or set(data) != {"url"}:
                raise ValueError("invalid_schema")
            url = validate_url(data["url"])
        except (ValueError, UnicodeError, socket.timeout):
            self.reply(400, {"error": "invalid_request"})
            return
        if not self.server.budget.acquire():
            try:
                quota = self.server.quota.read()[1]
            except QuotaUnavailable:
                self.reply(503, {"status": "unavailable"})
                return
            state = "limit_reached" if not quota["remaining"] else "unavailable"
            response = {"status": state, "quota": quota}
            if state == "unavailable":
                response["reason"] = "lookup_budget"
            self.reply(429, response)
            return
        try:
            allowed, quota = self.server.quota.read(consume=True)
        except QuotaUnavailable:
            self.reply(503, {"status": "unavailable"})
            return
        if not allowed:
            self.reply(429, {"status": "limit_reached", "quota": quota})
            return
        try:
            result = self.server.provider.lookup(url)
        except UpstreamUnavailable:
            self.reply(503, {"status": "unavailable", "reason": "provider_unavailable", "quota": quota})
            return
        self.reply(200, {**result, "quota": quota})
