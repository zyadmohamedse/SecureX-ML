"""Offline regression tests. Provider doubles are fixtures, not detection evidence."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import http.client
import io
import json
from contextlib import redirect_stderr
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError, URLError

from backend.cloud_server import FirestoreDailyQuota
from backend.webrisk_service import (DAILY_LIMIT, DailyQuota, LocalServer, LookupBudget, MAX_BODY,
                                    QuotaUnavailable, UpstreamUnavailable, WebRiskClient, validate_url)

TOKEN = "test-only-" + "x" * 40


class ProviderFixture:
    def __init__(self):
        self.calls = []
        self.fail = False

    def lookup(self, url):
        self.calls.append(url)
        if self.fail:
            raise UpstreamUnavailable()
        return {"status": "match", "threat_types": ["SOCIAL_ENGINEERING"]}


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.provider = ProviderFixture()
        self.server = LocalServer(("127.0.0.1", 0), self.provider, TOKEN)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def request(self, body=None, token=TOKEN, path="/v1/url-reputation", headers=None, method="POST"):
        if body is None and method == "POST":
            body = json.dumps({"url": "https://example.com/"})
        fields = {"Content-Type": "application/json"}
        if token is not None:
            fields["Authorization"] = "Bearer " + token
        fields.update(headers or {})
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            connection.request(method, path, body=body, headers=fields)
            response = connection.getresponse()
            self.assertEqual("no-store", response.getheader("Cache-Control"))
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def test_authorized_match_has_no_url_in_response_or_logs(self):
        logs = io.StringIO()
        with redirect_stderr(logs):
            status, data = self.request()
        self.assertEqual(200, status)
        self.assertEqual("match", data["status"])
        self.assertNotIn("example.com", json.dumps(data) + logs.getvalue())
        self.assertNotIn(TOKEN, logs.getvalue())

    def test_missing_or_invalid_auth_never_calls_provider(self):
        for token in (None, "invalid"):
            self.assertEqual(401, self.request(token=token)[0])
        self.assertEqual([], self.provider.calls)

    def test_invalid_schema_and_duplicates_never_call_provider(self):
        for body in ('{"url":"https://example.com/","url":"https://other.example/"}',
                     '{"url": null}', '[]', '{"url":"https://example.com/","extra":true}', '{'):
            self.assertEqual(400, self.request(body=body)[0])
        self.assertEqual([], self.provider.calls)

    def test_private_or_invalid_url_is_rejected(self):
        for url in ("file:///etc/passwd", "https://localhost/", "http://127.0.0.1/",
                    "http://169.254.169.254/", "http://[::1]/", "https://foo.local/",
                    "https://user:password@example.com/", "https://example.com:99999/",
                    "https://example.com/\nsecret", "https://example.com/" + "a" * 2048):
            self.assertEqual(400, self.request(body=json.dumps({"url": url}))[0])
        self.assertEqual([], self.provider.calls)

    def test_url_query_is_preserved_without_visiting_it(self):
        url = "https://example.com/Case?verify=1#target"
        self.assertEqual(200, self.request(body=json.dumps({"url": url}))[0])
        self.assertEqual([url], self.provider.calls)

    def test_oversized_body_or_wrong_type_is_rejected(self):
        self.assertEqual(413, self.request(body="", headers={"Content-Length": str(MAX_BODY + 1)})[0])
        self.assertEqual(415, self.request(headers={"Content-Type": "text/plain"})[0])
        self.assertEqual([], self.provider.calls)

    def test_wrong_route_never_calls_provider(self):
        self.assertEqual(404, self.request(path="/arbitrary")[0])
        self.assertEqual([], self.provider.calls)

    def test_provider_failure_is_unavailable(self):
        self.provider.fail = True
        status, data = self.request()
        self.assertEqual(503, status)
        self.assertEqual("unavailable", data["status"])

    def test_failed_quota_stops_the_online_request(self):
        self.server.quota.read = Mock(side_effect=QuotaUnavailable)
        self.assertEqual((503, {"status": "unavailable"}), self.request())
        self.assertEqual((503, {"status": "unavailable"}),
                         self.request(path="/v1/url-reputation/quota", method="GET"))
        self.assertEqual([], self.provider.calls)

    def test_lookup_budget_is_enforced_before_provider(self):
        self.server.budget = LookupBudget(per_minute=1, total=3)
        self.assertEqual(200, self.request()[0])
        self.assertEqual(429, self.request()[0])
        self.assertEqual(1, len(self.provider.calls))

    def test_weak_client_token_is_rejected(self):
        with self.assertRaises(ValueError):
            LocalServer(("127.0.0.1", 0), self.provider, "short")

    def test_daily_limit_rejects_request_51_without_sending_to_google(self):
        quota_route = "/v1/url-reputation/quota"
        self.assertEqual(401, self.request(token=None, path=quota_route, method="GET")[0])
        self.assertEqual(DAILY_LIMIT, self.request(path=quota_route, method="GET")[1]["quota"]["remaining"])
        for remaining in reversed(range(DAILY_LIMIT)):
            status, body = self.request()
            self.assertEqual((200, remaining), (status, body["quota"]["remaining"]))
        status, body = self.request()
        self.assertEqual((429, "limit_reached", 0), (status, body["status"], body["quota"]["remaining"]))
        self.assertEqual(DAILY_LIMIT, len(self.provider.calls))

    def test_upstream_failure_consumes_an_attempt(self):
        self.provider.fail = True
        self.assertEqual(DAILY_LIMIT - 1, self.request()[1]["quota"]["remaining"])


class ProviderTests(unittest.TestCase):
    def test_hosted_quota_handles_final_use_then_refuses(self):
        database = Mock()
        entry = database.collection.return_value.document.return_value
        snapshot = entry.get.return_value
        snapshot.exists = True
        snapshot.to_dict.return_value = {"used": DAILY_LIMIT - 1}
        transaction = database.transaction.return_value
        quota = FirestoreDailyQuota(database, lambda callback: callback, (OSError,),
                                    lambda: datetime(2026, 11, 23, 12, tzinfo=timezone.utc))
        self.assertEqual(1, quota.read()[1]["remaining"])
        self.assertEqual(0, quota.read(consume=True)[1]["remaining"])
        transaction.set.assert_called_once_with(entry, {"used": DAILY_LIMIT})
        snapshot.to_dict.return_value = {"used": DAILY_LIMIT}
        self.assertFalse(quota.read(consume=True)[0])
        transaction.set.assert_called_once()
        entry.get.side_effect = OSError
        with self.assertRaises(QuotaUnavailable):
            quota.read(consume=True)

    def test_daily_quota_is_atomic_persists_and_resets_at_midnight_utc(self):
        now = datetime(2026, 11, 19, 23, 59, tzinfo=timezone.utc)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "quota.sqlite3"
            quota = DailyQuota(path, lambda: now)
            try:
                with ThreadPoolExecutor(max_workers=12) as pool:
                    accepted = list(pool.map(lambda _: quota.read(consume=True)[0], range(90)))
                self.assertEqual(DAILY_LIMIT, sum(accepted))
            finally:
                quota.close()
            quota = DailyQuota(path, lambda: now)
            try:
                self.assertFalse(quota.read(consume=True)[0])
                now += timedelta(minutes=1)
                self.assertEqual(DAILY_LIMIT, quota.read()[1]["remaining"])
                self.assertEqual(DAILY_LIMIT - 1, quota.read(consume=True)[1]["remaining"])
            finally:
                quota.close()

    def payload(self, payload):
        client = WebRiskClient("test-key")
        response = Mock()
        response.read.return_value = payload
        client.http.open = Mock()
        client.http.open.return_value.__enter__ = Mock(return_value=response)
        client.http.open.return_value.__exit__ = Mock(return_value=False)
        return client

    def test_only_empty_provider_object_is_no_match(self):
        self.assertEqual("no_match", self.payload(b"{}").lookup("https://example.com/")["status"])
        for payload in (b"[]", b"null", b"invalid", b'{"threat":{}}', b"x" * 65537):
            with self.assertRaises(UpstreamUnavailable):
                self.payload(payload).lookup("https://example.com/")

    def test_phishing_match_uses_fixed_google_endpoint_and_header(self):
        client = self.payload(b'{"threat":{"threatTypes":["SOCIAL_ENGINEERING"]}}')
        self.assertEqual("match", client.lookup("https://example.com/")["status"])
        request = client.http.open.call_args.args[0]
        self.assertTrue(request.full_url.startswith("https://webrisk.googleapis.com/v1/uris:search?"))
        self.assertNotIn("test-key", request.full_url)
        self.assertEqual("test-key", request.get_header("X-goog-api-key"))
        self.assertEqual(5, client.http.open.call_args.kwargs["timeout"])

    def test_http_errors_and_timeouts_are_unavailable(self):
        for error in (URLError("offline"), TimeoutError(),
                      HTTPError("https://webrisk.googleapis.com/", 429, "", {}, None)):
            client = WebRiskClient("test-key")
            client.http.open = Mock(side_effect=error)
            with self.assertRaises(UpstreamUnavailable):
                client.lookup("https://example.com/")

    def test_concurrent_budget_cannot_overspend(self):
        budget = LookupBudget(per_minute=100, total=7)
        with ThreadPoolExecutor(max_workers=16) as pool:
            accepted = list(pool.map(lambda _: budget.acquire(), range(50)))
        self.assertEqual(7, sum(accepted))

    def test_backslash_and_invalid_unicode_are_rejected(self):
        for url in ("https://example.com\\path", "https://example.com/\ud800"):
            with self.assertRaises(ValueError):
                validate_url(url)


if __name__ == "__main__":
    unittest.main()
