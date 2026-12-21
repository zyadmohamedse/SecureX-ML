"""Serve the enrolled SecureX phone pilot behind Cloud Run HTTPS."""

from datetime import datetime, timedelta, timezone
from functools import partial
import os
from threading import Lock

from backend.webrisk_service import DAILY_LIMIT, LocalServer, QuotaUnavailable, UpstreamUnavailable, WebRiskClient


class FirestoreDailyQuota:
    """Persist a single enrolled tester's allowance across instance shutdowns."""

    def __init__(self, client, transactional, database_errors, clock=None):
        self.client = client
        self.transactional = transactional
        self.database_errors = database_errors
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    def read(self, consume=False):
        today = self.clock().astimezone(timezone.utc).date()
        entry = self.client.collection("securex_pilot_daily_usage").document(today.isoformat())

        def count(transaction=None):
            snapshot = entry.get(transaction=transaction, retry=None, timeout=2)
            used = snapshot.to_dict().get("used") if snapshot.exists else 0
            if type(used) is not int or not 0 <= used <= DAILY_LIMIT:
                raise QuotaUnavailable()
            if transaction is not None and used < DAILY_LIMIT:
                used += 1
                transaction.set(entry, {"used": used})
                return True, used
            return transaction is None, used

        try:
            if consume:
                allowed, used = self.transactional(count)(self.client.transaction(max_attempts=3))
            else:
                allowed, used = count()
        except self.database_errors as error:
            raise QuotaUnavailable() from error

        reset = datetime.combine(today + timedelta(days=1), datetime.min.time(), timezone.utc)
        return allowed, {"limit": DAILY_LIMIT, "remaining": DAILY_LIMIT - used,
                         "reset_at": int(reset.timestamp())}

    def close(self):
        self.client.close()


def main():
    from google.api_core.exceptions import GoogleAPICallError, RetryError
    from google.auth import default
    from google.auth.exceptions import GoogleAuthError
    from google.auth.transport.requests import Request
    from google.cloud import firestore

    project = os.environ["SECUREX_PROJECT_ID"]
    token = os.environ["SECUREX_PILOT_TOKEN"].strip()
    credentials, _ = default(scopes=("https://www.googleapis.com/auth/cloud-platform",))
    transport = partial(Request(), timeout=3)
    refresh_lock = Lock()

    def authorize(request):
        headers = {}
        try:
            with refresh_lock:
                credentials.before_request(transport, request.get_method(), request.full_url, headers)
        except GoogleAuthError as error:
            raise UpstreamUnavailable() from error
        for name, value in headers.items():
            request.add_header(name, value)

    database = firestore.Client(project=project, database=os.environ["SECUREX_FIRESTORE_DATABASE"])
    quota = FirestoreDailyQuota(database, firestore.transactional, (GoogleAPICallError, RetryError, ValueError))
    with LocalServer(("0.0.0.0", int(os.environ["PORT"])), WebRiskClient(authorize=authorize), token,
                     quota=quota) as server:
        print("SecureX Cloud Run pilot listening", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
