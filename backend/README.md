# Optional Web Risk service

The Android URL flow can send a submitted link to the service for a Google Web Risk lookup. The local scoring path needs no provider credentials. The service handles authentication, request validation, quota accounting and upstream errors. An unavailable lookup cannot establish safety.

Run `python -m unittest backend.test_webrisk_service` from the repository root for fixture-based checks. They use loopback and temporary storage.

* Local HTTPS uses `python -m backend.local_server --runtime RUNTIME_DIRECTORY`. Supply a private client-token.txt, server.crt and server.key outside the checkout. Provide SECUREX_WEBRISK_API_KEY through a protected environment or use the private file option. The quota database stays in the runtime directory.
* Hosted deployments use the Dockerfile with backend as its build context. The cloud entry point uses application default credentials, SECUREX_PROJECT_ID, SECUREX_FIRESTORE_DATABASE, SECUREX_PILOT_TOKEN and PORT. Configure authorization and secrets separately. No live service is required for the repository checks.

Keep provider credentials, client tokens, request contents and usage databases out of Git.
