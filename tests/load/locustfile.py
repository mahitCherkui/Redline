"""Locust load test. Start the API, then:

    locust -f tests/load/locustfile.py --host http://127.0.0.1:8000 --headless -u 50 -r 10 -t 1m

For a quick number without Locust: `redline bench-api` (writes reports/loadtest.json).
"""

import os
import random

from locust import HttpUser, between, task

KEY = {"X-API-Key": os.environ.get("REDLINE_API_KEY", "dev-key")}
QUERIES = ["artificial intelligence risk", "class action lawsuit", "going concern",
           "material weakness", "largest customer", "tariffs"]


class ApiUser(HttpUser):
    wait_time = between(0.05, 0.3)

    def on_start(self):
        items = self.client.get("/scores", headers=KEY, params={"limit": 50}).json()["items"]
        self.filings = [(i["cik"], i["accession"]) for i in items]

    @task(4)
    def scores(self):
        self.client.get("/scores", headers=KEY)

    @task(3)
    def changes(self):
        _, acc = random.choice(self.filings)
        self.client.get(f"/changes/{acc}", headers=KEY, name="/changes/[accession]")

    @task(2)
    def filings(self):
        cik, _ = random.choice(self.filings)
        self.client.get(f"/filings/{cik}", headers=KEY, name="/filings/[cik]")

    @task(1)
    def search(self):
        self.client.get("/search", headers=KEY, params={"q": random.choice(QUERIES)}, name="/search")
