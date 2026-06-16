"""Send a sample request to a running API instance (manual smoke test).

Usage:
    python scripts/smoke_request.py            # hits http://localhost:8000
    python scripts/smoke_request.py http://host:8000
"""

from __future__ import annotations

import json
import sys
import urllib.request

CUSTOMER = {
    "tenure_months": 2,
    "monthly_charges": 99.0,
    "total_charges": 198.0,
    "num_support_tickets": 5,
    "contract": "Month-to-month",
    "payment_method": "Electronic check",
    "internet_service": "Fiber optic",
    "has_dependents": "No",
}


def main() -> None:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
    req = urllib.request.Request(
        f"{base}/predict",
        data=json.dumps(CUSTOMER).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        print(json.dumps(json.load(resp), indent=2))


if __name__ == "__main__":
    main()
