"""End-to-end test of the demo API (enrol -> federate -> verify -> impostor -> DP slider)."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from fastapi.testclient import TestClient
import server

c = TestClient(server.app)


def test_end_to_end():
    c.post("/api/reset")
    assert c.get("/").status_code == 200
    # no enrolment yet: federation must refuse
    assert c.post("/api/federate", json={"sigma": 0}).status_code == 400
    enrol = c.get("/api/fallback/enrolment").json()["samples"]
    assert len(enrol) == 20 and len(enrol[0]) == 31
    assert c.post("/api/enrol", json={"samples": enrol}).json()["n"] == 20
    assert c.post("/api/enrol", json={"samples": [[0.1] * 30] * 6}).status_code == 400

    info = c.post("/api/federate", json={"sigma": 0, "secagg": True, "rounds": 30}).json()
    assert info["bytes_raw_leaving_bank_a"] == 0 and info["secagg_max_error"] < 1e-3

    gen = [c.post("/api/verify", json={"sample": c.get("/api/fallback/genuine").json()["sample"]}).json() for _ in range(30)]
    a_acc = sum(g["bank_a"]["decision"] == "ACCEPT" for g in gen)
    b_step = sum(g["bank_b"]["decision"] == "STEP-UP (MFA)" for g in gen)
    assert all(g["bank_b"]["local_only_verdict"] == "unknown identity" for g in gen)
    assert a_acc >= 20 and b_step >= 15, (a_acc, b_step)
    assert all(g["bank_b"]["decision"] != "ACCEPT" for g in gen)      # Bank B never accepts silently
    assert "explanations" in gen[0]

    imp = [c.post("/api/verify", json={"sample": c.get("/api/fallback/impostor").json()["sample"]}).json() for _ in range(100)]
    assert sum(i["bank_a"]["decision"] == "ACCEPT" for i in imp) <= 15
    assert sum(i["bank_b"]["decision"] != "REJECT" for i in imp) <= 10
    print("genuine: A accept %d/30, B step-up %d/30; impostor: A accept %d/100, B non-reject %d/100" % (
        a_acc, b_step, sum(i["bank_a"]["decision"] == "ACCEPT" for i in imp),
        sum(i["bank_b"]["decision"] != "REJECT" for i in imp)))

    for sigma in (0.1, 1.0):
        info = c.post("/api/federate", json={"sigma": sigma, "rounds": 30}).json()
        g = [c.post("/api/verify", json={"sample": c.get("/api/fallback/genuine").json()["sample"]}).json() for _ in range(30)]
        print("sigma", sigma, "eps %.0f" % info["epsilon"], "B step-up", sum(x["bank_b"]["decision"] == "STEP-UP (MFA)" for x in g), "/30")
    assert info["epsilon"] > 1
    c.post("/api/reset")
    assert c.get("/api/state").json()["enrolled"] == 0


if __name__ == "__main__":
    test_end_to_end(); print("OK")
