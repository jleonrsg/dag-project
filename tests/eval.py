import json, time, requests

API_URL = "http://localhost:8000/chat"

def run():
    data = json.load(open("eval_questions.json", "r", encoding="utf-8"))
    mode_ok = 0
    src_ok = 0
    total = 0
    total_ms = []

    for item in data:
        q = item["question"]
        expected_mode = item.get("expected_mode")
        expected_sources = item.get("expected_sources")

        t0 = time.time()
        r = requests.post(API_URL, json={"message": q, "history": []}, timeout=120)
        dt = int((time.time() - t0) * 1000)

        if r.status_code != 200:
            print(f"[FAIL] {q} -> {r.status_code}: {r.text[:200]}")
            continue

        j = r.json()
        total += 1
        total_ms.append(dt)

        got_mode = j.get("mode")
        if expected_mode and got_mode == expected_mode:
            mode_ok += 1

        got_sources = {s.get("type") for s in j.get("sources", [])}
        # crude check
        if expected_sources == "pdf" and "pdf" in got_sources and "web" not in got_sources:
            src_ok += 1
        elif expected_sources == "hybrid" and "pdf" in got_sources:
            # web may be 0 depending on DDG; count as ok if it tried (timings.web_ms > 0)
            timings = j.get("timings", {})
            if "web_ms" in timings and timings.get("web_ms", 0) > 0:
                src_ok += 1
        elif expected_sources == "web" and "web" in got_sources:
            src_ok += 1

        print(f"[OK] {q[:60]}... mode={got_mode} time={dt}ms sources={sorted(list(got_sources))}")

    if total:
        print(f"Mode accuracy: {mode_ok}/{total} = {mode_ok/total:.2f}")
        print(f"Source check: {src_ok}/{total} = {src_ok/total:.2f}")
        print(f"Avg latency: {sum(total_ms)/len(total_ms):.1f} ms")

if __name__ == "__main__":
    run()
