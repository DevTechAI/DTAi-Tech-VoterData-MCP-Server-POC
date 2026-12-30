"""Stage 4: the M3 judge compares the stage 2 (M1) and stage 3 (M2) readings.

Text only, one voter per request. M3 sees the two readings as "Model A" and
"Model B" (random but reproducible order per serial) and gives a verdict per
field. Python recomputes the differences itself and flags disagreements.
Outputs are never overwritten: a numbered suffix is added to an existing name.
Console output shows counts and totals only.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import uuid

import requests


MODEL_ID = "anthropic/claude-opus-5.6"
URL = "https://openrouter.ai/api/v1/chat/completions"
SEED = "stage4-ab-order-v1"
SERIALS = [str(number) for number in range(61, 121)]
FIELDS = ("elector_name", "relative_name", "house_number", "age", "gender")
VERDICTS = ("identical", "formatting_only", "substantive")
PLAUSIBILITY = ("ok", "suspicious")
REPLY_KEYS = ("value_a", "value_b", "verdict", "note", "plausibility_a", "plausibility_b")
CSV_COLUMNS = (
    ["serial_number", "a_is"]
    + [f"judge_{field}_verdict" for field in FIELDS]
    + [f"judge_{field}_note" for field in FIELDS]
    + [f"judge_{field}_{reader}_plausibility" for field in FIELDS for reader in ("m1", "m2")]
    + [f"python_{field}_verdict" for field in FIELDS]
    + ["python_substantive_count", "deviation_pct", "python_strict_count",
       "strict_deviation_pct", "verdict_mismatch_count",
       "prompt_tokens", "completion_tokens", "total_tokens", "cost_usd", "latency_s",
       "status", "run_tag", "dropped_settings"]
)
PROMPT = (
    "Two models (Model A and Model B) each read the same voter entry from an "
    "electoral roll. Compare their values field by field.\n"
    "Verdicts (use exactly one per field):\n"
    "- identical = the two values are the same text.\n"
    "- formatting_only = the values are the same after ignoring case, spaces and punctuation.\n"
    "- substantive = the values differ in letters, digits or words.\n"
    "Plausibility per value: ok or suspicious. Use suspicious for obvious problems, "
    "such as an age outside 18-120, a gender that is not Male, Female or Other, "
    "or an empty value.\n"
    "Return ONLY a JSON object with exactly these keys: "
    + ", ".join(FIELDS)
    + ". Each key maps to an object with exactly these keys: value_a, value_b, "
    "verdict, note, plausibility_a, plausibility_b. The note has at most 10 words "
    "and says what differs (empty string if identical). Do not add any other text.\n\n"
)

FAKE_PAIRS = [
    ({"elector_name": "Asha Verma", "relative_name": "Ravi Verma",
      "house_number": "12-3-4", "age": "35", "gender": "Female"},
     {"elector_name": "Asha Verma", "relative_name": "Ravi Verma",
      "house_number": "12-3-4", "age": "35", "gender": "Female"}, 0, 0),
    ({"elector_name": "Asha Verma", "relative_name": "Ravi Verma",
      "house_number": "12-3-4", "age": "35", "gender": "Female"},
     {"elector_name": "ASHA  VERMA", "relative_name": "Ravi, Verma",
      "house_number": "12 3 4", "age": "35", "gender": "Female"}, 0, 3),
    ({"elector_name": "Meena Kulkarni", "relative_name": "Suresh Kulkarni",
      "house_number": "7-1-9/A", "age": "41", "gender": "Female"},
     {"elector_name": "Meena Kulkarny", "relative_name": "Suresh Kulkarni",
      "house_number": "7-1-9/B", "age": "47", "gender": "Female"}, 3, 3),
]


def api_key():
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not (key and key.isascii() and key.isprintable() and " " not in key):
        sys.exit("OPENROUTER_API_KEY is missing or invalid; no request was made.")
    return key


def text_of(value):
    return "" if value is None else str(value)


def squash(value):
    return "".join(ch for ch in value.casefold() if ch.isalnum())


def python_verdict(a, b):
    a, b = text_of(a), text_of(b)
    if a == b:
        return "identical"
    return "formatting_only" if squash(a) == squash(b) else "substantive"


def choose_a(serial):
    return "M1" if random.Random(f"{SEED}:{serial}").random() < 0.5 else "M2"


def open_unique(stem, suffix):
    number = 1
    while True:
        name = f"{stem}{'' if number == 1 else f'_{number}'}{suffix}"
        try:
            return open(name, "x", newline="", encoding="utf-8")
        except FileExistsError:
            number += 1


def fields_of(source, prefix=""):
    return {field: text_of(source.get(f"{prefix}{field}")) for field in FIELDS}


def load_m1():
    best = {}
    for path in sorted(Path(".").glob("stage2_m1*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                if row.get("status") != "ok" or not all(field in row for field in FIELDS):
                    continue
                stamp = (row.get("timestamp") or "", row.get("run_tag") or "")
                serial = row["serial_number"].strip()
                if serial not in best or stamp >= best[serial][0]:
                    best[serial] = (stamp, fields_of(row))
    return {serial: item[1] for serial, item in best.items()}


def load_m2():
    best = {}

    def keep(serial, run_tag, fields):
        if serial not in best or run_tag >= best[serial][0]:
            best[serial] = (run_tag, fields)

    for path in sorted(Path(".").glob("stage3_output3*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                if row.get("status") == "ok" and all(f"o3_{f}" in row for f in FIELDS):
                    keep(row["serial_number"].strip(), row.get("run_tag") or "",
                         fields_of(row, "o3_"))
    for path in sorted(Path(".").glob("output3_*.json")):
        try:
            with path.open(encoding="utf-8") as source:
                record = json.load(source)
        except ValueError:
            continue
        output = record.get("output3")
        if record.get("status") == "ok" and isinstance(output, dict):
            keep(str(record.get("serial_number")), record.get("run_tag") or "",
                 fields_of(output))
    return {serial: item[1] for serial, item in best.items()}


def build_prompt(a, b):
    def show(values):
        return json.dumps(values, ensure_ascii=False, indent=2)
    return f"{PROMPT}Model A:\n{show(a)}\n\nModel B:\n{show(b)}\n"


def validate(parsed):
    if not isinstance(parsed, dict):
        return "bad_json", {}
    judged = {}
    for field in FIELDS:
        item = parsed.get(field)
        if not isinstance(item, dict) or any(key not in item for key in REPLY_KEYS):
            return "missing_field", {}
        if not isinstance(item["note"], str):
            return "missing_field", {}
        if item["plausibility_a"] not in PLAUSIBILITY or item["plausibility_b"] not in PLAUSIBILITY:
            return "missing_field", {}
        judged[field] = item
    if any(judged[field]["verdict"] not in VERDICTS for field in FIELDS):
        return "bad_verdict", {}
    return "ok", judged


def request_judge(prompt, key):
    body = {
        "model": MODEL_ID,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "reasoning": {"enabled": False},
        "messages": [{"role": "user", "content": prompt}],
    }
    headers = {"Authorization": f"Bearer {key}"}
    result = {
        "status": "request_error",
        "judged": {},
        "raw_replies": [],
        "dropped_settings": [],
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "cost_usd": None,
        "latency_s": 0.0,
        "attempts": 0,
        "http_status": None,
        "error_message": "",
    }
    failures = 0
    for attempt in range(1, 8):
        result["attempts"] = attempt
        started = time.monotonic()
        try:
            response = requests.post(URL, headers=headers, json=body, timeout=240)
        except requests.RequestException:
            result["latency_s"] += time.monotonic() - started
            failures += 1
            if failures >= 4:
                break
            time.sleep(3)
            continue
        result["latency_s"] += time.monotonic() - started
        result["http_status"] = response.status_code
        if response.status_code == 400:
            error = response.text.lower()
            dropped = next((name for name in ("reasoning", "response_format", "temperature")
                            if name in body and (name in error
                                                 or (name == "response_format" and "json" in error))),
                           None)
            if dropped:
                del body[dropped]
                result["dropped_settings"].append(dropped)
                continue
        if response.status_code != 200:
            result["status"] = "http_error"
            result["error_message"] = response.text[:300]
            failures += 1
            if response.status_code in (401, 403) or failures >= 4:
                break
            time.sleep(3)
            continue

        try:
            data = response.json()
        except ValueError:
            data = None
        if not isinstance(data, dict):
            result["raw_replies"].append(response.text)
            result["status"] = "bad_json"
            break
        usage = data.get("usage")
        if isinstance(usage, dict):
            for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                value = usage.get(name)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    result[name] = value
            cost = usage.get("cost")
            if isinstance(cost, (int, float)) and not isinstance(cost, bool) and cost >= 0:
                result["cost_usd"] = cost
        try:
            raw = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            result["raw_replies"].append(response.text)
            result["status"] = "bad_json"
            break
        result["raw_replies"].append(raw)
        if not isinstance(raw, str):
            result["status"] = "bad_json"
            break
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
        try:
            parsed = json.loads(cleaned)
        except ValueError:
            result["status"] = "bad_json"
            break
        result["status"], result["judged"] = validate(parsed)
        break
    result["latency_s"] = round(result["latency_s"], 3)
    return result


def redact_key(value, key):
    if isinstance(value, str):
        return value.replace(key, "[REDACTED]")
    if isinstance(value, list):
        return [redact_key(item, key) for item in value]
    if isinstance(value, dict):
        return {redact_key(name, key): redact_key(item, key) for name, item in value.items()}
    return value


def judge_voter(serial, m1, m2, run_tag, key):
    a_is = choose_a(serial)
    a, b = (m1, m2) if a_is == "M1" else (m2, m1)
    python = {field: python_verdict(m1[field], m2[field]) for field in FIELDS}
    substantive = sum(verdict == "substantive" for verdict in python.values())
    strict = sum(verdict != "identical" for verdict in python.values())
    row = {
        "serial_number": serial, "a_is": a_is, "run_tag": run_tag,
        "python_substantive_count": substantive,
        "deviation_pct": round(substantive / len(FIELDS) * 100, 1),
        "python_strict_count": strict,
        "strict_deviation_pct": round(strict / len(FIELDS) * 100, 1),
    }
    row.update({f"python_{field}_verdict": python[field] for field in FIELDS})

    result = request_judge(build_prompt(a, b), key)
    mapped = {}
    mismatches = []
    for field, item in result["judged"].items():
        m1_side, m2_side = ("a", "b") if a_is == "M1" else ("b", "a")
        mapped[field] = {
            "verdict": item["verdict"],
            "note": " ".join(item["note"].split()),
            "value_m1": item[f"value_{m1_side}"],
            "value_m2": item[f"value_{m2_side}"],
            "plausibility_m1": item[f"plausibility_{m1_side}"],
            "plausibility_m2": item[f"plausibility_{m2_side}"],
        }
        row[f"judge_{field}_verdict"] = item["verdict"]
        row[f"judge_{field}_note"] = mapped[field]["note"]
        row[f"judge_{field}_m1_plausibility"] = mapped[field]["plausibility_m1"]
        row[f"judge_{field}_m2_plausibility"] = mapped[field]["plausibility_m2"]
        if item["verdict"] != python[field]:
            mismatches.append(field)
    if mapped:
        row["verdict_mismatch_count"] = len(mismatches)
    for name in ("prompt_tokens", "completion_tokens", "total_tokens", "cost_usd",
                 "latency_s", "status"):
        row[name] = result[name]
    row["dropped_settings"] = ";".join(result["dropped_settings"])

    record = {
        "serial_number": serial, "run_tag": run_tag, "model": MODEL_ID, "a_is": a_is,
        "status": result["status"], "input_m1": m1, "input_m2": m2,
        "python_verdicts": python, "judge_mapped": mapped, "mismatch_fields": mismatches,
        "raw_replies": result["raw_replies"], "dropped_settings": result["dropped_settings"],
        "attempts": result["attempts"], "http_status": result["http_status"],
        "error_message": result["error_message"], "row": row,
    }
    return row, redact_key(record, key), result["http_status"]


def missing_input_row(serial, run_tag):
    return {"serial_number": serial, "a_is": choose_a(serial), "status": "missing_input",
            "run_tag": run_tag}


def previous_successes():
    done = set()
    for path in Path(".").glob("stage4_judge*.csv"):
        with path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            if not set(CSV_COLUMNS).issubset(reader.fieldnames or []):
                sys.exit("A stage 4 CSV has an incompatible header; resume stopped.")
            done.update(row["serial_number"] for row in reader if row["status"] == "ok")
    for path in Path(".").glob("output4_[0-9]*.json"):
        try:
            with path.open(encoding="utf-8") as source:
                record = json.load(source)
        except ValueError:
            continue
        if record.get("status") == "ok":
            done.add(str(record.get("serial_number")))
    return done


def estimate_cost(count):
    costs = []
    for path in Path(".").glob("stage4_judge*.csv"):
        with path.open(newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                if row.get("status") == "ok" and (row.get("cost_usd") or "").strip():
                    costs.append(float(row["cost_usd"]))
    if costs:
        print(f"Estimated cost: ${sum(costs) / len(costs) * count:.6f} for {count} voters, "
              f"based on {len(costs)} earlier stage 4 calls.")
    else:
        print(f"Estimated cost for {count} voters: unavailable; no earlier stage 4 calls. "
              "Run one voter first for an estimate.")


def run_jobs(jobs, csv_stem, json_stem, run_tag, key):
    rows = []
    with open_unique(csv_stem, ".csv") as output_csv:
        writer = csv.DictWriter(output_csv, fieldnames=CSV_COLUMNS, restval="")
        writer.writeheader()
        output_csv.flush()
        for serial, m1, m2 in jobs:
            if m1 is None or m2 is None:
                row = missing_input_row(serial, run_tag)
            else:
                row, record, http_status = judge_voter(serial, m1, m2, run_tag, key)
                with open_unique(f"{json_stem}{serial}", ".json") as output_json:
                    json.dump(record, output_json, ensure_ascii=False, indent=2)
                    output_json.write("\n")
            writer.writerow(row)
            output_csv.flush()
            rows.append(row)
            if m1 is not None and m2 is not None and http_status in (401, 403):
                break
    return rows


def summarize(rows, planned):
    def count(status):
        return sum(row["status"] == status for row in rows)

    ok = count("ok")
    tokens = sum(row.get("total_tokens") or 0 for row in rows)
    cost = sum(row.get("cost_usd") or 0 for row in rows)
    latency = sum(row.get("latency_s") or 0 for row in rows)
    mismatches = sum(int(row.get("verdict_mismatch_count") or 0) for row in rows)
    print(f"M3 calls ok: {ok}/{len(rows)}, failed: {len(rows) - ok}, "
          f"bad_json: {count('bad_json')}, missing_field: {count('missing_field')}, "
          f"bad_verdict: {count('bad_verdict')}, missing_input: {count('missing_input')}, "
          f"verdict_mismatch fields: {mismatches}, tokens: {tokens}, "
          f"cost: ${cost:.6f}, time: {latency:.1f} s")
    return ok == len(rows) == planned


def selftest(key):
    run_tag = f"stage4_selftest_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    jobs = [(f"selftest{index}", m1, m2) for index, (m1, m2, _, _) in enumerate(FAKE_PAIRS, 1)]
    rows = run_jobs(jobs, "stage4_selftest", "output4_selftest_", run_tag, key)
    passed = 0
    for row, (_, _, substantive, strict) in zip(rows, FAKE_PAIRS):
        passed += (row["status"] == "ok"
                   and row["python_substantive_count"] == substantive
                   and row["python_strict_count"] == strict
                   and row.get("verdict_mismatch_count") == 0)
    all_ok = summarize(rows, len(jobs))
    print(f"Selftest passed: {passed}/{len(FAKE_PAIRS)}")
    if not (all_ok and passed == len(FAKE_PAIRS)):
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", nargs="?", help="one voter serial number (61-120)")
    parser.add_argument("--all", action="store_true", help="all 60 voters")
    parser.add_argument("--selftest", action="store_true",
                        help="run the judge on 3 invented voter pairs")
    parser.add_argument("--resume", action="store_true", help="skip voters already judged ok")
    args = parser.parse_args()
    if sum([args.serial is not None, args.all, args.selftest]) != 1:
        parser.error("give exactly one of: a serial number, --all, --selftest")
    if args.serial is not None and args.serial not in SERIALS:
        parser.error("serial number must be between 61 and 120")

    key = api_key()
    if args.selftest:
        selftest(key)
        return

    selected = SERIALS if args.all else [args.serial]
    done = previous_successes() if args.resume else set()
    todo = [serial for serial in selected if serial not in done]
    if args.all:
        estimate_cost(len(todo))
    print(f"Selected: {len(selected)}, skipped: {len(selected) - len(todo)}, "
          f"remaining: {len(todo)}")
    if not todo:
        print("M3 calls ok: 0/0, failed: 0, bad_json: 0, tokens: 0, cost: $0.000000")
        return

    m1_data, m2_data = load_m1(), load_m2()
    run_tag = f"stage4_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    jobs = [(serial, m1_data.get(serial), m2_data.get(serial)) for serial in todo]
    rows = run_jobs(jobs, "stage4_judge", "output4_", run_tag, key)
    if not summarize(rows, len(todo)):
        sys.exit(1)


if __name__ == "__main__":
    main()
