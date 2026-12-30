"""Read one voter or the 60 voters on pages 5-6 with the stage 3 model.

Outputs are written in the current directory. Each invocation creates a new
CSV rather than overwriting an earlier run; --resume skips successful voters
from previous stage 3 JSON files and CSVs.
"""

import argparse
import base64
import csv
import io
import json
import os
from pathlib import Path
import sys
import time
import uuid

import pymupdf
import requests
from PIL import Image


MODEL_ID = "google/gemini-2.5-flash-lite"
URL = "https://openrouter.ai/api/v1/chat/completions"
PDF_FILE = "source_sample.pdf"
REF_FILE = "voter_final.csv"
BENCHMARK_FILE = "results_benchmark.csv"
PAGES = {5: 61, 6: 91}
DPI = 100
TOP, BOTTOM, LEFT, RIGHT = 0.032, 0.028, 0.02, 0.02
COLS, ROWS = 3, 10
FIELDS = ("elector_name", "relative_name", "house_number", "age", "gender")
CSV_COLUMNS = [
    "serial_number",
    *(f"o3_{field}" for field in FIELDS),
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cost_usd",
    "latency_s",
    "status",
    "run_tag",
]
PROMPT = (
    "This image shows ONE voter entry from an electoral roll. "
    "Return ONLY a JSON object with exactly these keys: "
    "elector_name, relative_name, house_number, age (integer), "
    "gender (Male, Female or Other). Use an empty string if a value is unreadable. "
    "Do not include the voter ID or any other text."
)


def api_headers():
    try:
        key = os.environ["OPENROUTER_API_KEY"]
    except KeyError:
        sys.exit("OPENROUTER_API_KEY is missing; no request was made.")
    if not (key and key.isascii() and key.isprintable() and " " not in key):
        sys.exit("OPENROUTER_API_KEY is empty or invalid; no request was made.")
    return {"Authorization": f"Bearer {key}"}


def verified_serials():
    expected = {str(first + offset) for first in PAGES.values() for offset in range(30)}
    with open(REF_FILE, newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    selected = [
        row["serial_number"].strip()
        for row in rows
        if row["source_page"].strip() in {"5", "6"}
        and row["serial_number"].strip() in expected
    ]
    if len(selected) != 60 or set(selected) != expected:
        sys.exit("Reference data does not contain the expected 60 verified voters.")
    for row in rows:
        serial = row["serial_number"].strip()
        if serial in expected:
            page = 5 if int(serial) < 91 else 6
            if row["source_page"].strip() != str(page):
                sys.exit("Reference data has an unexpected voter page.")
    return sorted(expected, key=int)


def render_pages(serials):
    needed = {5 if int(serial) < 91 else 6 for serial in serials}
    images = {}
    with pymupdf.open(PDF_FILE) as document:
        for page in sorted(needed):
            pix = document[page - 1].get_pixmap(dpi=DPI)
            images[page] = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    return images


def voter_image(serial, pages):
    page = 5 if int(serial) < 91 else 6
    offset = int(serial) - PAGES[page]
    row, col = divmod(offset, COLS)
    image = pages[page]
    width, height = image.size
    x0, x1 = int(width * LEFT), int(width * (1 - RIGHT))
    y0, y1 = int(height * TOP), int(height * (1 - BOTTOM))
    cw, ch = (x1 - x0) / COLS, (y1 - y0) / ROWS
    bx0, by0 = x0 + col * cw, y0 + row * ch
    crop = image.crop((int(bx0), int(by0), int(bx0 + cw), int(by0 + ch)))
    buffer = io.BytesIO()
    crop.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def normalize(parsed):
    if not isinstance(parsed, dict) or any(field not in parsed for field in FIELDS):
        return "missing_field", {}
    output = {}
    for field in ("elector_name", "relative_name", "house_number"):
        value = parsed[field]
        if value is None:
            output[field] = ""
        elif isinstance(value, (str, int)) and not isinstance(value, bool):
            output[field] = " ".join(str(value).split())
        else:
            return "invalid_value", {}

    age = parsed["age"]
    if age is None or (isinstance(age, str) and not age.strip()):
        output["age"] = None
    elif isinstance(age, int) and not isinstance(age, bool) and age >= 0:
        output["age"] = age
    elif isinstance(age, str) and age.strip().isascii() and age.strip().isdigit():
        output["age"] = int(age.strip())
    else:
        return "invalid_value", {}

    gender = parsed["gender"]
    if gender is None or (isinstance(gender, str) and not gender.strip()):
        output["gender"] = ""
    elif isinstance(gender, str):
        genders = {"m": "Male", "male": "Male", "f": "Female", "female": "Female",
                   "other": "Other"}
        value = " ".join(gender.split()).casefold()
        if value not in genders:
            return "invalid_value", {}
        output["gender"] = genders[value]
    else:
        return "invalid_value", {}
    return "ok", output


def request_reader(encoded_image, headers):
    body = {
        "model": MODEL_ID,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "reasoning": {"enabled": False},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{encoded_image}"}},
        ]}],
    }
    result = {
        "status": "request_error",
        "output3": {},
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
    for attempt in range(1, 7):
        result["attempts"] = attempt
        started = time.monotonic()
        try:
            response = requests.post(URL, headers=headers, json=body, timeout=240)
        except requests.RequestException:
            result["latency_s"] += time.monotonic() - started
            failures += 1
            if failures < 4:
                time.sleep(3)
            else:
                break
            continue
        result["latency_s"] += time.monotonic() - started
        result["http_status"] = response.status_code
        if response.status_code == 400:
            error = response.text.lower()
            if "reasoning" in body and "reasoning" in error:
                del body["reasoning"]
                result["dropped_settings"].append("reasoning")
                continue
            if "response_format" in body and ("response_format" in error or "json" in error):
                del body["response_format"]
                result["dropped_settings"].append("response_format")
                continue
        if response.status_code != 200:
            result["status"] = "http_error"
            result["error_message"] = response.text[:300]
            failures += 1
            if response.status_code in (401, 403):
                break
            if failures < 4:
                time.sleep(3)
            else:
                break
            continue

        try:
            data = response.json()
        except ValueError:
            result["raw_replies"].append(response.text)
            result["status"] = "bad_json"
            break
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
        try:
            parsed = json.loads(raw)
        except (ValueError, TypeError):
            result["status"] = "bad_json"
            break
        result["status"], result["output3"] = normalize(parsed)
        break
    result["latency_s"] = round(result["latency_s"], 3)
    return result


def redact_key(value, key):
    if isinstance(value, str):
        return value.replace(key, "[REDACTED]")
    if isinstance(value, list):
        return [redact_key(item, key) for item in value]
    if isinstance(value, dict):
        return {redact_key(name, key): redact_key(item, key)
                for name, item in value.items()}
    return value


def row_for(serial, run_tag, result):
    output = result["output3"]
    row = {"serial_number": serial, "run_tag": run_tag}
    row.update({f"o3_{field}": output.get(field, "") for field in FIELDS})
    for field in ("prompt_tokens", "completion_tokens", "total_tokens", "cost_usd",
                  "latency_s", "status"):
        row[field] = result[field]
    return row


def open_unique(stem, suffix):
    number = 1
    while True:
        name = f"{stem}{'' if number == 1 else f'_{number}'}{suffix}"
        try:
            return open(name, "x", newline="", encoding="utf-8")
        except FileExistsError:
            number += 1


def previous_successes():
    successes = {}
    for path in Path(".").glob("stage3_output3*.csv"):
        with path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            if not set(CSV_COLUMNS).issubset(reader.fieldnames or []):
                sys.exit("A stage 3 CSV has an incompatible header; resume stopped.")
            for row in reader:
                if row["status"] == "ok":
                    successes[row["serial_number"]] = row
    for path in Path(".").glob("output3_*.json"):
        with path.open(encoding="utf-8") as source:
            record = json.load(source)
        if record.get("status") == "ok":
            serial = str(record["serial_number"])
            if serial not in successes:
                successes[serial] = row_for(serial, record["run_tag"], record)
    return successes


def estimate_cost(count):
    samples = []
    for path in Path(".").glob("stage3_output3*.csv"):
        with path.open(newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                if row.get("status") == "ok" and row.get("cost_usd", "").strip():
                    samples.append(float(row["cost_usd"]))
    if samples:
        print(f"Estimated cost: ${sum(samples) / len(samples) * count:.6f} "
              f"for {count} voters, based on {len(samples)} stage 3 calls.")
        return
    if Path(BENCHMARK_FILE).exists():
        with open(BENCHMARK_FILE, newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                if (row.get("Model") == MODEL_ID and row.get("DPI") == "100"
                        and row.get("Voters in test") and row.get("Cost USD")):
                    cost = float(row["Cost USD"]) / int(row["Voters in test"]) * count
                    print(f"Estimated cost: ${cost:.6f} for {count} voters; based on "
                          f"{row['Voters per request']}-voter batches, so individual calls may cost more.")
                    return
    print(f"Estimated cost for {count} voters: unavailable; no historical cost data.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--serial", help="one verified voter serial number")
    selection.add_argument("--all", action="store_true", help="all 60 verified voters")
    parser.add_argument("--resume", action="store_true", help="skip previously successful voters")
    args = parser.parse_args()

    headers = api_headers()
    available = verified_serials()
    if args.all:
        selected = available
    else:
        if args.serial not in available:
            sys.exit("Serial number is not among the 60 verified voters.")
        selected = [args.serial]
    previous = previous_successes() if args.resume else {}
    todo = [serial for serial in selected if serial not in previous]
    if args.all:
        estimate_cost(len(todo))
    print(f"Selected: {len(selected)}, skipped: {len(selected) - len(todo)}, remaining: {len(todo)}")
    if not todo:
        print("M2 calls ok: 0/0, failed: 0, tokens: 0, cost: $0.000000, time: 0 s")
        return

    pages = render_pages(todo)
    run_tag = f"stage3_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    rows = []
    with open_unique("stage3_output3", ".csv") as output_csv:
        writer = csv.DictWriter(output_csv, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        output_csv.flush()
        for serial in todo:
            result = request_reader(voter_image(serial, pages), headers)
            result = redact_key(result, os.environ["OPENROUTER_API_KEY"])
            record = {"serial_number": serial, "run_tag": run_tag, "model": MODEL_ID, **result}
            with open_unique(f"output3_{serial}", ".json") as output_json:
                json.dump(record, output_json, ensure_ascii=False, indent=2)
                output_json.write("\n")
            row = row_for(serial, run_tag, result)
            writer.writerow(row)
            output_csv.flush()
            rows.append(row)
            if result["http_status"] in (401, 403):
                break

    ok = sum(row["status"] == "ok" for row in rows)
    tokens = sum(row["total_tokens"] or 0 for row in rows)
    cost = sum(row["cost_usd"] or 0 for row in rows)
    latency = sum(row["latency_s"] for row in rows)
    unknown_tokens = sum(row["total_tokens"] is None for row in rows)
    unknown_cost = sum(row["cost_usd"] is None for row in rows)
    print(f"M2 calls ok: {ok}/{len(rows)}, failed: {len(rows) - ok}, "
          f"tokens: {tokens} (unknown: {unknown_tokens}), "
          f"cost: ${cost:.6f} (unknown: {unknown_cost}), time: {latency:.1f} s")
    if any(row["status"] != "ok" for row in rows) or len(rows) < len(todo):
        sys.exit(1)


if __name__ == "__main__":
    main()
