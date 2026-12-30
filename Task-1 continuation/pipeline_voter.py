"""Four-stage per-voter pipeline: local Tesseract -> M1 -> M2 -> M3 (judge).

Stage 1: local Tesseract OCR on a 300 DPI crop (output1).
Stage 2: M1 reads a 100 DPI crop of the same voter (output2).
Stage 3: M2 reads the same 100 DPI crop (output3).
Stage 4: M3 is given ONLY output2 and output3 as text (labeled "Model A" /
         "Model B", no model names), and returns a per-field verdict:
         identical / formatting_only / substantive. Pass --m3-sees-image to
         also attach the 100 DPI crop to the M3 request (off by default).

Every voter's row is appended to results_4stage.csv as soon as it is
computed (flushed), so a crash only loses the in-flight voter. Re-running
with the same --run-tag skips serials already recorded for that tag, so a
crash never re-bills already-completed API calls.

--stage1-only and --stage2-only write their own append-only CSVs instead
(stage1_ocr.csv, stage2_m1.csv), keyed by serial_number and run_tag, and skip
serials whose latest row for that tag is ok.

Model IDs are fixed constants below. They must not be changed or guessed.
"""
import os, io, re, csv, sys, json, time, base64, argparse, requests
import pymupdf
from PIL import Image

# ---- fixed model IDs: use exactly these, never invent or substitute ----
M1_MODEL = "deepseek/deepseek-v4.1-flash"      # Stage 2 reader
M2_MODEL = "google/gemini-2.5-flash-lite"      # Stage 3 reader
M3_MODEL = "anthropic/claude-opus-5.6:batch"   # Stage 4 judge

DPI_OCR = 300                                   # local Tesseract crop
DPI_LLM = 100                                   # M1 / M2 / (optional) M3 crop
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

PDF_FILE = "source_sample.pdf"
REF_FILE = "voter_final.csv"
RESULTS_CSV = "results_4stage.csv"
STAGE1_CSV = "stage1_ocr.csv"                   # written by --stage1-only, append-only
STAGE2_CSV = "stage2_m1.csv"                    # written by --stage2-only, append-only
SUMMARY_CSV = "results_4stage_summary.csv"
PAGES = {5: 61, 6: 91}                          # page -> serial of its first voter
TOP, BOTTOM, LEFT, RIGHT = 0.032, 0.028, 0.02, 0.02
COLS, ROWS = 3, 10
TX0, TX1, TY0, TY1 = 0.03, 0.73, 0.19, 0.95      # text area inside one voter crop (Tesseract only)
FIELDS = ["elector_name", "relative_name", "house_number", "age", "gender"]
STAGE1_COLUMNS = ["serial_number", "run_tag", "timestamp", "status", *FIELDS, "latency_s"]
STAGE2_COLUMNS = ["serial_number", "run_tag", "timestamp", "status", "model", *FIELDS,
                  "prompt_tokens", "completion_tokens", "total_tokens", "cost_usd", "latency_s", "attempts"]
VERDICTS = ("identical", "formatting_only", "substantive")
URL = "https://openrouter.ai/api/v1/chat/completions"
CONFIRM_THRESHOLD = 5                            # ask before running more than this many voters

import cv2, numpy as np, pytesseract
pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


# ---------------------------------------------------------------- helpers
def strict(s):
    return " ".join(str(s or "").lower().split())


def lenient(s):
    return re.sub(r"[\W_]+", "", str(s or "").lower())


def auth_header():
    try:
        key = os.environ["OPENROUTER_API_KEY"]
    except KeyError:
        sys.exit("OPENROUTER_API_KEY is not set. Set it and re-run; no request was made.")
    # a malformed value would be echoed by the HTTP library's error, which gets logged
    if not (key and key.isascii() and key.isprintable() and " " not in key):
        sys.exit("OPENROUTER_API_KEY is empty or has spaces, line breaks or non-ASCII characters. "
                 "Set it again; no request was made.")
    return {"Authorization": f"Bearer {key}"}


def load_ref():
    with open(REF_FILE, newline="", encoding="utf-8-sig") as f:
        return {x["serial_number"].strip(): x for x in csv.DictReader(f)}


def parse_voters_arg(spec, available):
    if spec == "all":
        return sorted(available, key=int)
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += [str(s) for s in range(int(a), int(b) + 1)]
        elif part:
            out.append(part)
    missing = [s for s in out if s not in available]
    if missing:
        sys.exit(f"No reference data for serial(s): {missing}")
    return out


# ------------------------------------------------------------- cropping
def render_pages(dpi):
    """page number -> PIL image at the given DPI."""
    doc = pymupdf.open(PDF_FILE)
    out = {}
    for page in PAGES:
        pix = doc[page - 1].get_pixmap(dpi=dpi)
        out[page] = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    return out


def crop_box(img, row, col):
    W, H = img.size
    x0, x1 = int(W * LEFT), int(W * (1 - RIGHT))
    y0, y1 = int(H * TOP), int(H * (1 - BOTTOM))
    cw, ch = (x1 - x0) / COLS, (y1 - y0) / ROWS
    bx0, by0 = x0 + col * cw, y0 + row * ch
    return img.crop((int(bx0), int(by0), int(bx0 + cw), int(by0 + ch))), (bx0, by0, cw, ch)


def build_items(serials):
    """serial -> {"crop_ocr": PIL image @300dpi, "crop_llm": PIL image @100dpi}."""
    pages_ocr = render_pages(DPI_OCR)
    pages_llm = render_pages(DPI_LLM)
    wanted = set(serials)
    items = {}
    for page, first in PAGES.items():
        for r in range(ROWS):
            for c in range(COLS):
                serial = str(first + r * 3 + c)
                if serial not in wanted:
                    continue
                crop_ocr, _ = crop_box(pages_ocr[page], r, c)
                crop_llm, _ = crop_box(pages_llm[page], r, c)
                items[serial] = {"crop_ocr": crop_ocr, "crop_llm": crop_llm}
    return items


# -------------------------------------------------------- stage 1: OCR
def prep(img):
    g = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    _, g = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(g)


def clean(s):
    s = re.sub(r"\b(Photo|Available)\b", "", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip(" :|;_.,")


def parse_ocr_text(text):
    d = {f: "" for f in FIELDS}
    mode = None
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if not line:
            continue
        m = re.match(r"(?i)^name\s*[:;|!]\s*(.*)", line)
        if m:
            d["elector_name"] = clean(m.group(1)); mode = "elector_name"; continue
        m = re.match(r"(?i)^(?:husband|father|mother|other)s?(?:\s*name)?\s*[:;|!]\s*(.*)", line)
        if m:
            d["relative_name"] = clean(m.group(1)); mode = "relative_name"; continue
        m = re.search(r"(?i)house\s*number\s*[:;|!]\s*(.*)", line)
        if m:
            d["house_number"] = clean(m.group(1)); mode = "house_number"; continue
        found = False
        m = re.search(r"(?i)age\s*[:;|!]\s*(\d{1,3})", line)
        if m:
            d["age"] = m.group(1); found = True
        m = re.search(r"(?i)gender\s*[:;|!]\s*(male|female|other)", line)
        if m:
            d["gender"] = m.group(1).capitalize(); found = True
        if found:
            mode = None
            continue
        if mode:
            extra = clean(line)
            if extra:
                d[mode] = (d[mode] + " " + extra).strip()
    return d


def box_text_area(img):
    W, H = img.size
    box = (int(TX0 * W), int(TY0 * H), int(TX1 * W), int(TY1 * H))
    return img.crop(box)


def run_local_ocr(crop_ocr):
    text = pytesseract.image_to_string(prep(box_text_area(crop_ocr)), lang="eng", config="--psm 6")
    return parse_ocr_text(text)


# ------------------------------------------------------- OpenRouter call
def image_to_b64(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def extract_json(text):
    text = text.strip().replace("```json", "").replace("```", "").strip()
    s, e = text.find("{"), text.rfind("}")
    return json.loads(text[s:e + 1] if s != -1 else text)


def send_with_retry(body, label, errors_log, attempts=4):
    headers = auth_header()
    total_latency = 0.0
    resp = None
    for attempt in range(1, attempts + 1):
        t0 = time.time()
        try:
            resp = requests.post(URL, headers=headers, json=body, timeout=240)
        except requests.RequestException as exc:
            total_latency += time.time() - t0
            errors_log.write(f"{label} attempt {attempt}: request exception {exc}\n")
            errors_log.flush()
            time.sleep(3)
            continue
        total_latency += time.time() - t0
        if resp.status_code == 200:
            return resp, total_latency, attempt
        errors_log.write(f"{label} attempt {attempt}: HTTP {resp.status_code} {resp.text[:200]}\n")
        errors_log.flush()
        if resp.status_code == 401:
            sys.exit("OpenRouter rejected the API key (HTTP 401). Set a valid OPENROUTER_API_KEY and re-run.")
        low = resp.text.lower()
        if resp.status_code == 400 and "reasoning" in body and "reason" in low:
            body.pop("reasoning", None)
            continue
        if resp.status_code == 400 and "response_format" in body and ("response_format" in low or "json" in low):
            body.pop("response_format", None)
            continue
        time.sleep(3)
    return resp, total_latency, attempts


# ----------------------------------------- content-validated request+retry
MAX_CONTENT_RETRIES = 3


def request_json(build_body, label, errors_log, required_keys):
    """POST build_body() and parse the JSON reply. Retries (fresh request) when the HTTP
    layer fails (via send_with_retry) and ALSO when the reply is 200 but is not valid JSON
    or contains none of required_keys - a known provider quirk where JSON mode occasionally
    echoes back the response_format schema hint instead of real content."""
    total_latency, total_attempts = 0.0, 0
    tok = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost": 0.0}
    last_raw = ""
    for content_attempt in range(1, MAX_CONTENT_RETRIES + 1):
        resp, latency, http_attempts = send_with_retry(build_body(), label, errors_log)
        total_latency += latency
        total_attempts += http_attempts
        if resp is None or resp.status_code != 200:
            last_raw = f"HTTP {resp.status_code if resp is not None else 'no response'}"
            continue
        data = resp.json()
        u = data.get("usage", {}) or {}
        tok["prompt_tokens"] += u.get("prompt_tokens", 0) or 0
        tok["completion_tokens"] += u.get("completion_tokens", 0) or 0
        tok["total_tokens"] += u.get("total_tokens", 0) or 0
        tok["cost"] += u.get("cost", 0) or 0
        text = (data["choices"][0]["message"].get("content") or "").strip()
        last_raw = text
        try:
            got = extract_json(text)
        except Exception as exc:
            errors_log.write(f"{label}: JSON parse failed (content attempt {content_attempt}) ({exc}): {text[:300]!r}\n")
            errors_log.flush()
            continue
        if not any(k in got for k in required_keys):
            errors_log.write(f"{label}: JSON parsed but missing expected keys (content attempt {content_attempt}): {text[:300]!r}\n")
            errors_log.flush()
            continue
        return {"parsed": got, "raw": last_raw, "ok": True, "latency": total_latency, "attempts": total_attempts, **tok}
    return {"parsed": {}, "raw": last_raw, "ok": False, "latency": total_latency, "attempts": total_attempts, **tok}


def call_reader(model, crop_llm, label, errors_log):
    prompt = ("This image shows ONE voter entry from an electoral roll. "
              "Return ONLY a JSON object with exactly these keys: "
              "elector_name, relative_name, house_number, age (integer), "
              "gender (Male, Female or Other). Use an empty string if a value is unreadable. "
              "Do not include the voter ID or any other text.")
    b64 = image_to_b64(crop_llm)

    def build_body():
        return {"model": model, "response_format": {"type": "json_object"}, "reasoning": {"enabled": False},
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]}

    r = request_json(build_body, label, errors_log, FIELDS)
    output = {f: r["parsed"].get(f, "") for f in FIELDS} if r["ok"] else {f: "" for f in FIELDS}
    return {"output": output, "raw": r["raw"], "ok": r["ok"], "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"], "total_tokens": r["total_tokens"],
            "cost": r["cost"], "latency": r["latency"], "attempts": r["attempts"]}


def call_judge(model, output_a, output_b, crop_llm, with_image, errors_log):
    prompt = (
        "You are comparing two AI readings of the SAME voter registration entry, field by field.\n"
        f"Model A: {json.dumps(output_a, ensure_ascii=False)}\n"
        f"Model B: {json.dumps(output_b, ensure_ascii=False)}\n"
        "For each of these fields: elector_name, relative_name, house_number, age, gender — "
        "classify the difference between Model A and Model B as exactly one of: "
        "\"identical\", \"formatting_only\" (case, spacing or punctuation only), or \"substantive\" "
        "(the underlying value actually differs). "
        "Return ONLY a JSON object with those 5 field names as keys and one of the three labels as each value.")
    b64 = image_to_b64(crop_llm) if with_image else None

    def build_body():
        content = [{"type": "text", "text": prompt}]
        if with_image:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
        return {"model": model, "response_format": {"type": "json_object"}, "reasoning": {"enabled": False},
                "messages": [{"role": "user", "content": content if with_image else prompt}]}

    r = request_json(build_body, "m3", errors_log, FIELDS)
    verdicts = {f: r["parsed"].get(f, "") for f in FIELDS} if r["ok"] else {f: "" for f in FIELDS}
    return {"verdicts": verdicts, "raw": r["raw"], "ok": r["ok"], "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"], "total_tokens": r["total_tokens"],
            "cost": r["cost"], "latency": r["latency"], "attempts": r["attempts"]}


# --------------------------------------------------------------- scoring
def score(output, truth):
    return {f: lenient(output.get(f)) == lenient(truth[f]) for f in FIELDS}


# ------------------------------------------------------------- CSV rows
def csv_header():
    cols = ["serial", "run_tag", "timestamp", "m3_image_used"]
    for prefix in ("ocr", "m1", "m2"):
        for f in FIELDS:
            cols += [f"{prefix}_{f}", f"{prefix}_{f}_correct"]
        cols.append(f"{prefix}_full_correct")
    for prefix in ("m1", "m2", "m3"):
        cols += [f"{prefix}_prompt_tokens", f"{prefix}_completion_tokens", f"{prefix}_total_tokens",
                 f"{prefix}_cost", f"{prefix}_latency_s", f"{prefix}_attempts", f"{prefix}_json_ok"]
    cols.append("deviation_pct_m1_vs_m2")
    for f in FIELDS:
        cols.append(f"m3_verdict_{f}")
    cols.append("m3_substantive_confirmed_count")
    cols.append("m3_substantive_flagged_count")
    return cols


def already_done(run_tag, ok_cols=None):
    """Serials for this run_tag that don't need (re)processing. If ok_cols is given, a serial
    only counts as done when its most recent row for this run_tag has all of those columns
    == 'True' - so a genuine failure can be retried by re-running with the same run_tag."""
    if not os.path.exists(RESULTS_CSV):
        return set()
    latest = {}
    with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["run_tag"] == run_tag:
                latest[row["serial"]] = row  # file is append-only, so the last one read wins
    if not ok_cols:
        return set(latest)
    return {s for s, row in latest.items() if all(row.get(c) == "True" for c in ok_cols)}


def append_row(row):
    new = not os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:   # real names: keep private
        w = csv.DictWriter(f, fieldnames=csv_header())
        if new:
            w.writeheader()
        w.writerow(row)
        f.flush()


# ------------------------------------------------------------ one voter
def process_voter(serial, crops, ref, run_tag, with_image, errors_log):
    truth = ref[serial]
    out1 = run_local_ocr(crops["crop_ocr"])
    r2 = call_reader(M1_MODEL, crops["crop_llm"], f"m1 serial {serial}", errors_log)
    r3 = call_reader(M2_MODEL, crops["crop_llm"], f"m2 serial {serial}", errors_log)
    r4 = call_judge(M3_MODEL, r2["output"], r3["output"], crops["crop_llm"], with_image, errors_log)

    s1, s2, s3 = score(out1, truth), score(r2["output"], truth), score(r3["output"], truth)
    dev_fields = [f for f in FIELDS if lenient(r2["output"].get(f)) != lenient(r3["output"].get(f))]
    deviation_pct = round(100 * len(dev_fields) / len(FIELDS), 1)

    substantive = [f for f in FIELDS if r4["verdicts"].get(f) == "substantive"]
    confirmed = sum(1 for f in substantive if not s2[f] or not s3[f])

    row = {"serial": serial, "run_tag": run_tag, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
           "m3_image_used": with_image}
    for prefix, out, sc in (("ocr", out1, s1), ("m1", r2["output"], s2), ("m2", r3["output"], s3)):
        for f in FIELDS:
            row[f"{prefix}_{f}"] = out.get(f, "")
            row[f"{prefix}_{f}_correct"] = sc[f]
        row[f"{prefix}_full_correct"] = all(sc.values())
    for prefix, r in (("m1", r2), ("m2", r3), ("m3", r4)):
        row[f"{prefix}_prompt_tokens"] = r["prompt_tokens"]
        row[f"{prefix}_completion_tokens"] = r["completion_tokens"]
        row[f"{prefix}_total_tokens"] = r["total_tokens"]
        row[f"{prefix}_cost"] = r["cost"]
        row[f"{prefix}_latency_s"] = round(r["latency"], 2)
        row[f"{prefix}_attempts"] = r["attempts"]
        row[f"{prefix}_json_ok"] = r["ok"]
    row["deviation_pct_m1_vs_m2"] = deviation_pct
    for f in FIELDS:
        row[f"m3_verdict_{f}"] = r4["verdicts"].get(f, "")
    row["m3_substantive_confirmed_count"] = confirmed
    row["m3_substantive_flagged_count"] = len(substantive)
    return row, (out1, r2, r3, r4)


# ------------------------------------------------------- sample artifact
def write_stage_sample(serial, crop, dpi, stage_label, content):
    """Per-stage screenshot artifact for one voter: the crop image (shared, DPI-named) plus a
    stage-specific text summary. Never overwrites an existing file."""
    png = f"sample_{serial}_{dpi}dpi.png"
    txt = f"sample_{serial}_{stage_label}.txt"
    if os.path.exists(png):
        print(f"{png} already exists, not overwritten.")
    else:
        crop.save(png)
        print(f"Saved {png}")
    if os.path.exists(txt):
        print(f"{txt} already exists, not overwritten.")
        return
    with open(txt, "w", encoding="utf-8") as f:     # real names: keep private
        f.write(f"Serial {serial}\n\n{content}\n")
    print(f"Saved {txt}")


def write_sample(serial, crops, raw):
    out1, r2, r3, r4 = raw
    png_ocr = f"sample_{serial}_{DPI_OCR}dpi.png"
    png_llm = f"sample_{serial}_{DPI_LLM}dpi.png"
    txt = f"sample_{serial}.txt"
    for path in (png_ocr, png_llm, txt):
        if os.path.exists(path):
            print(f"Sample files for serial {serial} already exist, not overwritten.")
            return
    crops["crop_ocr"].save(png_ocr)
    crops["crop_llm"].save(png_llm)
    with open(txt, "w", encoding="utf-8") as f:     # real names: keep private
        f.write(f"Serial {serial}\n\n")
        f.write(f"-- Stage 1: local Tesseract ({DPI_OCR} DPI) --\n{json.dumps(out1, ensure_ascii=False, indent=1)}\n\n")
        f.write(f"-- Stage 2: {M1_MODEL} ({DPI_LLM} DPI) raw reply --\n{r2['raw']}\n\n")
        f.write(f"-- Stage 3: {M2_MODEL} ({DPI_LLM} DPI) raw reply --\n{r3['raw']}\n\n")
        f.write(f"-- Stage 4: {M3_MODEL} (judge) raw reply --\n{r4['raw']}\n")
    print(f"Saved {png_ocr}, {png_llm}, {txt}")


# --------------------------------------------------------------- summary
def append_summary(run_tag, serials, rows):
    n = len(rows)
    if n == 0:
        return
    agg = {"run_tag": run_tag, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "voters": n}
    for prefix in ("ocr", "m1", "m2"):
        for f in FIELDS:
            wrong = sum(1 for r in rows if not r[f"{prefix}_{f}_correct"])
            agg[f"{prefix}_{f}_deviation_pct"] = round(100 * wrong / n, 1)
        full_wrong = sum(1 for r in rows if not r[f"{prefix}_full_correct"])
        agg[f"{prefix}_overall_deviation_pct"] = round(100 * full_wrong / n, 1)
    agg["avg_deviation_pct_m1_vs_m2"] = round(sum(r["deviation_pct_m1_vs_m2"] for r in rows) / n, 1)
    for v in VERDICTS:
        count = sum(1 for r in rows for f in FIELDS if r[f"m3_verdict_{f}"] == v)
        agg[f"m3_verdict_{v}_count"] = count
    flagged = sum(r["m3_substantive_flagged_count"] for r in rows)
    confirmed = sum(r["m3_substantive_confirmed_count"] for r in rows)
    agg["m3_substantive_flag_precision_pct"] = round(100 * confirmed / flagged, 1) if flagged else ""
    for prefix in ("m1", "m2", "m3"):
        agg[f"{prefix}_total_tokens"] = sum(r[f"{prefix}_total_tokens"] for r in rows)
        agg[f"{prefix}_total_cost"] = round(sum(r[f"{prefix}_cost"] for r in rows), 6)
        agg[f"{prefix}_total_latency_s"] = round(sum(r[f"{prefix}_latency_s"] for r in rows), 1)

    new = not os.path.exists(SUMMARY_CSV)
    with open(SUMMARY_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(agg.keys()))
        if new:
            w.writeheader()
        w.writerow(agg)
    return agg


# ----------------------------------------------------------- cost estimate
def estimate_cost(todo_count):
    if not os.path.exists(RESULTS_CSV):
        print("No historical calls recorded yet for these models - run a small batch first, then re-check the estimate.")
        return
    with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r.get("m1_total_tokens") or 0) > 0]
    if not rows:
        print("No historical calls recorded yet for these models - run a small batch first, then re-check the estimate.")
        return
    n = len(rows)
    tot_tokens = sum(int(r["m1_total_tokens"]) + int(r["m2_total_tokens"]) + int(r["m3_total_tokens"]) for r in rows)
    tot_cost = sum(float(r["m1_cost"]) + float(r["m2_cost"]) + float(r["m3_cost"]) for r in rows)
    tot_latency = sum(float(r["m1_latency_s"]) + float(r["m2_latency_s"]) + float(r["m3_latency_s"]) for r in rows)
    per_voter_tokens, per_voter_cost, per_voter_latency = tot_tokens / n, tot_cost / n, tot_latency / n
    print(f"Based on {n} previously recorded voter(s):")
    print(f"  tokens/voter: {per_voter_tokens:.0f} | cost/voter: ${per_voter_cost:.6f} | latency/voter: {per_voter_latency:.1f}s (sequential)")
    print(f"Estimate for {todo_count} voter(s) still to run:")
    print(f"  tokens: {per_voter_tokens * todo_count:.0f} | cost: ${per_voter_cost * todo_count:.4f} | latency: {per_voter_latency * todo_count:.1f}s")


def estimate_stage2_cost(todo_count):
    rows = []
    if os.path.exists(STAGE2_CSV):
        with open(STAGE2_CSV, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if int(r["total_tokens"] or 0) > 0]
    if not rows:
        print("No historical stage 2 calls recorded yet - run a small batch first, then re-check the estimate.")
        return
    tokens = sum(int(r["total_tokens"]) for r in rows) / len(rows)
    cost = sum(float(r["cost_usd"]) for r in rows) / len(rows)
    print(f"Estimate for {todo_count} voter(s), based on {len(rows)} recorded stage 2 row(s): "
          f"tokens: {tokens * todo_count:.0f} | cost: ${cost * todo_count:.4f}")


# ------------------------------------------------------- per-stage CSVs
def stage_done(path, run_tag):
    """Serials whose latest row for this run_tag in a stage CSV succeeded."""
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        latest = {r["serial_number"]: r["status"] for r in csv.DictReader(f) if r["run_tag"] == run_tag}
    return {s for s, status in latest.items() if status == "ok"}


def append_stage_row(path, columns, row=None):
    """Append one row, adding the header to a new file. With no row, just checks the file is writable."""
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:   # real names: keep private
        w = csv.DictWriter(f, fieldnames=columns)
        if new:
            w.writeheader()
        if row:
            w.writerow(row)


# ------------------------------------------------------- stage 1 only mode
def run_stage1_only(todo, ref, run_tag, sample_serial=None):
    """Local Tesseract OCR only: no API calls, no cost, independent of M1/M2/M3."""
    items = build_items(todo)
    scores, failed = [], 0
    for i, serial in enumerate(todo, 1):
        t0 = time.time()
        try:
            out1 = run_local_ocr(items[serial]["crop_ocr"])
        except pytesseract.TesseractError as exc:
            print(f"OCR error on serial {serial}: {exc}")
            out1 = {f: "" for f in FIELDS}
        latency = time.time() - t0
        ok = any(out1.values())
        append_stage_row(STAGE1_CSV, STAGE1_COLUMNS, {"serial_number": serial, "run_tag": run_tag,
                         "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                         "status": "ok" if ok else "failed", **out1, "latency_s": round(latency, 2)})
        if not ok:
            failed += 1
            print(f"Failed {i}/{len(todo)} (serial {serial})")
            continue
        s1 = score(out1, ref[serial])
        scores.append(s1)
        if serial == sample_serial:
            content = (f"-- Stage 1: local Tesseract ({DPI_OCR} DPI) --\n"
                       f"{json.dumps(out1, ensure_ascii=False, indent=1)}\n\n"
                       f"Correct per field (lenient vs voter_final.csv): {s1}")
            write_stage_sample(serial, items[serial]["crop_ocr"], DPI_OCR, "stage1", content)
        print(f"Done {i}/{len(todo)} (serial {serial})")
    n = len(scores)
    print(f"---- STAGE 1 ONLY | run '{run_tag}' ----")
    print(f"Voters OCR'd: {n} | failed: {failed} | fully correct: {sum(all(s.values()) for s in scores)}/{n}")
    for f in FIELDS:
        print(f"  {f}: {sum(s[f] for s in scores)}/{n} correct")
    print(f"Saved rows to {STAGE1_CSV}")


# ------------------------------------------------------- stage 2 only mode
def run_stage2_only(todo, ref, run_tag, sample_serial=None):
    """M1 reader only: real API calls, one voter per request, no OCR/other model/judge."""
    auth_header()                                   # fail before rendering or writing anything
    append_stage_row(STAGE2_CSV, STAGE2_COLUMNS)    # a locked file fails here, before any paid call
    items = build_items(todo)
    rows, scores = [], []
    with open(f"errors_4stage_{run_tag}.txt", "a", encoding="utf-8") as errors_log:
        for i, serial in enumerate(todo, 1):
            r = call_reader(M1_MODEL, items[serial]["crop_llm"], f"m1 serial {serial}", errors_log)
            row = {"serial_number": serial, "run_tag": run_tag, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "status": "ok" if r["ok"] else "failed", "model": M1_MODEL, **r["output"],
                   "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                   "total_tokens": r["total_tokens"], "cost_usd": r["cost"],
                   "latency_s": round(r["latency"], 2), "attempts": r["attempts"]}
            append_stage_row(STAGE2_CSV, STAGE2_COLUMNS, row)
            rows.append(row)
            if not r["ok"]:
                print(f"Failed {i}/{len(todo)} (serial {serial})")
                continue
            s = score(r["output"], ref[serial])
            scores.append(s)
            if serial == sample_serial:
                content = (f"-- Stage (M1 = {M1_MODEL}, {DPI_LLM} DPI) raw reply --\n{r['raw']}\n\n"
                           f"Parsed output: {json.dumps(r['output'], ensure_ascii=False, indent=1)}\n\n"
                           f"Correct per field (lenient vs voter_final.csv): {s}")
                write_stage_sample(serial, items[serial]["crop_llm"], DPI_LLM, "stage2", content)
            print(f"Done {i}/{len(todo)} (serial {serial})")
    n = len(scores)
    print(f"---- STAGE 2 ONLY ({M1_MODEL}) | run '{run_tag}' ----")
    print(f"M1 calls ok: {n}/{len(rows)} | total tokens: {sum(x['total_tokens'] for x in rows)} | "
          f"total cost: ${sum(x['cost_usd'] for x in rows):.6f} | latency total: {sum(x['latency_s'] for x in rows):.1f}s")
    print(f"Fully correct: {sum(all(s.values()) for s in scores)}/{n}")
    for f in FIELDS:
        print(f"  {f}: {sum(s[f] for s in scores)}/{n} correct")
    print(f"Saved rows to {STAGE2_CSV}")


# --------------------------------------------- stage 3 only mode
def run_reader_only(todo, ref, run_tag, prefix, model, label, sample_serial=None):
    """Stage 3: run the M2 reader only (real API calls), writing to RESULTS_CSV."""
    items = build_items(todo)
    stage_label = {"m1": "stage2", "m2": "stage3"}[prefix]
    errors_log = open(f"errors_4stage_{run_tag}.txt", "a", encoding="utf-8")
    rows = []
    for i, serial in enumerate(todo, 1):
        r = call_reader(model, items[serial]["crop_llm"], f"{prefix} serial {serial}", errors_log)
        s = score(r["output"], ref[serial])
        row = {col: "" for col in csv_header()}
        row.update({"serial": serial, "run_tag": run_tag, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "m3_image_used": False})
        for f in FIELDS:
            row[f"{prefix}_{f}"] = r["output"].get(f, "")
            row[f"{prefix}_{f}_correct"] = s[f]
        row[f"{prefix}_full_correct"] = all(s.values())
        row[f"{prefix}_prompt_tokens"] = r["prompt_tokens"]
        row[f"{prefix}_completion_tokens"] = r["completion_tokens"]
        row[f"{prefix}_total_tokens"] = r["total_tokens"]
        row[f"{prefix}_cost"] = r["cost"]
        row[f"{prefix}_latency_s"] = round(r["latency"], 2)
        row[f"{prefix}_attempts"] = r["attempts"]
        row[f"{prefix}_json_ok"] = r["ok"]
        for p in ("m1", "m2", "m3"):
            if p == prefix:
                continue
            for suf in ("prompt_tokens", "completion_tokens", "total_tokens", "attempts"):
                row[f"{p}_{suf}"] = 0
            row[f"{p}_cost"] = 0.0
            row[f"{p}_latency_s"] = 0.0
        row["m3_substantive_confirmed_count"] = 0
        row["m3_substantive_flagged_count"] = 0
        append_row(row)
        rows.append(row)
        if serial == sample_serial:
            content = (f"-- Stage ({prefix.upper()} = {model}, {DPI_LLM} DPI) raw reply --\n{r['raw']}\n\n"
                       f"Parsed output: {json.dumps(r['output'], ensure_ascii=False, indent=1)}\n\n"
                       f"Correct per field (lenient vs voter_final.csv): {s}")
            write_stage_sample(serial, items[serial]["crop_llm"], DPI_LLM, stage_label, content)
        print(f"Done {i}/{len(todo)} (serial {serial})")
    errors_log.close()
    n = len(rows)
    ok = sum(1 for r in rows if r[f"{prefix}_json_ok"])
    print(f"---- {label} ({model}) | run '{run_tag}' ----")
    print(f"Voters: {n} | calls returned JSON: {ok}/{n}")
    print(f"Fully correct: {sum(r[f'{prefix}_full_correct'] for r in rows)}/{n}")
    for f in FIELDS:
        print(f"  {f}: {sum(r[f'{prefix}_{f}_correct'] for r in rows)}/{n} correct")
    print(f"Tokens: {sum(r[f'{prefix}_total_tokens'] for r in rows)} | "
          f"Cost: ${round(sum(r[f'{prefix}_cost'] for r in rows), 5)} | "
          f"Latency total: {round(sum(r[f'{prefix}_latency_s'] for r in rows), 1)}s")
    print(f"Saved rows to {RESULTS_CSV}")


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--voters", default="all", help='"all" or e.g. "61-65,70"')
    ap.add_argument("--run-tag", default=time.strftime("run_%Y%m%d_%H%M%S"))
    ap.add_argument("--sample-serial", default=None, help="serial to save full step-by-step outputs for")
    ap.add_argument("--m3-sees-image", action="store_true")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--stage1-only", action="store_true", help="local Tesseract OCR only; no API calls, no cost")
    ap.add_argument("--stage2-only", action="store_true", help="M1 reader only")
    ap.add_argument("--stage3-only", action="store_true", help="M2 reader only")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt for runs > %d voters" % CONFIRM_THRESHOLD)
    args = ap.parse_args()

    ref = load_ref()
    serials = parse_voters_arg(args.voters, ref)
    sample_serial = args.sample_serial or serials[0]
    if sample_serial not in serials:
        sys.exit(f"--sample-serial {sample_serial} is not in the selected --voters set")

    stage_mode = None
    if args.stage2_only:
        stage_mode = ("m1", M1_MODEL, "STAGE 2 ONLY (M1 reader)")
    elif args.stage3_only:
        stage_mode = ("m2", M2_MODEL, "STAGE 3 ONLY (M2 reader)")

    if args.stage1_only:
        done = stage_done(STAGE1_CSV, args.run_tag)
    elif args.stage2_only:
        done = stage_done(STAGE2_CSV, args.run_tag)
    elif stage_mode:
        done = already_done(args.run_tag, [f"{stage_mode[0]}_json_ok"])
    else:
        done = already_done(args.run_tag, ["m1_json_ok", "m2_json_ok", "m3_json_ok"])
    todo = [s for s in serials if s not in done]
    print(f"Voters selected: {len(serials)} | already recorded for run_tag '{args.run_tag}': {len(done)} | remaining: {len(todo)}")

    if not todo:
        print("Nothing to do.")
        return

    if args.stage1_only:
        run_stage1_only(todo, ref, args.run_tag, sample_serial)
        return

    estimate = estimate_stage2_cost if args.stage2_only else estimate_cost
    if args.estimate_only:
        estimate(len(todo))
        return

    if len(todo) > CONFIRM_THRESHOLD and not args.yes:
        estimate(len(todo))
        calls_desc = "1 API call" if stage_mode else "3 API calls (M1, M2, M3)"
        print(f"Re-run with --yes to proceed with {len(todo)} voters (each voter makes {calls_desc}).")
        return

    if args.stage2_only:
        run_stage2_only(todo, ref, args.run_tag, sample_serial)
        return

    if stage_mode:
        run_reader_only(todo, ref, args.run_tag, *stage_mode, sample_serial=sample_serial)
        return

    items = build_items(todo)
    errors_log = open(f"errors_4stage_{args.run_tag}.txt", "a", encoding="utf-8")
    rows = []
    ok_m1 = ok_m2 = ok_m3 = 0
    for i, serial in enumerate(todo, 1):
        row, raw = process_voter(serial, items[serial], ref, args.run_tag, args.m3_sees_image, errors_log)
        append_row(row)
        rows.append(row)
        ok_m1 += int(row["m1_json_ok"])
        ok_m2 += int(row["m2_json_ok"])
        ok_m3 += int(row["m3_json_ok"])
        if serial == sample_serial:
            write_sample(serial, items[serial], raw)
        print(f"Done {i}/{len(todo)} (serial {serial})")
    errors_log.close()

    print(f"---- RUN '{args.run_tag}' ----")
    print(f"Voters processed: {len(rows)} | M1 calls returned JSON: {ok_m1} | M2: {ok_m2} | M3: {ok_m3}")
    agg = append_summary(args.run_tag, serials, rows)
    if agg:
        print(f"Avg M1-vs-M2 deviation: {agg['avg_deviation_pct_m1_vs_m2']}%")
        for prefix in ("ocr", "m1", "m2"):
            print(f"{prefix} overall deviation from truth: {agg[f'{prefix}_overall_deviation_pct']}%")
        print(f"M3 verdicts: identical {agg['m3_verdict_identical_count']} | "
              f"formatting_only {agg['m3_verdict_formatting_only_count']} | substantive {agg['m3_verdict_substantive_count']}")
        print(f"M3 substantive-flag precision: {agg['m3_substantive_flag_precision_pct']}%")
        print(f"Total cost: M1 ${agg['m1_total_cost']} | M2 ${agg['m2_total_cost']} | M3 ${agg['m3_total_cost']}")
    print(f"Saved rows to {RESULTS_CSV}, run summary to {SUMMARY_CSV}, errors (if any) to errors_4stage_{args.run_tag}.txt")


if __name__ == "__main__":
    main()
