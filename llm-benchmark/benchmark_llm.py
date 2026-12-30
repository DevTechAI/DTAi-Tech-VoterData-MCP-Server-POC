import os, io, sys, csv, json, time, base64, re, requests
import pymupdf
from PIL import Image

MODEL = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
DPI = int(sys.argv[3]) if len(sys.argv) > 3 else 100

KEY = "voter_final.csv"          # later: your 120-voter file
PAGES = {5: 61, 6: 91}           # later: {3: 1, 4: 31, 5: 61, 6: 91}
TOP, BOTTOM, LEFT, RIGHT = 0.032, 0.028, 0.02, 0.02
COLS, ROWS = 3, 10
FIELDS = ["elector_name", "relative_name", "house_number", "age", "gender"]
URL = "https://openrouter.ai/api/v1/chat/completions"
HEAD = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}

def strict(s):
    return " ".join(str(s or "").lower().split())

def lenient(s):
    return re.sub(r"[\W_]+", "", str(s or "").lower())

with open(KEY, newline="", encoding="utf-8-sig") as f:
    ref = {x["serial_number"].strip(): x for x in csv.DictReader(f)}

doc = pymupdf.open("source_sample.pdf")
items = []
for page, first in PAGES.items():
    pix = doc[page - 1].get_pixmap(dpi=DPI)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    W, H = img.size
    x0, x1 = int(W * LEFT), int(W * (1 - RIGHT))
    y0, y1 = int(H * TOP), int(H * (1 - BOTTOM))
    cw, ch = (x1 - x0) / COLS, (y1 - y0) / ROWS
    for r in range(ROWS):
        for c in range(COLS):
            serial = str(first + r * 3 + c)
            if serial in ref:
                box = (int(x0 + c * cw), int(y0 + r * ch), int(x0 + (c + 1) * cw), int(y0 + (r + 1) * ch))
                items.append((serial, img.crop(box)))

def stack(imgs, gap=12):
    w = max(i.width for i in imgs)
    h = sum(i.height for i in imgs) + gap * (len(imgs) - 1)
    out = Image.new("RGB", (w, h), "white")
    y = 0
    for i in imgs:
        out.paste(i, (0, y))
        y += i.height + gap
    return out

state = {"reasoning_off": True, "json_mode": True, "retries": 0}

def send(body):
    total = 0.0
    r = None
    for attempt in range(5):
        if state["reasoning_off"]:
            body["reasoning"] = {"enabled": False}
        else:
            body.pop("reasoning", None)
        if state["json_mode"]:
            body["response_format"] = {"type": "json_object"}
        else:
            body.pop("response_format", None)
        t0 = time.time()
        r = requests.post(URL, headers=HEAD, json=body, timeout=240)
        total += time.time() - t0
        if r.status_code == 200:
            return r, total
        low = r.text.lower()
        if r.status_code == 400 and state["reasoning_off"] and "reason" in low:
            state["reasoning_off"] = False
            continue
        if r.status_code == 400 and state["json_mode"] and ("response_format" in low or "json" in low):
            state["json_mode"] = False
            continue
        state["retries"] += 1
        time.sleep(3)
    return r, total

tok = {"prompt": 0, "completion": 0, "reasoning": 0, "total": 0}
cost = lat = 0.0
requests_made = failed = bad_json = bad_count = 0
read = full_s = full_l = 0
fs = {k: 0 for k in FIELDS}
tag = f"{MODEL.replace('/', '_')}_{N}x_{DPI}dpi"
details = open(f"details_bench_{tag}.txt", "w", encoding="utf-8")        # real names: keep private

for g in range(0, len(items), N):
    group = items[g:g + N]
    n = len(group)
    buf = io.BytesIO()
    stack([im for _, im in group]).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    prompt = (f"This image shows {n} voter entr{'y' if n == 1 else 'ies'} from an electoral roll, "
              f"stacked top to bottom. Return ONLY a JSON object of the form {{\"voters\": [ ... ]}} "
              f"with exactly {n} item{'s' if n != 1 else ''}, in the same order as the image. "
              "Each item has keys: serial_number (integer), elector_name, relative_name, house_number, "
              "age (integer), gender (Male, Female or Other). Use an empty string if a value is unreadable. "
              "Do not include voter IDs or any other text.")
    body = {"model": MODEL, "temperature": 0,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]}
    resp, dt = send(body)
    lat += dt
    requests_made += 1
    if resp.status_code != 200:
        failed += 1
        details.write(f"group starting serial {group[0][0]}: HTTP {resp.status_code} {resp.text[:150]}\n")
        continue
    data = resp.json()
    u = data.get("usage", {})
    tok["prompt"] += u.get("prompt_tokens", 0) or 0
    tok["completion"] += u.get("completion_tokens", 0) or 0
    tok["reasoning"] += (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
    tok["total"] += u.get("total_tokens", 0) or 0
    cost += u.get("cost", 0) or 0
    text = (data["choices"][0]["message"].get("content") or "").strip()
    text = text.replace("```json", "").replace("```", "").strip()
    try:
        s, e = text.find("{"), text.rfind("}")
        parsed = json.loads(text[s:e + 1]) if s != -1 else json.loads(text)
        got_list = parsed.get("voters", []) if isinstance(parsed, dict) else parsed
    except Exception:
        bad_json += 1
        details.write(f"group starting serial {group[0][0]}: bad JSON\n")
        continue
    if len(got_list) != n:
        bad_count += 1
        details.write(f"group starting serial {group[0][0]}: asked {n}, got {len(got_list)}\n")
    for i, (serial, _) in enumerate(group):
        if i >= len(got_list):
            continue
        got, truth = got_list[i], ref[serial]
        read += 1
        ok_s = ok_l = True
        for k in FIELDS:
            if strict(got.get(k)) == strict(truth[k]):
                fs[k] += 1
            else:
                ok_s = False
                details.write(f"serial {serial} {k}: got '{got.get(k)}' expected '{truth[k]}'\n")
            if lenient(got.get(k)) != lenient(truth[k]):
                ok_l = False
        full_s += ok_s
        full_l += ok_l
    print(f"Done {min(g + N, len(items))}/{len(items)}")
details.close()

n_all = len(items)
print(f"---- BENCHMARK | {MODEL} | {N} per request | {DPI} DPI ----")
print("Voters read:", read, "of", n_all, "| requests:", requests_made, "| failed:", failed,
      "| bad JSON:", bad_json, "| wrong item counts:", bad_count, "| retries:", state["retries"])
print("Reasoning turned off:", state["reasoning_off"], "| JSON mode used:", state["json_mode"])
print("Tokens: prompt", tok["prompt"], "| completion", tok["completion"],
      "| reasoning", tok["reasoning"], "| total", tok["total"])
print("Tokens per voter:", round(tok["total"] / max(read, 1)))
print("Cost: $", round(cost, 5), "| per voter: $", round(cost / max(read, 1), 6))
if cost == 0 and tok["total"] > 0:
    print("Note: the provider did not report a cost for this model")
print("Latency total:", round(lat, 1), "s | per request:", round(lat / max(requests_made, 1), 1),
      "s | per voter:", round(lat / max(read, 1), 2), "s")
for k in FIELDS:
    print(f"{k}: {fs[k]}/{n_all}")
print(f"Fully correct rows: strict {full_s}/{n_all} | ignoring spaces/punctuation {full_l}/{n_all}")

new = not os.path.exists("results_benchmark.csv")
with open("results_benchmark.csv", "a", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["Model", "Voters per request", "DPI", "Voters in test", "Voters read", "Requests", "Failed requests",
                    "Bad JSON", "Wrong item counts", "Retries", "Reasoning off", "JSON mode",
                    "Prompt tokens", "Completion tokens", "Reasoning tokens", "Total tokens", "Tokens per voter",
                    "Cost USD", "Cost per voter USD", "Latency total s", "Latency per request s", "Latency per voter s"]
                   + [f"{k} correct" for k in FIELDS] + ["Full rows strict", "Full rows lenient", "Full strict %"])
    w.writerow([MODEL, N, DPI, n_all, read, requests_made, failed, bad_json, bad_count, state["retries"],
                state["reasoning_off"], state["json_mode"], tok["prompt"], tok["completion"], tok["reasoning"],
                tok["total"], round(tok["total"] / max(read, 1)), round(cost, 5), round(cost / max(read, 1), 6),
                round(lat, 1), round(lat / max(requests_made, 1), 1), round(lat / max(read, 1), 2)]
               + [fs[k] for k in FIELDS] + [full_s, full_l, round(100 * full_s / n_all)])