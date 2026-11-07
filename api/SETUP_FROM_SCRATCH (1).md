# Setup from scratch

Nothing runs on your laptop at the end. The laptop is only used to deploy and
to retrain.

```
Arduino (USB charger + WiFi)
   │ HTTPS POST every 10s
   ▼
Cloud Run — FastAPI, model, insight, telegram webhook
   │
   ├─► Supabase      stores readings
   ├─► Groq          explains anomalies
   ├─► Telegram      alerts you
   └─◄ Vercel        dashboard reads Supabase
```

**Read the order carefully.** You cannot train a model before you have data,
and you cannot collect data before the API exists. So the API deploys first
with no model, collects for a few hours, then you train and redeploy.

---

## 0. What you need first

| | |
|---|---|
| Google Cloud account | billing enabled — it won't charge at this scale, but Cloud Run refuses to deploy without it |
| Supabase account | free tier |
| Groq API key | console.groq.com/keys |
| Telegram bot | message @BotFather, send `/newbot` |
| gcloud CLI | cloud.google.com/sdk/docs/install |
| Python 3.12 | **not 3.13 or 3.14** — no prebuilt wheels yet |
| Node.js | for the dashboard |
| GitHub account | Vercel deploys from a repo |

After installing gcloud, **close and reopen VS Code** or the terminal won't
find it.

---

## 1. Supabase

New project. Then SQL Editor, run this:

```sql
create table plant_readings (
  id                  bigserial primary key,
  recorded_at         timestamptz not null,
  plant_id            integer     not null,
  ambient_temperature real        not null,
  humidity            real        not null,
  pressure            real,
  sound_level         real,
  is_anomaly          boolean,
  anomaly_score       real,
  anomaly_sensor      text,
  insight             jsonb,
  created_at          timestamptz not null default now()
);

create index plant_readings_recorded_at_idx
  on plant_readings (plant_id, recorded_at desc);

alter table plant_readings enable row level security;

-- The API writes with the service_role key, which bypasses RLS. This policy
-- only affects the browser: read, nothing else.
create policy "anon can read" on plant_readings
  for select to anon using (true);
```

From **Settings → API** copy three things and keep them somewhere:

- Project URL
- **service_role** key — server only, never in the browser
- **anon** key — browser only

They look nearly identical. Mixing them up is the most common setup error.

---

## 2. Folder structure

```
SenseCube/
  api/
    Dockerfile
    requirements.txt
    main.py
    insight.py
    telegram.py
    setup_model.py
  dashboard/          Vite project, created in step 8
  sketches/
    sensor_node.ino
```

Copy `main.py`, `insight.py`, `telegram.py`, `setup_model.py` and
`sensor_node.ino` from the files I gave you.

---

## 3. Create `api/Dockerfile`

New file, named exactly `Dockerfile`, no extension:

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Cloud Run picks the port and passes it as $PORT. A hardcoded 8000 fails the
# health check and the deploy silently rolls back.
ENV PORT=8080
CMD exec uvicorn main:app --host 0.0.0.0 --port $PORT
```

## 4. Create `api/requirements.txt`

```
fastapi==0.115.0
uvicorn[standard]==0.30.6
pydantic==2.9.2
supabase==2.7.4
python-dotenv==1.0.1
joblib==1.4.2
numpy==2.1.1
requests==2.32.3
scikit-learn==1.5.2
```

No pandas. Its compiled files get blocked by Windows Application Control on
some machines, and numpy covers everything this project needed.

## 5. Create `api/.dockerignore`

```
.venv
__pycache__
*.pyc
.env
*.csv
```

---

## 6. Deploy the API — no model yet

```powershell
cd api
gcloud auth login
gcloud config set project YOUR_PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com
```

Then, all on one line, with your real values:

```powershell
gcloud run deploy sensecube --source . --region asia-southeast1 --allow-unauthenticated --memory 1Gi --min-instances 1 --set-env-vars "SUPABASE_URL=https://xxxx.supabase.co,SUPABASE_SERVICE_KEY=eyJ...,DEVICE_KEY=pick-a-password,GROQ_API_KEY=gsk_...,GROQ_MODEL=openai/gpt-oss-20b,TELEGRAM_TOKEN=123:AAE...,TELEGRAM_CHAT_ID=987654321,TELEGRAM_SECRET=pick-a-long-random-string,ALLOWED_ORIGINS=*"
```

Takes 3–5 minutes. **Write down the URL it prints.**

| Flag | Why |
|---|---|
| `--allow-unauthenticated` | without it everyone gets 403 |
| `--memory 1Gi` | scikit-learn won't fit in the 512Mi default |
| `--min-instances 1` | no 20-second cold start on first click |

**Check:** open `https://YOUR-URL/health`. It should respond, saying no model
is loaded. That's correct for now.

---

## 7. Flash the Arduino

Arduino IDE → Library Manager, install:

- Adafruit BME680 Library (take the Unified Sensor dependency too)
- ArduinoHttpClient
- ArduinoJson

Edit four lines in `sensor_node.ino`:

```cpp
const char WIFI_SSID[]  = "your-ssid";
const char WIFI_PASS[]  = "your-password";
const char SERVER[]     = "sensecube-xxxxx-as.a.run.app";  // hostname only
const char DEVICE_KEY[] = "pick-a-password";               // match step 6
```

`SERVER` is the hostname only — no `https://`, no trailing path.

Upload. Serial Monitor at **115200**.

**Check:** you should see `POST 201`. Then check Supabase → Table Editor →
`plant_readings` for rows with pressure and sound filled in.

| You see | Means |
|---|---|
| `POST 201` | working |
| `POST 401` | `DEVICE_KEY` doesn't match |
| `POST 422` | a value out of range — check pressure is ~1013, not ~101300 |
| hangs connecting | WiFi credentials, or 5GHz network (the R4 is 2.4GHz only) |
| TLS failure | Tools → Firmware Updater, close Serial Monitor first |

Now unplug from the laptop and put it on a USB wall charger. It keeps posting.

---

## 8. Collect, then train

**Leave it running at least 3 hours under normal conditions.** Whatever
happens in this window becomes "normal" to the model, so don't test by
shouting at it during this time.

On your laptop:

```powershell
cd api
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create `api/.env` with the same values you passed to Cloud Run — `setup_model`
reads Supabase directly:

```
SUPABASE_URL=https://xxxx.supabase.co
SUPABASE_SERVICE_KEY=eyJ...
```

Check what you've got:

```powershell
python setup_model.py --check
```

When it says "Enough to train":

```powershell
python setup_model.py --hours 3
```

That writes `plant_1_isolation_forest.pkl` and `baselines.json` into `api/`.
Sanity-check the printed ranges — temperature around 24–31, pressure around
1005–1015 for Singapore. If they look wrong, your data is wrong.

**Redeploy to push them up:**

```powershell
gcloud run deploy sensecube --source . --region asia-southeast1
```

**Check:** `/health` should now name the model. Clap near the mic and watch for
an anomaly within a few readings.

---

## 9. Telegram

One command, once:

```powershell
curl "https://api.telegram.org/bot<YOUR_TOKEN>/setWebhook?url=https://YOUR-URL/telegram/YOUR_TELEGRAM_SECRET"
```

`YOUR_TELEGRAM_SECRET` is whatever you set in step 6. It's what stops strangers
posting fake commands.

**Check:** message your bot `/status`. It should reply with the latest reading.

Note: `TELEGRAM_CHAT_ID` is **not** the number before the colon in your token —
that's the bot itself. Message your bot, then read `chat.id` from
`https://api.telegram.org/bot<TOKEN>/getUpdates`.

---

## 10. Dashboard on Vercel

Create the project if you haven't:

```powershell
npm create vite@latest dashboard -- --template react-ts
cd dashboard
npm install
npm install @supabase/supabase-js
```

Copy in `src/` and `public/terrarium.png` from the files I gave you. Then in
`src/main.tsx`:

```tsx
import { createRoot } from "react-dom/client";
import { Dashboard } from "./Dashboard";
createRoot(document.getElementById("root")!).render(<Dashboard />);
```

Named import with braces — the component is `export const`.

Push to GitHub. In Vercel: New Project → import the repo. Before deploying, add
under Environment Variables:

```
VITE_SUPABASE_URL        https://xxxx.supabase.co
VITE_SUPABASE_ANON_KEY   eyJ...        (anon, NOT service_role)
VITE_API_URL             https://YOUR-RUN-URL
```

Deploy. **Check:** the dashboard loads and shows readings.

---

## 11. Fix CORS

Your Vercel URL only exists now, so go back and lock it down:

```powershell
gcloud run services update sensecube --region asia-southeast1 --update-env-vars "ALLOWED_ORIGINS=https://your-app.vercel.app"
```

**Check:** send a message in the dashboard's chat panel. If charts work but
chat fails, this step is why.

---

## Final checklist

- [ ] `/health` names the model
- [ ] Arduino prints `POST 201` on wall power
- [ ] New rows appearing in Supabase
- [ ] Dashboard shows live readings
- [ ] Chat panel replies
- [ ] `/status` in Telegram replies
- [ ] Clapping produces an anomaly and a Telegram alert

---

## Afterwards

**Retrain** — whenever the environment changes, or if it flags too much:

```powershell
cd api
.venv\Scripts\activate
python setup_model.py --hours 24
gcloud run deploy sensecube --source . --region asia-southeast1
```

Too many anomalies: `--contamination 0.05`. Too few: `--contamination 0.01`.

**Save money** once judging is over:

```powershell
gcloud run services update sensecube --min-instances 0 --region asia-southeast1
```

---

## When something breaks

**Deploy fails.** `gcloud run services logs read sensecube --region asia-southeast1 --limit 50` prints the real traceback. Usually a missing file or a missing env var.

**Container won't start.** The port. Cloud Run sets `$PORT`; a hardcoded 8000 fails the health check.

**Dashboard blank.** DevTools → Console. `supabaseUrl is required` means the Vercel env vars aren't set, or you deployed before adding them — redeploy after adding.

**401 from Supabase in the browser.** You used the service_role key instead of anon.

**Everything works except chat.** CORS. Step 11.

**No Telegram alerts.** Alerts only fire on the first anomaly of a run, or every 30 minutes while one continues. That's deliberate. `/status` always works on demand.
