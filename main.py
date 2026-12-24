from fastapi import FastAPI, Form, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import httpx
import logging
import os
import sys
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlparse
import json
import numpy as np
from PIL import Image
import onnxruntime as ort
import io
import time
import re
import random
import asyncio
import threading
import hmac
import hashlib
import base64
import secrets
import datetime
import urllib.parse
import functools
from bs4 import BeautifulSoup


class GatewayRequestError(Exception):
    pass


def with_gateway_retries(max_retries: int = 3):
    """No-op decorator — AWS gateway removed. Kept so endpoint decorators don't break."""
    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                return await func(*args, **kwargs)
            except GatewayRequestError:
                raise HTTPException(
                    status_code=503,
                    detail="University ERP portal is down or under maintenance. Please try again later."
                )
        return wrapper
    return decorator

# Optional MongoDB (observatory & latency telemetry). Falls back to in-memory if unavailable.
try:
    from pymongo import MongoClient, ASCENDING
    from pymongo.errors import DuplicateKeyError
    _pymongo_available = True
except ImportError:
    _pymongo_available = False
    logger = logging.getLogger(__name__)
    logger.warning("pymongo not installed — latency observatory will use in-memory store.")

# ------------------ LOGGING WITH TIME SEEDS & FILE PERSISTENCE ------------------
log_format_string = "%(asctime)s.%(munit)s [%(levelname)s] %(message)s"
log_date_format = "%Y-%m-%d %H:%M:%S"

log_formatter = logging.Formatter(fmt=log_format_string, datefmt=log_date_format)

console_handler = logging.StreamHandler()
console_handler.setFormatter(log_formatter)

_log_handlers = [console_handler]
try:
    os.makedirs("logs", exist_ok=True)
    file_handler = logging.FileHandler("logs/production_api.log", mode="a", encoding="utf-8")
    file_handler.setFormatter(log_formatter)
    _log_handlers.append(file_handler)
except OSError as log_err:
    # Never let log-file permissions kill the app (e.g. a root-owned Docker
    # bind mount) — degrade to console-only logging instead.
    print(f"[WARN] Log file unavailable, console-only logging: {log_err}")

logging.basicConfig(
    level=logging.INFO,
    handlers=_log_handlers
)

old_factory = logging.getLogRecordFactory()
def record_factory(*args, **kwargs):
    record = old_factory(*args, **kwargs)
    record.munit = f"{int(record.msecs):03d}"
    return record
logging.setLogRecordFactory(record_factory)

logger = logging.getLogger(__name__)

# ------------------ CAPTCHA SOLVER INIT ------------------
try:
    with open("model/crnn.json", "r") as f:
        _captcha_meta = json.load(f)
    _captcha_alphabet = _captcha_meta["alphabet"]
    _captcha_img_w = _captcha_meta["img_w"]
    _captcha_img_h = _captcha_meta["img_h"]
    _captcha_session = ort.InferenceSession("model/crnn.onnx")
except Exception as e:
    logger.error(f"Warning: Failed to load captcha model: {e}")

def solve_captcha(image_bytes: bytes) -> str:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    img = img.resize((_captcha_img_w, _captcha_img_h))
    alpha = np.array(img)[:, :, 3].astype(np.float32) / 255.0
    tensor = alpha[np.newaxis, np.newaxis, :, :]
    ort_inputs = {_captcha_session.get_inputs()[0].name: tensor}
    logits = _captcha_session.run(None, ort_inputs)[0][0]
    T, C = logits.shape
    out = []
    last = -1
    for t in range(T):
        best = int(np.argmax(logits[t]))
        if best != last and best != 0:
            out.append(_captcha_alphabet[best - 1])
        last = best
    return "".join(out)

# ------------------ STRUCTURAL STATICS (BROWSER FINGERPRINT) ------------------
BASE_URL = os.environ.get("ERP_BASE_URL", "https://newerp.kluniversity.in")

CHROME_VERSIONS = ["124.0.0.0", "125.0.0.0", "126.0.0.0"]
SELECTED_VERSION = random.choice(CHROME_VERSIONS)

DEFAULT_HEADERS = {
    "User-Agent": f"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/{SELECTED_VERSION} Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
    "Accept-Language": "en-IN,en-GB;q=0.9,en-US;q=0.8",
    "Accept-Encoding": "gzip, deflate, br, zstd",
    "Connection": "keep-alive",
    "Cache-Control": "max-age=0",
    "Sec-Ch-Ua": f'"Google Chrome";v="{SELECTED_VERSION.split(".")[0]}", "Chromium";v="{SELECTED_VERSION.split(".")[0]}", "Not-A.Brand";v="99"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": '"Windows"',
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1"
}

def get_gateway_endpoints() -> list[str]:
    return []


async def log_rate_limit(response: httpx.Response):
    if response.status_code == 429:
        logger.warning(f"[RATE_LIMIT] status=429 url={response.url}")


def make_erp_client(http2: bool = False, **overrides) -> httpx.AsyncClient:
    """Direct connection to the ERP — no AWS gateway needed."""
    options = dict(
        headers=DEFAULT_HEADERS,
        verify=False,
        event_hooks={"response": [log_rate_limit]},
        timeout=30.0,
    )
    options.update(overrides)
    return httpx.AsyncClient(**options)

# ------------------ GLOBAL CONNECTION LIFESPAN ------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _main_asyncio_loop
    try:
        _main_asyncio_loop = asyncio.get_running_loop()
    except Exception:
        pass
    logger.info("FastAPI app starting (direct ERP connection, no AWS gateway)...")
    rooms_task = None
    if _room_sched_col is not None and ROOMS_ERP_USER and ROOMS_ERP_PASS:
        rooms_task = asyncio.create_task(_room_schedule_loop())
        logger.info(f"[ROOMS] schedule refresh every {ROOMS_REFRESH_HOURS:g}h for {', '.join(ROOMS_CAMPUSES)}")
    else:
        logger.info("[ROOMS] schedule refresh is off (needs MongoDB plus ROOMS_ERP_USER and ROOMS_ERP_PASS)")
    yield
    if rooms_task:
        rooms_task.cancel()
    logger.info("App stopped.")

app = FastAPI(title="TimeTable & Attendance Backend", version="8.0.0", lifespan=lifespan)

# ------------------ CORS ------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Session-ID"],
)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    body = await request.body()
    logger.error(f"422 Validation Error on {request.url.path}. Body: {body.decode('utf-8', 'ignore')}. Errors: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={
            "success": False,
            "message": "App version outdated. Please clear cache and refresh the page to update.",
            "detail": "App version outdated. Please clear cache and refresh the page to update."
        },
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "*",
            "Access-Control-Allow-Headers": "*",
        }
    )

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"500 Internal Error on {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "detail": f"Internal server fault: {str(exc)}",
            "message": "Temporary server error. Please try again."
        },
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "*",
            "Access-Control-Allow-Headers": "*",
        }
    )

# ------------------ HEALTH ------------------
@app.get("/")
def health():
    return {
        "message": "Backend running high-speed concurrent loops",
        "status": "healthy",
    }


# ------------------ UTILS ------------------
def _safe_raise_for_status(response: httpx.Response):
    """Like raise_for_status() but handles 302-to-login as 401 instead of crashing.
    httpx 0.27+ raises HTTPStatusError on 3xx redirects."""
    if response.status_code in (301, 302, 303) or is_login_failed(response):
        raise HTTPException(status_code=401, detail="ERP session expired. Please re-login.")
    if response.status_code >= 400:
        response.raise_for_status()


def is_login_failed(response: httpx.Response) -> bool:
    url_str = str(response.url)
    if "site%2Flogin" in url_str or "site/login" in url_str:
        return True
    if "LoginForm[username]" in response.text or "LoginForm[password]" in response.text:
        return True
    if "<h4" in response.text and "Login" in response.text:
        return True
    return False

def extract_csrf(html: str) -> str:
    m = re.search(r'name="csrf-token"\s+content="([^"]+)"', html)
    if m:
        return m.group(1)
    m = re.search(r'<input[^>]+name="_csrf"[^>]+value="([^"]+)"', html)
    if m:
        return m.group(1)
    m = re.search(r'<input[^>]+value="([^"]+)"[^>]+name="_csrf"', html)
    if m:
        return m.group(1)
    return ""

def collect_cookies(response: httpx.Response, base: dict) -> dict:
    merged = dict(base)
    for header_val in response.headers.get_list("set-cookie"):
        part = header_val.split(";")[0].strip()
        if "=" in part:
            k, v = part.split("=", 1)
            merged[k.strip()] = v.strip()
    return merged

async def _follow_redirects_collecting_cookies(
    client: httpx.AsyncClient, method: str, url: str, step_cookies: dict, timeout: int = 30, **kwargs
) -> tuple[httpx.Response, dict]:
    current_url = url
    current_cookies = dict(step_cookies)
    max_redirects = 10

    for _ in range(max_redirects):
        client.cookies.clear()  # only send the explicit dict; a stale Set-Cookie in the jar would be sent first and PHP uses the first duplicate
        if method == "POST":
            resp = await client.post(
                current_url, cookies=current_cookies,
                follow_redirects=False, timeout=timeout, **kwargs
            )
        else:
            resp = await client.get(
                current_url, cookies=current_cookies,
                follow_redirects=False, timeout=timeout, **kwargs
            )

        current_cookies = collect_cookies(resp, current_cookies)

        if resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("location", "")
            if not location:
                break
            if location.startswith("/"):
                parsed = urlparse(current_url)
                location = f"{parsed.scheme}://{parsed.netloc}{location}"
            elif not location.startswith("http"):
                location = BASE_URL + "/" + location

            # Normalise scheme in case the ERP emits absolute http:// redirect targets.
            # (covers newerp and erp alike)
            location = re.sub(r"^http://([a-z0-9.-]*kluniversity\.in)(:443)?", r"https://\1", location)

            current_url = location
            method = "GET"
            kwargs = {}
        else:
            return resp, current_cookies

    return resp, current_cookies

# ------------------ AUTO LOGIN (RATE-LIMIT-FRIENDLY ENGINE) ------------------
LOGIN_MAX_CAPTCHA_ATTEMPTS = int(os.environ.get("LOGIN_MAX_CAPTCHA_ATTEMPTS", "3"))
LOGIN_RETRY_PAUSE = float(os.environ.get("LOGIN_RETRY_PAUSE", "0.3"))  # seconds between captcha attempts; 0 = none
LOGIN_COOLDOWN_SECONDS = int(os.environ.get("LOGIN_COOLDOWN_SECONDS", "60"))
LOGIN_MEMO_SECONDS = float(os.environ.get("LOGIN_MEMO_SECONDS", "10"))
LOGIN_MAX_PARALLEL = int(os.environ.get("LOGIN_MAX_PARALLEL", "64"))

_login_cooldown_until = 0.0
_login_inflight: dict = {}
_login_memo: dict = {}
_login_sema: asyncio.Semaphore | None = None


def _get_login_sema() -> asyncio.Semaphore:
    global _login_sema
    if _login_sema is None:
        _login_sema = asyncio.Semaphore(LOGIN_MAX_PARALLEL)
    return _login_sema


def _raise_login_rate_limited(retry_after: int | None = None):
    retry_after = int(retry_after or LOGIN_COOLDOWN_SECONDS)
    raise HTTPException(
        status_code=429,
        detail=f"The ERP is rate-limiting logins. Please try again in {retry_after} seconds.",
        headers={"Retry-After": str(retry_after)},
    )


def _login_step_ok(res: httpx.Response, step: str, username: str, attempt: int):
    global _login_cooldown_until
    logger.info(f"[LOGIN] user={username} attempt={attempt} step={step} status={res.status_code}")
    if res.status_code == 429:
        _login_cooldown_until = time.time() + LOGIN_COOLDOWN_SECONDS
        logger.warning(f"[LOGIN] 429 at step={step} - login cool-down {LOGIN_COOLDOWN_SECONDS}s")
        _raise_login_rate_limited()
    res.raise_for_status()


def _captcha_url_from(html: str, base: str = BASE_URL) -> str | None:
    m = re.search(r'src="([^"]*?r=site%2Fcaptcha[^"]*?)"', html)
    return base + m.group(1).replace("&amp;", "&") if m else None


FRIEND_HEADERS = {
    "User-Agent": DEFAULT_HEADERS["User-Agent"],
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
_ONE_SOCKET = httpx.Limits(max_connections=1, max_keepalive_connections=1, keepalive_expiry=30.0)


def _new_login_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers=FRIEND_HEADERS, limits=_ONE_SOCKET, verify=False,
        event_hooks={"response": [log_rate_limit]}, timeout=30.0,
    )


def _hidden_inputs(html: str) -> dict:
    return {
        i["name"]: i.get("value", "")
        for i in BeautifulSoup(html, "lxml").find_all("input", attrs={"type": "hidden"})
        if i.get("name")
    }


async def _login_once(client: httpx.AsyncClient, username: str, password: str, attempt: int, base: str = BASE_URL):
    login_url = f"{base}/index.php?r=site%2Flogin"

    res, cookies = await _follow_redirects_collecting_cookies(client, "GET", login_url, {})
    _login_step_ok(res, "page", username, attempt)
    hidden = _hidden_inputs(res.text)
    csrf = hidden.get("_csrf") or extract_csrf(res.text)
    if not csrf:
        raise Exception("CSRF token not found on login page.")
    captcha_url = _captcha_url_from(res.text, base) or f"{base}/index.php?r=site%2Fcaptcha&v={int(time.time() * 1000)}"

    cap, cookies = await _follow_redirects_collecting_cookies(
        client, "GET", captcha_url, cookies, headers={"Referer": login_url}
    )
    _login_step_ok(cap, "captcha", username, attempt)
    captcha_text = (await asyncio.to_thread(solve_captcha, cap.content)).strip()
    logger.info(f"[LOGIN] Captcha solved: {captcha_text}")

    payload = dict(hidden)
    payload.update({
        "_csrf": csrf,
        "LoginForm[username]": username,
        "LoginForm[password]": password,
        "LoginForm[captcha]": captcha_text,
        "LoginForm[qr_code]": "123456",
        "login-button": "",
        "yt0": "Login",
    })
    response, final_cookies = await _follow_redirects_collecting_cookies(
        client, "POST", login_url, cookies, data=payload,
        headers={
            "Referer": login_url,
            "X-Requested-With": "XMLHttpRequest",
            "X-CSRF-Token": csrf,
            "X-PJAX": "true",
            "X-PJAX-Container": "#login-jax",
        },
    )
    pjax_target = response.headers.get("x-pjax-url")
    if response.status_code in (301, 302, 303) and not response.headers.get("location") and pjax_target:
        logger.info(f"[LOGIN] user={username} attempt={attempt} step=login_post status={response.status_code} (pjax redirect)")
        response, final_cookies = await _follow_redirects_collecting_cookies(client, "GET", pjax_target, final_cookies)
        _login_step_ok(response, "dashboard", username, attempt)
    else:
        _login_step_ok(response, "login_post", username, attempt)
    return response, final_cookies, captcha_text, cap.content




async def _login_worker(username: str, password: str, base: str = BASE_URL) -> tuple[httpx.Response, dict]:
    async with _get_login_sema():
        async with _new_login_client() as client:
            for attempt in range(1, LOGIN_MAX_CAPTCHA_ATTEMPTS + 1):
                response, cookies, captcha_text, captcha_bytes = await _login_once(client, username, password, attempt, base)
                if not is_login_failed(response):
                    return response, cookies

                blocks = " ".join(
                    h.get_text(" ", strip=True) for h in BeautifulSoup(response.text, "lxml").select(".help-block")
                ).lower()
                captcha_bad = "verification code is incorrect" in blocks
                creds_bad = "incorrect username or password" in blocks
                if creds_bad:
                    logger.warning(f"[LOGIN] user={username} rejected: wrong username or password (no retry)")
                    raise HTTPException(status_code=401, detail="Incorrect username or password.")

                logger.warning(f"[LOGIN] user={username} attempt={attempt} rejected (captcha_bad={captcha_bad}). "
                               f"{'Retrying with a fresh captcha.' if attempt < LOGIN_MAX_CAPTCHA_ATTEMPTS else 'Giving up.'}")
                if attempt < LOGIN_MAX_CAPTCHA_ATTEMPTS:
                    await asyncio.sleep(LOGIN_RETRY_PAUSE)
    raise HTTPException(status_code=401, detail="Invalid credentials or captcha timeout.")


def _with_seed(cookies: dict, seed_cookies: dict) -> dict:
    cookies = dict(cookies)
    for key in ("kl_erp_device_id", "SERVERID"):
        if key not in cookies and key in (seed_cookies or {}):
            cookies[key] = seed_cookies[key]
    return cookies


async def auto_login(client: httpx.AsyncClient, username: str, password: str, seed_cookies: dict) -> tuple[httpx.Response, dict]:
    """Rate-limit-friendly login. `client` is ignored — each login gets its own single-IP client."""
    key = (username.strip(), hashlib.sha256(password.encode("utf-8")).hexdigest())
    now = time.time()

    memo = _login_memo.get(key)
    if memo and now - memo[0] < LOGIN_MEMO_SECONDS:
        logger.info(f"[LOGIN] user={username} reusing the login done {now - memo[0]:.1f}s ago")
        return memo[1], _with_seed(memo[2], seed_cookies)

    task = _login_inflight.get(key)
    if task is None:
        if now < _login_cooldown_until:
            _raise_login_rate_limited(int(_login_cooldown_until - now) + 1)
        logger.info(f"[LOGIN] Running thread-isolated ONNX auto-login for user={username}")
        task = asyncio.ensure_future(_login_worker(username, password))
        _login_inflight[key] = task
        task.add_done_callback(lambda _t, _k=key: _login_inflight.pop(_k, None))
    else:
        logger.info(f"[LOGIN] user={username} joining the login already in progress")

    response, cookies = await asyncio.shield(task)
    _login_memo[key] = (time.time(), response, cookies)
    if len(_login_memo) > 500:
        for old_key in [k for k, v in _login_memo.items() if time.time() - v[0] > LOGIN_MEMO_SECONDS]:
            _login_memo.pop(old_key, None)
    return response, _with_seed(cookies, seed_cookies)

def build_register_url(base_url: str, href: str) -> str | None:
    try:
        full_relative_path = href.split(base_url)[-1]
        register_url_segment = full_relative_path.split('?r=')[-1]
        r_param_end = register_url_segment.find('&')
        if r_param_end != -1:
            r_path = unquote(register_url_segment[:r_param_end])
            params_raw = register_url_segment[r_param_end:]
            return f"{base_url}/index.php?r={r_path}{params_raw}"
        return f"{base_url}/index.php?r={unquote(register_url_segment)}"
    except Exception as e:
        logger.error(f"[REGISTER_URL] Reconstruct error: {e}")
        return None



# ------------------ LOGIN ENDPOINT ------------------
@app.post("/login")
@with_gateway_retries(max_retries=3)
async def login(username: str = Form(...), password: str = Form(...)):
    try:
        async with make_erp_client() as client:
            login_response = None
            fresh_cookies = {}
            for attempt in range(3):
                if attempt > 0:
                    sleep_time = random.uniform(1.0, 2.5)
                    logger.info(f"[LOGIN] Backoff waiting {sleep_time:.2f}s before retry context split...")
                    await asyncio.sleep(sleep_time)
                login_response, fresh_cookies = await auto_login(client, username, password, seed_cookies={})
                if not is_login_failed(login_response):
                    break
                logger.warning(f"[LOGIN] Attempt {attempt+1} rejected. Retrying captcha.")
            else:
                raise HTTPException(status_code=401, detail="Invalid credentials or captcha timeout.")

            fresh_csrf = extract_csrf(login_response.text)
            return {
                "success": True,
                "message": "Cookies generated successfully.",
                "cookies": {
                    "PHPSESSID": fresh_cookies.get("PHPSESSID"),
                    "kl_erp_device_id": fresh_cookies.get("kl_erp_device_id"),
                    "SERVERID": fresh_cookies.get("SERVERID", "erp3"),
                    "_csrf_token": fresh_csrf,
                    "_csrf": fresh_csrf
                }
            }
    except HTTPException:
        raise
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError, httpx.TimeoutException, httpx.ProxyError, httpx.HTTPStatusError) as net_err:
        if isinstance(net_err, httpx.HTTPStatusError) and net_err.response.status_code not in (502, 503):
            raise
        logger.error(f"[NETWORK REJECTION] /login - University gateway down: {net_err}")
        raise HTTPException(status_code=502, detail="ERP request failed")
    except Exception as e:
        logger.error(f"[LOGIN_ROUTE] Exception: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal processing fault during authorization sync.")

# ------------------ FETCH ATTENDANCE ------------------
@app.post("/fetch-attendance")
@with_gateway_retries(max_retries=3)
async def fetch_attendance_summary(
    username: str = Form(...),
    password: str = Form(...),
    php_sess_id: str = Form(default=""),
    csrf_cookie: str = Form(default=""),
    device_id: str = Form(default=""),
    server_id: str = Form(default="erp3"),
    academic_year_code: str = Form(...),
    semester_id: str = Form(...)
):
    start_time = time.time()
    cookie_jar = {
        "_csrf": unquote(csrf_cookie) if csrf_cookie else "",
        "PHPSESSID": php_sess_id,
        "kl_erp_device_id": unquote(device_id) if device_id else "",
        "SERVERID": server_id
    }
    attendance_url = f"{BASE_URL}/index.php?r=studentattendance%2Fstudentdailyattendance%2Fcourselist"

    def _make_payload(csrf: str) -> dict:
        return {
            "_csrf": csrf,
            "DynamicModel[academicyear]": academic_year_code,
            "DynamicModel[semesterid]": semester_id,
        }

    try:
        async with make_erp_client() as client:

            if not php_sess_id or not csrf_cookie:
                logger.info(f"[ATTENDANCE] No session cookies — running cold-start auto-login for {username}")
                for attempt in range(3):
                    if attempt > 0:
                        sleep_time = random.uniform(1.0, 2.5)
                        logger.info(f"[LOGIN] Backoff waiting {sleep_time:.2f}s before retry...")
                        await asyncio.sleep(sleep_time)
                    login_response, cookie_jar = await auto_login(client, username, password, seed_cookies={})
                    if not is_login_failed(login_response):
                        break
                else:
                    raise HTTPException(status_code=401, detail="Cold-start login failed. Check credentials.")
                php_sess_id = cookie_jar.get("PHPSESSID", "")
                page_csrf = extract_csrf(login_response.text)
            else:
                attendance_landing = f"{BASE_URL}/index.php?r=studentattendance%2Fstudentdailyattendance"
                logger.info(f"[ATTENDANCE] GET landing page for fresh CSRF (PHPSESSID={php_sess_id[:6]}...)")
                get_response, cookie_jar = await _follow_redirects_collecting_cookies(
                    client, "GET", attendance_landing, cookie_jar, timeout=15
                )

                if is_login_failed(get_response):
                    logger.warning("[ATTENDANCE] Session expired on GET. Running auto-healer...")
                    for attempt in range(3):
                        if attempt > 0:
                            await asyncio.sleep(random.uniform(1.0, 2.0))
                        login_response, cookie_jar = await auto_login(client, username, password, seed_cookies=cookie_jar)
                        if not is_login_failed(login_response):
                            break
                    else:
                        raise HTTPException(status_code=401, detail="ERP system rejected fallback login.")
                    page_csrf = extract_csrf(login_response.text)
                else:
                    page_csrf = extract_csrf(get_response.text)

            if not page_csrf:
                raise HTTPException(status_code=500, detail="Could not extract CSRF token from attendance page.")

            logger.info(f"[ATTENDANCE] Fresh CSRF extracted. Submitting POST to courselist...")

            post_response, cookie_jar = await _follow_redirects_collecting_cookies(
                client, "POST", attendance_url, cookie_jar, timeout=15,
                data=_make_payload(page_csrf)
            )

            if is_login_failed(post_response):
                logger.warning("[ATTENDANCE] Session expired on POST. Running auto-healer...")
                for attempt in range(3):
                    if attempt > 0:
                        await asyncio.sleep(random.uniform(1.0, 2.0))
                    login_response, cookie_jar = await auto_login(client, username, password, seed_cookies=cookie_jar)
                    if not is_login_failed(login_response):
                        break
                else:
                    raise HTTPException(status_code=401, detail="ERP system rejected fallback login.")

                page_csrf = extract_csrf(login_response.text)
                if not page_csrf:
                    raise HTTPException(status_code=500, detail="Could not reconcile session CSRF signatures.")

                post_response, cookie_jar = await _follow_redirects_collecting_cookies(
                    client, "POST", attendance_url, cookie_jar, timeout=15,
                    data=_make_payload(page_csrf)
                )

            _safe_raise_for_status(post_response)
            html_content = post_response.text

        table_match = re.search(r'<table.*?>(.*?)</table>', html_content, re.DOTALL | re.IGNORECASE)
        if not table_match:
            raise ValueError("Attendance table layout structure unverified.")

        table_body = table_match.group(1)
        tbody_match = re.search(r'<tbody.*?>(.*?)</tbody>', table_body, re.DOTALL | re.IGNORECASE)
        if not tbody_match:
            return {"success": True, "attendance": [], "message": "Attendance arrays are empty."}

        raw_rows = re.findall(r'<tr.*?>(.*?)</tr>', tbody_match.group(1), re.DOTALL | re.IGNORECASE)
        attendance_data = []

        for row in raw_rows:
            cells = re.findall(r'<td.*?>(.*?)</td>', row, re.DOTALL | re.IGNORECASE)
            if not cells or len(cells) < 14:
                continue
            href_match = re.search(r'href=["\'](.*?)["\']', cells[13], re.IGNORECASE)
            raw_href = href_match.group(1) if href_match else None
            clean_href = raw_href.replace("&amp;", "&") if raw_href else None

            attendance_data.append({
                "index": re.sub(r'<.*?>', '', cells[0]).strip(),
                "course_code": re.sub(r'<.*?>', '', cells[1]).strip(),
                "course_name": re.sub(r'<.*?>', '', cells[2]).strip(),
                "type": re.sub(r'<.*?>', '', cells[3]).strip(),
                "section": re.sub(r'<.*?>', '', cells[4]).strip(),
                "academic_year": re.sub(r'<.*?>', '', cells[5]).strip(),
                "semester": re.sub(r'<.*?>', '', cells[6]).strip(),
                "conducted": re.sub(r'<.*?>', '', cells[8]).strip(),
                "attended": re.sub(r'<.*?>', '', cells[9]).strip(),
                "absent": re.sub(r'<.*?>', '', cells[10]).strip(),
                "tcbr": re.sub(r'<.*?>', '', cells[11]).strip(),
                "percentage": re.sub(r'<.*?>', '', cells[12]).strip(),
                "register_href": clean_href
            })

        updated_session_id = cookie_jar.get("PHPSESSID")
        has_refreshed = updated_session_id != php_sess_id
        final_csrf = cookie_jar.get("_csrf", page_csrf)

        logger.info(f"[ATTENDANCE] Fetch loop successful. Refreshed Status: {has_refreshed} in {time.time() - start_time:.3f}s")
        record_latency("attendance", (time.time() - start_time) * 1000.0, 200)
        return {
            "success": True,
            "session_refreshed": has_refreshed,
            "cookies": {
                "PHPSESSID": updated_session_id,
                "kl_erp_device_id": cookie_jar.get("kl_erp_device_id", device_id),
                "SERVERID": cookie_jar.get("SERVERID", server_id),
                "_csrf_token": final_csrf,
                "_csrf": final_csrf
            },
            "attendance": attendance_data
        }
    except HTTPException:
        raise
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError, httpx.TimeoutException, httpx.ProxyError, httpx.HTTPStatusError) as net_err:
        if isinstance(net_err, httpx.HTTPStatusError) and net_err.response.status_code not in (502, 503):
            raise
        logger.error(f"[NETWORK REJECTION] /fetch-attendance - University gateway down: {net_err}")
        raise HTTPException(status_code=502, detail="ERP request failed")
    except Exception as e:
        logger.error(f"[ATTENDANCE] Crash: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

# ------------------ FETCH REGISTER DETAILS ------------------
@app.post("/fetch-register-detail")
@with_gateway_retries(max_retries=3)
async def fetch_register_details(
    username: str = Form(...),
    password: str = Form(...),
    php_sess_id: str = Form(default=""),
    csrf_cookie: str = Form(default=""),
    device_id: str = Form(default=""),
    server_id: str = Form(default="erp3"),
    register_href: str = Form(...)
):
    start_time = time.time()
    register_url = build_register_url(BASE_URL, register_href)
    if not register_url:
        raise HTTPException(status_code=400, detail="Target path failure.")

    cookie_jar = {
        "_csrf": unquote(csrf_cookie) if csrf_cookie else "",
        "PHPSESSID": php_sess_id,
        "kl_erp_device_id": unquote(device_id) if device_id else "",
        "SERVERID": server_id
    }

    try:
        # TWO-CLIENT STRATEGY:
        # 1. Login goes through AWS API Gateway → protects host IP from 429 rate limiting
        # 2. Register fetch goes direct → avoids gateway corrupting binary params (%F5%B6...)
        #
        # ERP sessions are NOT IP-bound (confirmed: phone sessions survive network switches).
        # The earlier 302 was caused by SERVERID (sticky-session) not being captured from
        # the gateway login response, causing the load balancer to route the fetch to a
        # different backend server that didn't have the session. We now explicitly default
        # SERVERID to "erp1" if the gateway response didn't return one.

        if not php_sess_id or not csrf_cookie:
            logger.info(f"[LAZY-REGISTER] Cold-start auto-login via gateway for {username}")
            async with make_erp_client() as gw_client:
                for attempt in range(3):
                    if attempt > 0:
                        await asyncio.sleep(random.uniform(1.0, 2.0))
                    login_response, cookie_jar = await auto_login(gw_client, username, password, seed_cookies={})
                    if not is_login_failed(login_response):
                        break
                else:
                    raise HTTPException(status_code=401, detail="Cold-start login failed. Check credentials.")
            active_csrf = extract_csrf(login_response.text)
            php_sess_id = cookie_jar.get("PHPSESSID", "")
            # Ensure SERVERID is set — if gateway didn't return one, default to erp1
            # so the load balancer routes the fetch to the correct sticky backend server.
            if not cookie_jar.get("SERVERID"):
                cookie_jar["SERVERID"] = "erp1"
        else:
            active_csrf = unquote(csrf_cookie)

        async with httpx.AsyncClient(
            verify=False, headers=DEFAULT_HEADERS, http2=True,
            event_hooks={"response": [log_rate_limit]}
        ) as direct_client:
            register_url_with_csrf = f"{register_url}&_csrf={active_csrf}"
            response, cookie_jar = await _follow_redirects_collecting_cookies(
                direct_client, "GET", register_url_with_csrf, cookie_jar, timeout=15
            )

            if is_login_failed(response):
                logger.warning("[LAZY-REGISTER] Session invalid. Auto-healing...")
                async with make_erp_client() as gw_client:
                    for attempt in range(3):
                        if attempt > 0:
                            await asyncio.sleep(random.uniform(1.0, 2.0))
                        login_response, cookie_jar = await auto_login(gw_client, username, password, seed_cookies=cookie_jar)
                        if not is_login_failed(login_response):
                            break
                    else:
                        raise HTTPException(status_code=401, detail="Authentication credentials expired.")

                if not cookie_jar.get("SERVERID"):
                    cookie_jar["SERVERID"] = "erp1"
                active_csrf = extract_csrf(login_response.text) or cookie_jar.get("_csrf", "")
                register_url_with_csrf = f"{register_url}&_csrf={active_csrf}"
                response, cookie_jar = await _follow_redirects_collecting_cookies(
                    direct_client, "GET", register_url_with_csrf, cookie_jar, timeout=15
                )

            if is_login_failed(response):
                raise HTTPException(status_code=401, detail="ERP session expired. Please re-login.")
            if response.status_code >= 400:
                response.raise_for_status()
            html_text = response.text




        try:
            soup = BeautifulSoup(html_text, "lxml")
        except Exception:
            soup = BeautifulSoup(html_text, "html.parser")
        table = soup.find("table", class_=lambda c: c and "table-striped" in c and "table-bordered" in c)
        if not table:
            return {"success": False, "message": "Register table missing."}

        headers = [th.get_text(strip=True) for th in table.find_all("th") if th.get_text(strip=True)]

        metadata_count = 14
        metadata_headers = headers[:metadata_count]
        daily_headers = headers[metadata_count:]

        tbody = table.find("tbody")
        if not tbody:
            return {"success": False, "message": "Calendar data rows missing."}

        cells = [td.get_text(strip=True) for td in tbody.find_all("td")]

        if len(cells) < metadata_count:
            logger.warning(f"[LAZY-REGISTER] Only {len(cells)} cells, expected {metadata_count}+")
            return {"success": False, "message": "Truncated layout array returns."}

        metadata = {header: cells[i] for i, header in enumerate(metadata_headers) if i < len(cells)}

        daily_attendance = [
            {"date_slot": header, "status": cells[metadata_count + i]}
            for i, header in enumerate(daily_headers)
            if metadata_count + i < len(cells)
        ]


        updated_session_id = cookie_jar.get("PHPSESSID")
        has_refreshed = updated_session_id != php_sess_id
        final_csrf = cookie_jar.get("_csrf", active_csrf)

        logger.info(f"[LAZY-REGISTER] Register loop complete. Refreshed Status: {has_refreshed} in {time.time() - start_time:.3f}s")
        return {
            "success": True,
            "session_refreshed": has_refreshed,
            "cookies": {
                "PHPSESSID": updated_session_id,
                "kl_erp_device_id": cookie_jar.get("kl_erp_device_id", device_id),
                "SERVERID": cookie_jar.get("SERVERID", server_id),
                "_csrf_token": final_csrf,
                "_csrf": final_csrf
            },
            "metadata": metadata,
            "daily_attendance": daily_attendance
        }
    except HTTPException:
        raise
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError, httpx.TimeoutException, httpx.ProxyError, httpx.HTTPStatusError) as net_err:
        if isinstance(net_err, httpx.HTTPStatusError) and net_err.response.status_code not in (502, 503):
            raise
        logger.error(f"[NETWORK REJECTION] /fetch-register-detail - University gateway down: {net_err}")
        raise HTTPException(status_code=502, detail="ERP request failed")
    except Exception as e:
        logger.error(f"[REGISTER] Crash: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

# ------------------ FETCH SEATING PLAN ------------------
@app.post("/fetch-seating-plan")
@with_gateway_retries(max_retries=3)
async def fetch_seating_plan(
    username: str = Form(...),
    password: str = Form(...),
    php_sess_id: str = Form(default=""),
    csrf_cookie: str = Form(default=""),
    device_id: str = Form(default=""),
    server_id: str = Form(default="erp3")
):
    start_time = time.time()
    cookie_jar = {
        "_csrf": unquote(csrf_cookie) if csrf_cookie else "",
        "PHPSESSID": php_sess_id,
        "kl_erp_device_id": unquote(device_id) if device_id else "",
        "SERVERID": server_id
    }
    seating_plan_url = f"{BASE_URL}/index.php?r=examsection%2Fexam-invigilator-student-room-allotment-info%2Fstud_my_seating_plan"

    try:
        async with make_erp_client() as client:
            if not php_sess_id or not csrf_cookie:
                logger.info(f"[SEATING] Cold-start auto-login for {username}")
                for attempt in range(3):
                    if attempt > 0:
                        await asyncio.sleep(random.uniform(1.0, 2.0))
                    login_response, cookie_jar = await auto_login(client, username, password, seed_cookies={})
                    if not is_login_failed(login_response):
                        break
                else:
                    raise HTTPException(status_code=401, detail="Cold-start login failed. Check credentials.")
                php_sess_id = cookie_jar.get("PHPSESSID", "")

            response, cookie_jar = await _follow_redirects_collecting_cookies(
                client, "GET", seating_plan_url, cookie_jar, timeout=15
            )

            if is_login_failed(response):
                logger.warning("[SEATING] Session invalid. Executing tracking fallback...")
                for attempt in range(3):
                    if attempt > 0:
                        await asyncio.sleep(random.uniform(1.0, 2.0))
                    login_response, cookie_jar = await auto_login(client, username, password, seed_cookies=cookie_jar)
                    if not is_login_failed(login_response):
                        break
                else:
                    raise HTTPException(status_code=401, detail="ERP Session rejected.")

                response, cookie_jar = await _follow_redirects_collecting_cookies(
                    client, "GET", seating_plan_url, cookie_jar, timeout=15
                )

            if is_login_failed(response):
                raise HTTPException(status_code=401, detail="ERP session expired. Please re-login.")
            if response.status_code >= 400:
                response.raise_for_status()
            html_content = response.text

        table_match = re.search(r'<table.*?>(.*?)</table>', html_content, re.DOTALL | re.IGNORECASE)
        if not table_match:
            raise HTTPException(status_code=404, detail="Seating plan layout missing.")

        table_body = table_match.group(1)
        tbody_match = re.search(r'<tbody.*?>(.*?)</tbody>', table_body, re.DOTALL | re.IGNORECASE)
        if not tbody_match:
            return {"success": True, "seating_plan": [], "message": "No exam schedules mapped."}

        rows = re.findall(r'<tr.*?>(.*?)</tr>', tbody_match.group(1), re.DOTALL | re.IGNORECASE)
        seating_plan_data = []

        for row in rows:
            cells = re.findall(r'<td.*?>(.*?)</td>', row, re.DOTALL | re.IGNORECASE)
            if not cells or len(cells) < 8:
                continue
            seating_plan_data.append({
                "index": re.sub(r'<.*?>', '', cells[0]).strip(),
                "ref_id": re.sub(r'<.*?>', '', cells[1]).strip(),
                "date": re.sub(r'<.*?>', '', cells[2]).strip(),
                "exam_type": re.sub(r'<.*?>', '', cells[3]).strip(),
                "time_slot": re.sub(r'<.*?>', '', cells[4]).strip(),
                "university_id": re.sub(r'<.*?>', '', cells[5]).strip(),
                "course_code": re.sub(r'<.*?>', '', cells[6]).strip(),
                "room_no": re.sub(r'<.*?>', '', cells[7]).strip()
            })

        updated_session_id = cookie_jar.get("PHPSESSID")
        has_refreshed = updated_session_id != php_sess_id
        final_csrf = cookie_jar.get("_csrf", unquote(csrf_cookie) if csrf_cookie else "")

        logger.info(f"[SEATING] Seating plan loop complete. Refreshed Status: {has_refreshed} in {time.time() - start_time:.3f}s")
        return {
            "success": True,
            "session_refreshed": has_refreshed,
            "cookies": {
                "PHPSESSID": updated_session_id,
                "kl_erp_device_id": cookie_jar.get("kl_erp_device_id", device_id),
                "SERVERID": cookie_jar.get("SERVERID", server_id),
                "_csrf_token": final_csrf,
                "_csrf": final_csrf
            },
            "seating_plan": seating_plan_data
        }
    except HTTPException:
        raise
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError, httpx.TimeoutException, httpx.ProxyError, httpx.HTTPStatusError) as net_err:
        if isinstance(net_err, httpx.HTTPStatusError) and net_err.response.status_code not in (502, 503):
            raise
        logger.error(f"[NETWORK REJECTION] /fetch-seating-plan - University gateway down: {net_err}")
        raise HTTPException(status_code=502, detail="ERP request failed")
    except Exception as e:
        logger.error(f"[SEATING] Crash: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ------------------ FETCH TIMETABLE ------------------
@app.post("/fetch-timetable")
@with_gateway_retries(max_retries=3)
async def fetch_timetable(
    username: str = Form(...),
    password: str = Form(...),
    php_sess_id: str = Form(default=""),
    csrf_cookie: str = Form(default=""),
    device_id: str = Form(default=""),
    server_id: str = Form(default="erp3"),
    academic_year_code: str = Form(default="19"),
    semester_id: str = Form(default="1"),
    campus: str = Form(default="")
):
    start_time = time.time()
    cookie_jar = {
        "_csrf": unquote(csrf_cookie) if csrf_cookie else "",
        "PHPSESSID": php_sess_id,
        "kl_erp_device_id": unquote(device_id) if device_id else "",
        "SERVERID": server_id
    }
    tt_url = (
        f"{BASE_URL}/index.php?r=timetables%2Funiversitymasteracademictimetableview%2Findividualstudenttimetableget"
        f"&UniversityMasterAcademicTimetableView%5Bacademicyear%5D={academic_year_code}"
        f"&UniversityMasterAcademicTimetableView%5Bsemesterid%5D={semester_id}"
    )

    try:
        async with make_erp_client() as client:
            if not php_sess_id or not csrf_cookie:
                logger.info(f"[TIMETABLE] Cold-start auto-login for {username}")
                for attempt in range(3):
                    if attempt > 0:
                        await asyncio.sleep(random.uniform(1.0, 2.0))
                    login_response, cookie_jar = await auto_login(client, username, password, seed_cookies={})
                    if not is_login_failed(login_response):
                        break
                else:
                    raise HTTPException(status_code=401, detail="Cold-start login failed. Check credentials.")
                php_sess_id = cookie_jar.get("PHPSESSID", "")

            response, cookie_jar = await _follow_redirects_collecting_cookies(
                client, "GET", tt_url, cookie_jar, timeout=12
            )

            if is_login_failed(response):
                logger.warning("[TIMETABLE] Session invalid. Executing automated auto-healing...")
                for attempt in range(3):
                    if attempt > 0:
                        await asyncio.sleep(random.uniform(1.0, 2.0))
                    login_response, cookie_jar = await auto_login(client, username, password, seed_cookies=cookie_jar)
                    if not is_login_failed(login_response):
                        break
                else:
                    raise HTTPException(status_code=401, detail="ERP credentials invalid.")

                response, cookie_jar = await _follow_redirects_collecting_cookies(
                    client, "GET", tt_url, cookie_jar, timeout=15
                )

            if is_login_failed(response):
                raise HTTPException(status_code=401, detail="ERP session expired. Please re-login.")
            if response.status_code >= 400:
                response.raise_for_status()
            html_content = response.text

        table_match = re.search(r'<table.*?>(.*?)</table>', html_content, re.DOTALL | re.IGNORECASE)
        if not table_match:
            raise HTTPException(status_code=404, detail="Timetable grid missing.")

        table_body = table_match.group(1)
        thead_match = re.search(r'<thead.*?>(.*?)</thead>', table_body, re.DOTALL | re.IGNORECASE)
        if not thead_match:
            raise HTTPException(status_code=500, detail="Failed to locate timetable header.")

        raw_headers = re.findall(r'<th.*?>(.*?)</th>', thead_match.group(1), re.IGNORECASE)
        headers = [re.sub(r'<.*?>', '', h).strip() for h in raw_headers][1:]

        tbody_match = re.search(r'<tbody.*?>(.*?)</tbody>', table_body, re.DOTALL | re.IGNORECASE)
        if not tbody_match:
            return {"success": True, "timetable": {}, "message": "Timetable schedules are empty."}

        rows = re.findall(r'<tr.*?>(.*?)</tr>', tbody_match.group(1), re.DOTALL | re.IGNORECASE)
        timetable_data = {}

        for row in rows:
            cells = re.findall(r'<td.*?>(.*?)</td>', row, re.DOTALL | re.IGNORECASE)
            if not cells:
                continue
            day_name = re.sub(r'<.*?>', '', cells[0]).strip()
            slot_contents = [re.sub(r'<.*?>', '', cell).strip() for cell in cells[1:]]
            timetable_data[day_name] = dict(zip(headers, slot_contents))

        updated_session_id = cookie_jar.get("PHPSESSID")
        has_refreshed = updated_session_id != php_sess_id
        final_csrf = cookie_jar.get("_csrf", unquote(csrf_cookie) if csrf_cookie else "")

        logger.info(f"[TIMETABLE] Timetable loop complete. Refreshed Status: {has_refreshed} in {time.time() - start_time:.3f}s")
        record_latency("timetable", (time.time() - start_time) * 1000.0, 200)
        record_room_usage(campus, academic_year_code, semester_id, timetable_data)
        return {
            "success": True,
            "session_refreshed": has_refreshed,
            "cookies": {
                "PHPSESSID": updated_session_id,
                "kl_erp_device_id": cookie_jar.get("kl_erp_device_id", device_id),
                "SERVERID": cookie_jar.get("SERVERID", server_id),
                "_csrf_token": final_csrf,
                "_csrf": final_csrf
            },
            "timetable": timetable_data
        }
    except HTTPException:
        raise
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError, httpx.TimeoutException, httpx.ProxyError, httpx.HTTPStatusError) as net_err:
        if isinstance(net_err, httpx.HTTPStatusError) and net_err.response.status_code not in (502, 503):
            raise
        logger.error(f"[NETWORK REJECTION] /fetch-timetable - University gateway down: {net_err}")
        raise HTTPException(status_code=502, detail="ERP request failed")
    except Exception as e:
        logger.error(f"[TIMETABLE] Crash: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/fetch-cgpa")
@with_gateway_retries(max_retries=3)
async def fetch_cgpa_summary(
    username: str = Form(...),
    password: str = Form(...),
    php_sess_id: str = Form(default=""),
    csrf_cookie: str = Form(default=""),
    device_id: str = Form(default=""),
    server_id: str = Form(default="erp1")
):
    start_time = time.time()
    cookie_jar = {
        "_csrf": unquote(csrf_cookie) if csrf_cookie else "",
        "PHPSESSID": php_sess_id,
        "kl_erp_device_id": unquote(device_id) if device_id else "",
        "SERVERID": server_id
    }
    cgpa_url = f"{BASE_URL}/index.php?r=studentinfo%2Fstudentendexamresult%2Fsearchgetmycgpa"

    try:
        async with make_erp_client() as client:
            if not php_sess_id or not csrf_cookie:
                logger.info(f"[CGPA] Cold start authentication trigger for {username}")
                for attempt in range(3):
                    if attempt > 0:
                        await asyncio.sleep(random.uniform(1.0, 2.0))
                    res, cookie_jar = await auto_login(client, username, password, seed_cookies={})
                    if not is_login_failed(res):
                        break
                else:
                    raise HTTPException(status_code=401, detail="Authentication initialization failed.")
                php_sess_id = cookie_jar.get("PHPSESSID", "")

            response, cookie_jar = await _follow_redirects_collecting_cookies(
                client, "GET", cgpa_url, cookie_jar, timeout=15
            )

            if is_login_failed(response):
                logger.warning("[CGPA] Session handshake dropped. Executing auto-heal retry routine...")
                for attempt in range(3):
                    if attempt > 0:
                        await asyncio.sleep(random.uniform(1.0, 2.0))
                    res, cookie_jar = await auto_login(client, username, password, seed_cookies=cookie_jar)
                    if not is_login_failed(res):
                        break
                else:
                    raise HTTPException(status_code=401, detail="Gateway authentication dropped permanently.")

                response, cookie_jar = await _follow_redirects_collecting_cookies(
                    client, "GET", cgpa_url, cookie_jar, timeout=15
                )

            if is_login_failed(response):
                raise HTTPException(status_code=401, detail="ERP session expired. Please re-login.")
            if response.status_code >= 400:
                response.raise_for_status()
            html_content = response.text

        # Locate the core container table via regex
        # --- Corrected Pure Regex Parser Matrix ---
        table_match = re.search(r'<table.*?>(.*?)</table>', html_content, re.DOTALL | re.IGNORECASE)
        if not table_match:
            raise HTTPException(status_code=404, detail="Academic performance summary grid layout missing.")

        table_body = table_match.group(1)
        rows = re.findall(r'<tr.*?>(.*?)</tr>', table_body, re.DOTALL | re.IGNORECASE)

        courses_history_list = []
        for row in rows:
            if "<th" in row.lower():
                continue

            cells = re.findall(r'<td.*?>(.*?)</td>', row, re.DOTALL | re.IGNORECASE)
            # Safe boundary check: we need at least 11 columns to parse the cells array safely
            if len(cells) < 11:
                continue

            # Capture dynamic encrypted validation lookup reference parameters
            link_match = re.search(r'href=["\']([^"\']+)["\']', row, re.IGNORECASE)
            raw_href = link_match.group(1).replace("&amp;", "&") if link_match else ""

            # Explicit column mappings based on actual ERP layout indexes
            courses_history_list.append({
                "course_code": re.sub(r'<.*?>', '', cells[3]).strip(),          # Col 3: 22UC0021
                "course_name": re.sub(r'<.*?>', '', cells[4]).strip(),          # Col 4: SOCIAL IMMERSIVE LEARNING-1
                "grade": re.sub(r'<.*?>', '', cells[5]).strip(),                # Col 5: O
                "grade_point": re.sub(r'<.*?>', '', cells[6]).strip(),          # Col 6: 10
                "credits": re.sub(r'<.*?>', '', cells[7]).strip(),              # Col 7: 1
                "promotion_status": re.sub(r'<.*?>', '', cells[8]).strip(),     # Col 8: P
                "academic_year": re.sub(r'<.*?>', '', cells[9]).strip(),        # Col 9: 2024-2025
                "semester": re.sub(r'<.*?>', '', cells[10]).strip(),            # Col 10: Even Sem
                "target_href": raw_href                                         # Extraction dynamic link path
            })


        updated_session_id = cookie_jar.get("PHPSESSID")
        has_refreshed = updated_session_id != php_sess_id
        final_csrf = cookie_jar.get("_csrf", unquote(csrf_cookie) if csrf_cookie else "")

        logger.info(f"[CGPA] Successfully structured course array layout. Refreshed: {has_refreshed} in {time.time() - start_time:.3f}s")
        record_latency("cgpa", (time.time() - start_time) * 1000.0, 200)
        return {
            "success": True,
            "session_refreshed": has_refreshed,
            "cookies": {
                "PHPSESSID": updated_session_id,
                "kl_erp_device_id": cookie_jar.get("kl_erp_device_id", device_id),
                "SERVERID": cookie_jar.get("SERVERID", server_id),
                "_csrf_token": final_csrf,
                "_csrf": final_csrf
            },
            "data": courses_history_list
        }

    except HTTPException:
        raise
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError, httpx.TimeoutException, httpx.ProxyError, httpx.HTTPStatusError) as net_err:
        if isinstance(net_err, httpx.HTTPStatusError) and net_err.response.status_code not in (502, 503):
            raise
        logger.error(f"[NETWORK REJECTION] /fetch-cgpa - University gateway down: {net_err}")
        raise HTTPException(status_code=502, detail="ERP request failed")
    except Exception as e:
        logger.error(f"[CGPA ERROR] Processing sequence crashed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/fetch-marks-detail")
@with_gateway_retries(max_retries=3)
async def fetch_marks_detail(
    target_href: str = Form(...),
    username: str = Form(...),
    password: str = Form(...),
    php_sess_id: str = Form(default=""),
    csrf_cookie: str = Form(default=""),
    device_id: str = Form(default=""),
    server_id: str = Form(default="erp1")
):
    start_time = time.time()
    cookie_jar = {
        "_csrf": unquote(csrf_cookie) if csrf_cookie else "",
        "PHPSESSID": php_sess_id,
        "kl_erp_device_id": unquote(device_id) if device_id else "",
        "SERVERID": server_id
    }

    if target_href.startswith("http"):
        full_detail_url = target_href
    else:
        full_detail_url = f"{BASE_URL}/{target_href.lstrip('/')}"

    try:
        # TWO-CLIENT STRATEGY (same as fetch-register-detail):
        # 1. Login via gateway → protects host IP from 429
        # 2. Fetch via direct client → avoids 400 from binary param corruption
        # SERVERID explicitly defaulted to "erp1" if gateway doesn't return it.
        async with httpx.AsyncClient(
            verify=False, headers=DEFAULT_HEADERS, http2=True,
            event_hooks={"response": [log_rate_limit]}
        ) as direct_client:
            response, cookie_jar = await _follow_redirects_collecting_cookies(
                direct_client, "GET", full_detail_url, cookie_jar, timeout=15
            )

            if is_login_failed(response):
                logger.warning("[MARKS DETAIL] Token expired. Launching auto-login fallback...")
                async with make_erp_client() as gw_client:
                    for attempt in range(3):
                        if attempt > 0:
                            await asyncio.sleep(random.uniform(1.0, 2.0))
                        res, cookie_jar = await auto_login(gw_client, username, password, seed_cookies=cookie_jar)
                        if not is_login_failed(res):
                            break
                    else:
                        raise HTTPException(status_code=401, detail="Session verification recovery rejected.")

                if not cookie_jar.get("SERVERID"):
                    cookie_jar["SERVERID"] = "erp1"
                response, cookie_jar = await _follow_redirects_collecting_cookies(
                    direct_client, "GET", full_detail_url, cookie_jar, timeout=15
                )

            if is_login_failed(response):
                raise HTTPException(status_code=401, detail="ERP session expired. Please re-login.")
            if response.status_code >= 400:
                response.raise_for_status()
            html_content = response.text

        # Extract rows using matching id markers.
        # Yii assigns grid widget ids dynamically (w0, w1, ...) depending on
        # how many widgets the page renders — accept any of them, not just w0.
        detail_table_match = re.search(r'<table id="w\d+".*?>(.*?)</table>', html_content, re.DOTALL | re.IGNORECASE)
        if not detail_table_match:
            logger.warning(
                f"[MARKS DETAIL] scorecard table not found. status={response.status_code} "
                f"req_url={full_detail_url} final_url={response.url} "
                f"body_head={html_content[:600]!r}"
            )
            raise HTTPException(status_code=404, detail="Consolidated detailed scorecard layout missing.")

        detail_body = detail_table_match.group(1)
        detail_rows = re.findall(r'<tr.*?>(.*?)</tr>', detail_body, re.DOTALL | re.IGNORECASE)

        marks_map = {}
        for row in detail_rows:
            th_match = re.search(r'<th.*?>(.*?)</th>', row, re.DOTALL | re.IGNORECASE)
            td_match = re.search(r'<td.*?>(.*?)</td>', row, re.DOTALL | re.IGNORECASE)

            if th_match and td_match:
                raw_key = re.sub(r'<.*?>', '', th_match.group(1)).strip()
                field_key = raw_key.lower().replace(" ", "_")
                val_content = re.sub(r'<.*?>', '', td_match.group(1)).strip()
                marks_map[field_key] = val_content

        updated_session_id = cookie_jar.get("PHPSESSID")
        has_refreshed = updated_session_id != php_sess_id
        final_csrf = cookie_jar.get("_csrf", unquote(csrf_cookie) if csrf_cookie else "")

        scorecard = dict(marks_map)
        if "course_desc" in scorecard and "course_name" not in scorecard:
            scorecard["course_name"] = scorecard["course_desc"]

        logger.info(f"[MARKS DETAIL] Scorecard processed in {time.time() - start_time:.3f}s")
        record_latency("internal_marks", (time.time() - start_time) * 1000.0, 200)
        return {
            "success": True,
            "session_refreshed": has_refreshed,
            "cookies": {
                "PHPSESSID": updated_session_id,
                "kl_erp_device_id": cookie_jar.get("kl_erp_device_id", device_id),
                "SERVERID": cookie_jar.get("SERVERID", server_id),
                "_csrf_token": final_csrf,
                "_csrf": final_csrf
            },
            "scorecard": scorecard
        }

    except HTTPException:
        raise
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError, httpx.TimeoutException, httpx.ProxyError, httpx.HTTPStatusError) as net_err:
        if isinstance(net_err, httpx.HTTPStatusError) and net_err.response.status_code not in (502, 503):
            raise
        logger.error(f"[NETWORK REJECTION] /fetch-marks-detail - University gateway down: {net_err}")
        raise HTTPException(status_code=502, detail="ERP request failed")
    except Exception as e:
        logger.error(f"[MARKS ERROR] Deep scorecard extraction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

# ============================================================
# INTERNALS: LIST COMPONENTS + FETCH ONE COMPONENT (no calculations, raw pass-through)
# ============================================================
INTERNALS_URL = f"{BASE_URL}/index.php?r=studentinfo%2Fstudentendexamresult%2Fgetstudentinternalmarks"


def _cell_text(el) -> str:
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()


def _component_kind(href: str) -> str:
    h = href.lower()
    if "internalsummative" in h:
        return "summative"
    if "internalformative" in h:
        return "formative"
    return "other"


def parse_internals_listing(html: str) -> list[dict]:
    """Course list page -> [{course_code, course_name, academic_year, semester,
    components: [{name, kind, target_href}]}]. Pure pass-through of what the ERP shows."""
    soup = BeautifulSoup(html, "lxml")
    courses = []
    for table in soup.find_all("table"):
        headers = [_cell_text(th).lower() for th in table.find_all("th")]
        if not any("evaluation" in h for h in headers):
            continue
        for tr in table.find_all("tr"):
            tds = tr.find_all("td", recursive=False)
            if len(tds) < 6:
                continue
            components = []
            for a in tds[5].find_all("a", href=True):
                href = a["href"]  # keep EXACTLY as the ERP gave it (do not decode the id)
                components.append({
                    "name": _cell_text(a),
                    "kind": _component_kind(href),
                    "target_href": href,
                })
            courses.append({
                "sno": _cell_text(tds[0]),
                "academic_year": _cell_text(tds[1]),
                "semester": _cell_text(tds[2]),
                "course_code": _cell_text(tds[3]),
                "course_name": _cell_text(tds[4]),
                "components": components,
            })
        break
    return courses


def parse_internal_component(html: str) -> dict:
    """One component page -> {published, columns, rows}. Works for every layout seen so far:
    - Semester in Exam-I/II style: question-part columns (1 A, 2 B ...) + Max/Weight/Total/Weighted
    - Skill In-Sem / lab / quiz style: numeric columns (1, 2, 3 ...) + Max/Weight/Total/Weighted
    - formative / CO-wise style: Co1..Co4 etc.
    Values are returned as the ERP printed them (-1, -2, 'A' are NOT interpreted).
    If the ERP has nothing published it returns its whole page with 'No results found'
    and no marks table: published=false."""
    soup = BeautifulSoup(html, "lxml")
    table = None
    for t in soup.find_all("table"):
        if t.find("th") and t.find("td"):
            table = t
            break
    if table is None:
        return {"published": False, "columns": [], "rows": [], "message": "No results found" if "no results found" in html.lower() else "No marks table on page"}
    head = table.find("thead")
    header_cells = (head.find_all("th") if head else table.find("tr").find_all("th"))
    columns = [_cell_text(th) for th in header_cells]
    body = table.find("tbody") or table
    rows = []
    for tr in body.find_all("tr"):
        tds = tr.find_all("td", recursive=False)
        if not tds:
            continue
        vals = [_cell_text(td) for td in tds]
        rows.append({
            "cells": vals,
            "by_column": {(columns[i] if i < len(columns) else f"col{i}"): v for i, v in enumerate(vals)},
        })
    return {"published": bool(rows), "columns": columns, "rows": rows}


@app.post("/fetch-internals")
@with_gateway_retries(max_retries=3)
async def fetch_internals(
    username: str = Form(...),
    password: str = Form(...),
    academic_year: str = Form(default="29"),   # ERP option value: 29=2026-27, 19=2025-26, 16=2024-25
    semester: str = Form(default="1"),         # 1=Odd, 2=Even
    php_sess_id: str = Form(default=""),
    csrf_cookie: str = Form(default=""),
    device_id: str = Form(default=""),
    server_id: str = Form(default="erp1")
):
    """Subjects + the evaluation components available for each (name, kind, target_href)."""
    start_time = time.time()
    cookie_jar = {
        "_csrf": unquote(csrf_cookie) if csrf_cookie else "",
        "PHPSESSID": php_sess_id,
        "kl_erp_device_id": unquote(device_id) if device_id else "",
        "SERVERID": server_id
    }
    try:
        async with make_erp_client() as client:
            if not php_sess_id or not csrf_cookie:
                for attempt in range(3):
                    if attempt > 0:
                        await asyncio.sleep(random.uniform(1.0, 2.0))
                    res, cookie_jar = await auto_login(client, username, password, seed_cookies={})
                    if not is_login_failed(res):
                        break
                else:
                    raise HTTPException(status_code=401, detail="Authentication initialization failed.")

            page, cookie_jar = await _follow_redirects_collecting_cookies(
                client, "GET", INTERNALS_URL, cookie_jar, timeout=15
            )
            if is_login_failed(page):
                for attempt in range(3):
                    if attempt > 0:
                        await asyncio.sleep(random.uniform(1.0, 2.0))
                    res, cookie_jar = await auto_login(client, username, password, seed_cookies=cookie_jar)
                    if not is_login_failed(res):
                        break
                else:
                    raise HTTPException(status_code=401, detail="Gateway authentication dropped permanently.")
                page, cookie_jar = await _follow_redirects_collecting_cookies(
                    client, "GET", INTERNALS_URL, cookie_jar, timeout=15
                )
            if is_login_failed(page):
                raise HTTPException(status_code=401, detail="ERP session expired. Please re-login.")
            if page.status_code >= 400:
                page.raise_for_status()

            csrf_token = extract_csrf(page.text)
            result, cookie_jar = await _follow_redirects_collecting_cookies(
                client, "POST", INTERNALS_URL, cookie_jar, timeout=20,
                data={"_csrf": csrf_token, "DynamicModel[academicyear]": academic_year, "DynamicModel[semester]": semester},
            )
            _safe_raise_for_status(result)
            courses = parse_internals_listing(result.text)

        if not courses:
            raise HTTPException(status_code=404, detail="No internals listed for this academic year / semester.")

        updated_session_id = cookie_jar.get("PHPSESSID")
        final_csrf = cookie_jar.get("_csrf", unquote(csrf_cookie) if csrf_cookie else "")
        record_latency("internals_list", (time.time() - start_time) * 1000.0, 200)
        return {
            "success": True,
            "session_refreshed": updated_session_id != php_sess_id,
            "cookies": {
                "PHPSESSID": updated_session_id,
                "kl_erp_device_id": cookie_jar.get("kl_erp_device_id", device_id),
                "SERVERID": cookie_jar.get("SERVERID", server_id),
                "_csrf_token": final_csrf,
                "_csrf": final_csrf
            },
            "academic_year": academic_year,
            "semester": semester,
            "courses": courses
        }
    except HTTPException:
        raise
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError, httpx.TimeoutException, httpx.ProxyError, httpx.HTTPStatusError) as net_err:
        if isinstance(net_err, httpx.HTTPStatusError) and net_err.response.status_code not in (502, 503):
            raise
        raise HTTPException(status_code=502, detail="ERP request failed")
    except Exception as e:
        logger.error(f"[INTERNALS LIST ERROR] {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/fetch-internal-component")
@with_gateway_retries(max_retries=3)
async def fetch_internal_component(
    target_href: str = Form(...),   # exactly the target_href from /fetch-internals
    username: str = Form(...),
    password: str = Form(...),
    php_sess_id: str = Form(default=""),
    csrf_cookie: str = Form(default=""),
    device_id: str = Form(default=""),
    server_id: str = Form(default="erp1")
):
    """Raw marks of ONE component (works for Semester in Exam, Skill In-Sem, quiz, lab, ...)."""
    start_time = time.time()
    cookie_jar = {
        "_csrf": unquote(csrf_cookie) if csrf_cookie else "",
        "PHPSESSID": php_sess_id,
        "kl_erp_device_id": unquote(device_id) if device_id else "",
        "SERVERID": server_id
    }
    full_url = target_href if target_href.startswith("http") else f"{BASE_URL}/{target_href.lstrip('/')}"
    try:
        # same two-client strategy as /fetch-marks-detail: login via gateway, fetch directly
        async with httpx.AsyncClient(
            verify=False, headers=DEFAULT_HEADERS, http2=True,
            event_hooks={"response": [log_rate_limit]}
        ) as direct_client:
            response, cookie_jar = await _follow_redirects_collecting_cookies(
                direct_client, "GET", full_url, cookie_jar, timeout=20
            )
            if is_login_failed(response):
                async with make_erp_client() as gw_client:
                    for attempt in range(3):
                        if attempt > 0:
                            await asyncio.sleep(random.uniform(1.0, 2.0))
                        res, cookie_jar = await auto_login(gw_client, username, password, seed_cookies=cookie_jar)
                        if not is_login_failed(res):
                            break
                    else:
                        raise HTTPException(status_code=401, detail="Session verification recovery rejected.")
                if not cookie_jar.get("SERVERID"):
                    cookie_jar["SERVERID"] = "erp1"
                response, cookie_jar = await _follow_redirects_collecting_cookies(
                    direct_client, "GET", full_url, cookie_jar, timeout=20
                )
            if response.status_code in (400, 404):
                raise HTTPException(status_code=404, detail="Component link is stale. Call /fetch-internals again and use the new target_href.")
            if is_login_failed(response):
                raise HTTPException(status_code=401, detail="ERP session expired. Please re-login.")
            if response.status_code >= 400:
                response.raise_for_status()
            parsed = parse_internal_component(response.text)

        updated_session_id = cookie_jar.get("PHPSESSID")
        final_csrf = cookie_jar.get("_csrf", unquote(csrf_cookie) if csrf_cookie else "")
        record_latency("internals_component", (time.time() - start_time) * 1000.0, 200)
        return {
            "success": True,
            "session_refreshed": updated_session_id != php_sess_id,
            "cookies": {
                "PHPSESSID": updated_session_id,
                "kl_erp_device_id": cookie_jar.get("kl_erp_device_id", device_id),
                "SERVERID": cookie_jar.get("SERVERID", server_id),
                "_csrf_token": final_csrf,
                "_csrf": final_csrf
            },
            **parsed
        }
    except HTTPException:
        raise
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError, httpx.TimeoutException, httpx.ProxyError, httpx.HTTPStatusError) as net_err:
        if isinstance(net_err, httpx.HTTPStatusError) and net_err.response.status_code not in (502, 503):
            raise
        raise HTTPException(status_code=502, detail="ERP request failed")
    except Exception as e:
        logger.error(f"[INTERNAL COMPONENT ERROR] {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# HOSTEL OUTPASS: list / allowed in-times / apply local / apply home
# (ported from the friend's timetablebot erp/outpass.py onto our login + auto-relogin path)
# ============================================================
_OUTPASS_BASE = f"{BASE_URL}/index.php?r=hostel%2Fhostel-student-outpass-requests-info%2F"
URL_OUTPASS_LIST = _OUTPASS_BASE + "my_outpass_list"
URL_OUTPASS_LOCAL = _OUTPASS_BASE + "apply_outpass"
URL_OUTPASS_HOME = _OUTPASS_BASE + "apply_outpass2"
URL_OUTPASS_INTIME = _OUTPASS_BASE + "get_intime_jax"
_OP = "HostelStudentOutpassRequestsInfo"
_RE_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_RE_TIME = re.compile(r"^\d{2}:\d{2}:\d{2}$")
_RE_DATETIME = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")


def _session_jar(php_sess_id: str, csrf_cookie: str, device_id: str, server_id: str) -> dict:
    return {
        "_csrf": unquote(csrf_cookie) if csrf_cookie else "",
        "PHPSESSID": php_sess_id,
        "kl_erp_device_id": unquote(device_id) if device_id else "",
        "SERVERID": server_id,
    }


def _session_response(cookie_jar: dict, php_sess_id: str, device_id: str, server_id: str, csrf: str) -> dict:
    new_sid = cookie_jar.get("PHPSESSID")
    final_csrf = cookie_jar.get("_csrf", csrf)
    return {
        "session_refreshed": new_sid != php_sess_id,
        "cookies": {
            "PHPSESSID": new_sid,
            "kl_erp_device_id": cookie_jar.get("kl_erp_device_id", device_id),
            "SERVERID": cookie_jar.get("SERVERID", server_id),
            "_csrf_token": final_csrf,
            "_csrf": final_csrf,
        },
    }


async def _authed_get(client: httpx.AsyncClient, url: str, cookie_jar: dict, username: str, password: str):
    """GET with automatic re-login when the session is expired or missing."""
    resp, cookie_jar = await _follow_redirects_collecting_cookies(client, "GET", url, cookie_jar, timeout=20)
    if is_login_failed(resp):
        for attempt in range(3):
            if attempt > 0:
                await asyncio.sleep(random.uniform(1.0, 2.0))
            login_response, cookie_jar = await auto_login(client, username, password, seed_cookies=cookie_jar)
            if not is_login_failed(login_response):
                break
        else:
            raise HTTPException(status_code=401, detail="ERP login failed. Check credentials.")
        resp, cookie_jar = await _follow_redirects_collecting_cookies(client, "GET", url, cookie_jar, timeout=20)
        if is_login_failed(resp):
            raise HTTPException(status_code=401, detail="ERP session expired. Please re-login.")
    if resp.status_code >= 400:
        resp.raise_for_status()
    return resp, cookie_jar


def _parse_outpass_list(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table")
    if not table:
        return []
    out = []
    for row in table.find_all("tr"):
        cols = [td.get_text(strip=True) for td in row.find_all("td")]
        if len(cols) >= 12 and cols[1].isdigit():
            view_a = row.find("a", title="View")
            href = view_a.get("href") if view_a else ""
            out.append({
                "id": cols[1],
                "student_id": cols[2],
                "outing_date": cols[3],
                "out_time": cols[4],
                "in_time": cols[5],
                "reason": cols[6],
                "warden_name": cols[9],
                "status": cols[10] or "Pending",
                "approved_by": cols[11] or "N/A",
                "cancellation_status": cols[12] if len(cols) > 12 else "",
                "view_url": f"{BASE_URL}{href}" if href and href.startswith("/") else (href or ""),
            })
    return out


def _outpass_form_fields(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "lxml")
    csrf = soup.find("input", {"name": "_csrf"})
    profile = soup.find("input", {"name": f"{_OP}[hostotpiid_profileid]"})
    return (csrf.get("value", "") if csrf else ""), (profile.get("value", "") if profile else "")


def _outpass_form_error(html: str) -> str | None:
    if "has-error" not in html and "help-block-error" not in html:
        return None
    soup = BeautifulSoup(html, "lxml")
    msgs = [b.get_text(" ", strip=True) for b in soup.select(".help-block-error") if b.get_text(strip=True)]
    return " ".join(msgs) or "ERP validation failed. Check your timings or details."


def _outpass_errors(tag: str):
    def deco(fn):
        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            try:
                return await fn(*args, **kwargs)
            except HTTPException:
                raise
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.NetworkError, httpx.TimeoutException, httpx.ProxyError, httpx.HTTPStatusError) as net_err:
                logger.error(f"[{tag}] ERP request failed: {net_err}")
                raise HTTPException(status_code=502, detail="ERP request failed")
            except Exception as e:
                logger.error(f"[{tag}] Crash: {e}", exc_info=True)
                raise HTTPException(status_code=500, detail=str(e))
        return wrapper
    return deco


@app.post("/fetch-outpass")
@_outpass_errors("OUTPASS LIST")
async def fetch_outpass(
    username: str = Form(...),
    password: str = Form(...),
    php_sess_id: str = Form(default=""),
    csrf_cookie: str = Form(default=""),
    device_id: str = Form(default=""),
    server_id: str = Form(default="erp1"),
):
    """All outpass requests, newest first as the ERP lists them."""
    cookie_jar = _session_jar(php_sess_id, csrf_cookie, device_id, server_id)
    async with make_erp_client() as client:
        resp, cookie_jar = await _authed_get(client, URL_OUTPASS_LIST, cookie_jar, username, password)
    return {
        "success": True,
        **_session_response(cookie_jar, php_sess_id, device_id, server_id, unquote(csrf_cookie) if csrf_cookie else ""),
        "outpasses": _parse_outpass_list(resp.text),
    }


@app.post("/outpass-in-times")
@_outpass_errors("OUTPASS INTIMES")
async def outpass_in_times(
    out_time: str = Form(...),
    username: str = Form(...),
    password: str = Form(...),
    php_sess_id: str = Form(default=""),
    csrf_cookie: str = Form(default=""),
    device_id: str = Form(default=""),
    server_id: str = Form(default="erp1"),
):
    """Allowed in-times for a given out-time (HH:MM:SS) on the local outpass form."""
    if not _RE_TIME.match(out_time):
        raise HTTPException(status_code=400, detail="out_time must be HH:MM:SS")
    cookie_jar = _session_jar(php_sess_id, csrf_cookie, device_id, server_id)
    async with make_erp_client() as client:
        form, cookie_jar = await _authed_get(client, URL_OUTPASS_LOCAL, cookie_jar, username, password)
        csrf, _ = _outpass_form_fields(form.text)
        resp, cookie_jar = await _follow_redirects_collecting_cookies(
            client, "POST", URL_OUTPASS_INTIME, cookie_jar, timeout=20,
            data={"_csrf": csrf, "depdrop_parents[0]": out_time},
            headers={
                "Accept": "application/json, text/javascript, */*; q=0.01",
                "X-Requested-With": "XMLHttpRequest",
                "Origin": BASE_URL,
                "Referer": URL_OUTPASS_LOCAL,
            },
        )
        if is_login_failed(resp):
            raise HTTPException(status_code=401, detail="ERP session expired. Please re-login.")
        resp.raise_for_status()
        data = resp.json()
    return {
        "success": True,
        **_session_response(cookie_jar, php_sess_id, device_id, server_id, unquote(csrf_cookie) if csrf_cookie else ""),
        "in_times": [item["id"] for item in data.get("output", []) if "id" in item],
    }


def _page_notices(html: str) -> str:
    """The ERP's own error / warning messages on a page, if it shows any."""
    soup = BeautifulSoup(html, "lxml")
    msgs: list[str] = []
    for el in soup.select(".alert-danger, .alert-warning, .alert-error, .alert-info, .help-block-error, .has-error .help-block"):
        text = re.sub(r"^[×x]\s*", "", re.sub(r"\s+", " ", el.get_text(" ")).strip())
        if text and text not in msgs:
            msgs.append(text)
    # this ERP shows most messages as toastr pop-ups written into the page's script
    for m in re.finditer(r"toastr\.(?:error|warning)\(\s*(['\"])(.*?)\1", html, re.S):
        text = re.sub(r"\s+", " ", BeautifulSoup(m.group(2), "lxml").get_text(" ")).strip()
        if text and text not in msgs:
            msgs.append(text)
    return " ".join(msgs)


def _find_created(rows: list[dict], known: set, reason: str) -> dict | None:
    """The request that was not in the list before we submitted and carries the reason we sent.
    Matched by id + reason, not by times: the ERP can move a date (a past out-time today becomes tomorrow)."""
    wanted = re.sub(r"\s+", " ", reason).strip().lower()
    for row in rows:
        if row["id"] not in known and re.sub(r"\s+", " ", row.get("reason", "")).strip().lower() == wanted:
            return row
    return None


async def _submit_outpass(tag: str, form_url: str, build_payload, reason: str, expected_out: str,
                          username: str, password: str, php_sess_id: str, csrf_cookie: str,
                          device_id: str, server_id: str, success_message: str):
    """List the requests, GET the form (auto-relogin), POST it once (never retried: it creates a request),
    then confirm the new request really is in the ERP list. expected_out ("YYYY-MM-DD HH:MM") only feeds a note if the ERP moved it."""
    cookie_jar = _session_jar(php_sess_id, csrf_cookie, device_id, server_id)
    async with make_erp_client() as client:
        before, cookie_jar = await _authed_get(client, URL_OUTPASS_LIST, cookie_jar, username, password)
        known = {r["id"] for r in _parse_outpass_list(before.text)}

        form, cookie_jar = await _authed_get(client, form_url, cookie_jar, username, password)
        csrf, profile_id = _outpass_form_fields(form.text)
        if not csrf:
            raise HTTPException(status_code=502, detail="Failed to obtain CSRF token from ERP.")
        if not profile_id:
            raise HTTPException(status_code=404, detail="Hostel profile ID not found. Ensure you are enrolled in hostel management.")

        payload = {"_csrf": csrf, f"{_OP}[hostotpiid_profileid]": profile_id, **build_payload()}
        try:
            resp, cookie_jar = await _follow_redirects_collecting_cookies(
                client, "POST", form_url, cookie_jar, timeout=30, data=payload,
                headers={"Origin": BASE_URL, "Referer": form_url},
            )
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            logger.warning(f"[{tag}] timeout during submit for {username}: {exc}. Verifying against outpass list...")
            try:
                listing, cookie_jar = await _authed_get(client, URL_OUTPASS_LIST, cookie_jar, username, password)
                created = _find_created(_parse_outpass_list(listing.text), known, reason)
                if created:
                    return {"success": True, "verified_after_timeout": True, "outpass": created,
                            "message": f"Outpass found on ERP (status: {created['status']}); it went through before the timeout.",
                            **_session_response(cookie_jar, php_sess_id, device_id, server_id, unquote(csrf_cookie) if csrf_cookie else "")}
            except Exception as verr:
                logger.error(f"[{tag}] verification failed: {verr}")
            raise HTTPException(status_code=504, detail="ERP timed out during submission. Check your outpass history before retrying.")

        if is_login_failed(resp):
            raise HTTPException(status_code=401, detail="ERP session expired during submission. Nothing was submitted; please retry.")
        err = _outpass_form_error(resp.text)
        if err:
            raise HTTPException(status_code=400, detail=err)

        # a redirect is not proof: only a new entry (new id, our reason) in the ERP's own list is
        notice = _page_notices(resp.text)
        created = _find_created(_parse_outpass_list(resp.text), known, reason)
        if created is None:
            listing, cookie_jar = await _authed_get(client, URL_OUTPASS_LIST, cookie_jar, username, password)
            created = _find_created(_parse_outpass_list(listing.text), known, reason)
        logger.info(f"[{tag}] {username}: ERP answered {resp.status_code}; new request={created['id'] if created else None}; notice={notice!r}")
        if created is None:
            raise HTTPException(
                status_code=400 if notice else 502,
                detail=notice or "The ERP did not add this outpass to your list, so it was probably rejected. Nothing was created. Check the times and try again.",
            )
        success_message = (
            f"{success_message} (request {created['id']}, status {created['status']})"
            + (f" Note: the ERP recorded the out time as {created['out_time'][:16]}, not {expected_out}." if created["out_time"][:16] != expected_out else "")
            + (f" The ERP also said: {notice}" if notice else "")
        )
    return {
        "success": True,
        "message": success_message,
        "outpass": created,
        **_session_response(cookie_jar, php_sess_id, device_id, server_id, unquote(csrf_cookie) if csrf_cookie else ""),
    }


@app.post("/apply-outpass-local")
@_outpass_errors("OUTPASS LOCAL")
async def apply_outpass_local(
    date: str = Form(...),            # YYYY-MM-DD
    out_time: str = Form(...),        # HH:MM:SS
    in_time: str = Form(...),         # HH:MM:SS (from /outpass-in-times)
    reason: str = Form(...),
    breakfast: str = Form(default="NO"),
    lunch: str = Form(default="NO"),
    snack: str = Form(default="NO"),
    dinner: str = Form(default="NO"),
    username: str = Form(...),
    password: str = Form(...),
    php_sess_id: str = Form(default=""),
    csrf_cookie: str = Form(default=""),
    device_id: str = Form(default=""),
    server_id: str = Form(default="erp1"),
):
    if not (_RE_DATE.match(date) and _RE_TIME.match(out_time) and _RE_TIME.match(in_time)):
        raise HTTPException(status_code=400, detail="date must be YYYY-MM-DD and times HH:MM:SS")
    reason = reason.strip()
    if not reason or len(reason) > 250:
        raise HTTPException(status_code=400, detail="reason is required (max 250 chars)")
    yn = lambda v: "YES" if v.strip().upper() == "YES" else "NO"
    return await _submit_outpass(
        "OUTPASS LOCAL", URL_OUTPASS_LOCAL,
        lambda: {
            f"{_OP}[hostotpiid_date]": date,
            f"{_OP}[hostotpiid_out_time]": out_time,
            f"{_OP}[hostotpiid_in_time]": in_time,
            f"{_OP}[hostotpiid_otpass_reason]": reason,
            f"{_OP}[hostotpiid_brekfast_required]": yn(breakfast),
            f"{_OP}[hostotpiid_lunch_required]": yn(lunch),
            f"{_OP}[hostotpiid_snack_required]": yn(snack),
            f"{_OP}[hostotpiid_dinner_required]": yn(dinner),
        },
        reason, f"{date} {out_time[:5]}", username, password, php_sess_id, csrf_cookie, device_id, server_id,
        "Local outpass applied successfully! Waiting for warden approval.",
    )


@app.post("/apply-outpass-home")
@_outpass_errors("OUTPASS HOME")
async def apply_outpass_home(
    out_datetime: str = Form(...),    # YYYY-MM-DD HH:MM:SS
    in_datetime: str = Form(...),     # YYYY-MM-DD HH:MM:SS
    reason: str = Form(...),
    username: str = Form(...),
    password: str = Form(...),
    php_sess_id: str = Form(default=""),
    csrf_cookie: str = Form(default=""),
    device_id: str = Form(default=""),
    server_id: str = Form(default="erp1"),
):
    if not (_RE_DATETIME.match(out_datetime) and _RE_DATETIME.match(in_datetime)):
        raise HTTPException(status_code=400, detail="datetimes must be YYYY-MM-DD HH:MM:SS")
    reason = reason.strip()
    if not reason or len(reason) > 250:
        raise HTTPException(status_code=400, detail="reason is required (max 250 chars)")
    return await _submit_outpass(
        "OUTPASS HOME", URL_OUTPASS_HOME,
        lambda: {
            f"{_OP}[hostotpiid_out_time]": out_datetime,
            f"{_OP}[hostotpiid_in_time]": in_datetime,
            f"{_OP}[hostotpiid_otpass_reason]": reason,
        },
        reason, out_datetime[:16], username, password, php_sess_id, csrf_cookie, device_id, server_id,
        "Home outpass applied successfully! Waiting for warden approval.",
    )


# ============================================================
# STUDENT PROFILE + HOSTEL STATUS (lets the app show outpass only to hostelers)
# ============================================================
URL_PROFILE = f"{BASE_URL}/index.php?r=studentinfo%2Fstudentprofileinfo%2Fviewprofileindi"


def _parse_profile(html: str) -> dict:
    """Only non-sensitive header fields; DOB, e-mail, blood group etc. are deliberately not returned."""
    soup = BeautifulSoup(html, "lxml")
    out = {"name": "", "university_id": "", "admission_date": "", "program": "", "regulation": ""}
    head = soup.select_one("div.fs-5.fw-medium")
    if head:
        lines = [t.strip() for t in head.get_text("\n").split("\n") if t.strip()]
        if lines:
            out["name"] = lines[0]
        for ln in lines[1:]:
            m = re.search(r"University ID\s*:\s*(\S+)", ln)
            if m:
                out["university_id"] = m.group(1)
    wanted = {"admission date": "admission_date", "program": "program", "regulation": "regulation"}
    for tr in soup.select("div.text-start table tr"):
        tds = tr.find_all("td")
        if len(tds) >= 2:
            key = tds[0].get_text(" ", strip=True).lower()
            if key in wanted:
                out[wanted[key]] = tds[1].get_text(" ", strip=True).lstrip(":").strip()
    return out


def _personal_tab(profile_html: str) -> tuple[str | None, str]:
    """(URL of the 'Personal Information' tab, page csrf token). The tab is an AJAX POST whose id is encrypted by the ERP."""
    soup = BeautifulSoup(profile_html, "lxml")
    url = None
    for btn in soup.find_all("button"):
        if "personal information" in btn.get_text(" ", strip=True).lower() and btn.get("href"):
            href = btn["href"].replace("&amp;", "&")
            url = href if href.startswith("http") else f"{BASE_URL}{href}"
            break
    meta = soup.find("meta", {"name": "csrf-token"})
    return url, (meta.get("content", "") if meta else "")


_PERSONAL_FIELDS = {
    "hostel status": "hostel_status",
    "campus": "campus",
    "major degree": "major_degree",
    "admission type": "admission_type",
    "current department :": "current_department",
    "gender": "gender",
}


def _parse_personal_tab(html: str) -> dict:
    """Only the fields the app needs; family names, caste, religion, identification marks etc. are not returned."""
    soup = BeautifulSoup(html, "lxml")
    out = {v: "" for v in _PERSONAL_FIELDS.values()}
    for tr in soup.find_all("tr"):
        tds = tr.find_all("td")
        if len(tds) >= 2:
            key = re.sub(r"\s+", " ", tds[0].get_text(" ", strip=True)).lower()
            if key in _PERSONAL_FIELDS:
                out[_PERSONAL_FIELDS[key]] = tds[1].get_text(" ", strip=True).lstrip(":").strip()
    return out


def _is_hosteller(status: str) -> bool:
    return bool(re.search(r"\bhost(?:e)?l", status.lower()))


@app.post("/fetch-profile")
@_outpass_errors("PROFILE")
async def fetch_profile(
    username: str = Form(...),
    password: str = Form(...),
    php_sess_id: str = Form(default=""),
    csrf_cookie: str = Form(default=""),
    device_id: str = Form(default=""),
    server_id: str = Form(default="erp1"),
):
    """Profile header + the ERP's own 'Hostel Status' field. is_hosteller drives whether the app shows outpass."""
    cookie_jar = _session_jar(php_sess_id, csrf_cookie, device_id, server_id)
    async with make_erp_client() as client:
        prof, cookie_jar = await _authed_get(client, URL_PROFILE, cookie_jar, username, password)
        tab_url, page_csrf = _personal_tab(prof.text)
        if not tab_url:
            raise HTTPException(status_code=502, detail="Could not find the Personal Information tab on the ERP profile page.")
        tab, cookie_jar = await _follow_redirects_collecting_cookies(
            client, "POST", tab_url, cookie_jar, timeout=20,
            headers={"X-Requested-With": "XMLHttpRequest", "X-CSRF-Token": page_csrf, "Origin": BASE_URL, "Referer": URL_PROFILE},
        )
        if is_login_failed(tab):
            raise HTTPException(status_code=401, detail="ERP session expired. Please re-login.")
        tab.raise_for_status()
    personal = _parse_personal_tab(tab.text)
    if not (personal["hostel_status"] or personal["campus"]):  # a profile without a hostel field still has a campus
        raise HTTPException(status_code=502, detail="Campus and Hostel Status not found on the ERP profile.")
    return {
        "success": True,
        **_session_response(cookie_jar, php_sess_id, device_id, server_id, unquote(csrf_cookie) if csrf_cookie else ""),
        "profile": {**_parse_profile(prof.text), **{k: v for k, v in personal.items() if k != "hostel_status"}},
        "hostel": {"status": personal["hostel_status"], "is_hosteller": _is_hosteller(personal["hostel_status"])},
    }


# ============================================================
# COURSE HANDOUTS: list for a semester + one handout's detail
# ============================================================
URL_HANDOUTS_PAGE = f"{BASE_URL}/index.php?r=studentinfo%2Fstudentcoursemappingmasterinfoview%2Fgetstudentcourseshandouts"
URL_HANDOUTS_LIST = URL_HANDOUTS_PAGE + "byid"

_HANDOUT_FIELDS = {
    "course title": "title",
    "course code": "code",
    "l-t-p-s structure": "ltps",
    "pre-requisite": "prerequisite",
    "credits": "credits",
    "course coordinator": "coordinator",
    "team of instructors": "instructors",
    "syllabus": "syllabus",
}
_PLAN_END = r"(?=<br>\s*<p><b>\s*(?:Lecture|Tutorial|Practical|Skilling)\s+Session wise|\Z)"


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _parse_handout_list(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    out = []
    for tr in soup.select("tbody tr"):
        tds = tr.find_all("td")
        if len(tds) < 6:
            continue
        link = tr.find("a", title="Handout")
        out.append({
            "sno": _clean(tds[0].get_text()),
            "course_code": _clean(tds[1].get_text()),
            "course_name": _clean(tds[2].get_text()),
            "offering_year": _clean(tds[3].get_text()),
            "semester": _clean(tds[4].get_text()),
            "offered_by": _clean(tds[5].get_text()),
            "target_href": link["href"] if link is not None and link.get("href") else "",
        })
    return out


def _table_rows(table) -> tuple[list[str], list[list[str]]]:
    """A table's OWN header and rows only (the handout nests tables inside each other)."""
    thead = table.find("thead", recursive=False)
    heads = [_clean(th.get_text(" ")) for th in thead.find_all("th")] if thead else []
    rows = []
    for section in [table, *table.find_all("tbody", recursive=False)]:
        for tr in section.find_all("tr", recursive=False):
            tds = tr.find_all("td", recursive=False)
            if tds:
                rows.append([_clean(td.get_text(" ")) for td in tds])
    return heads, rows


def _parse_handout(html: str) -> dict:
    """The ERP's handout page is badly nested HTML, so each section is read on its own."""
    soup = BeautifulSoup(html, "lxml")
    out = {"department": "", "term": "", **{v: "" for v in _HANDOUT_FIELDS.values()}}

    head = soup.select_one("th.course-handout")
    if head:
        lines = [_clean(t) for t in head.get_text("\n").split("\n") if _clean(t)]
        out["department"] = lines[0] if lines else ""
        out["term"] = lines[-1] if len(lines) > 2 else ""

    for tr in soup.find_all("tr"):
        tds = tr.find_all("td", recursive=False)
        if len(tds) != 2:
            continue
        key = _clean(tds[0].get_text(" ")).rstrip(":").strip().lower()
        field = _HANDOUT_FIELDS.get(key)
        if field and not out[field]:
            out[field] = _clean(tds[1].get_text(" ")).lstrip(":").strip()
    out["instructors"] = [n for n in (_clean(x) for x in out["instructors"].split(",")) if n]

    outcomes, faculty = [], []
    for table in soup.find_all("table"):
        heads = [h.lower() for h in _table_rows(table)[0]]
        if heads[:1] == ["co no"]:
            for row in _table_rows(table)[1]:
                if len(row) >= 4:
                    outcomes.append({"co": row[0], "outcome": row[1], "po": row[2], "btl": row[3]})
        elif heads[:1] == ["name of faculty"]:
            for row in _table_rows(table)[1]:
                if len(row) >= 3:
                    faculty.append({"name": row[0], "component": row[1], "sections": row[2]})
    out["outcomes"] = outcomes
    out["faculty"] = faculty

    plans = []
    for m in re.finditer(r"<b>\s*(Lecture|Tutorial|Practical|Skilling)\s+Course DELIVERY Plan:\s*</b>(.*?)" + _PLAN_END, html, re.S):
        kind, seg = m.group(1), m.group(2)
        table = BeautifulSoup(seg, "lxml").find("table") if "<table" in seg else None
        if table is None:
            continue
        heads, rows = _table_rows(table)
        if rows:
            plans.append({"kind": kind, "columns": heads, "rows": rows})
    out["plans"] = plans

    evaluation = []
    idx = html.find("<b>Evaluation Type</b>")
    if idx != -1:
        start, end = html.rfind("<table", 0, idx), html.find("</table>", idx)
        if start != -1 and end != -1:
            table = BeautifulSoup(html[start:end + 8], "lxml")
            current = None
            group_type, group_total = "", ""
            for tr in table.find_all("tr"):
                cells = [_clean(td.get_text(" ")) for td in tr.find_all("td", recursive=False)]
                if "Weightage" in cells:
                    i = cells.index("Weightage")
                    # the type cell is shared by every component of its group, so only the group's first row has it
                    if i >= 2:
                        group_type = _clean(re.split(r"Total\s*=", cells[0])[0])
                        total = re.search(r"Total\s*=\s*(\d+)", cells[0])
                        group_total = total.group(1) if total else ""
                    current = {
                        "type": group_type,
                        "total_percent": group_total,
                        "component": cells[i - 1] if i >= 1 else "",
                        "weightage": cells[i + 1] if len(cells) > i + 1 else "",
                        "date": cells[i + 2] if len(cells) > i + 2 else "",
                        "duration": cells[i + 3] if len(cells) > i + 3 else "",
                        "max_marks": "",
                    }
                    evaluation.append(current)
                elif cells and cells[0] == "Max Marks" and current and len(cells) > 1:
                    current["max_marks"] = cells[1]
    out["evaluation"] = evaluation
    return out


@app.post("/fetch-handouts")
@_outpass_errors("HANDOUTS")
async def fetch_handouts(
    username: str = Form(...),
    password: str = Form(...),
    php_sess_id: str = Form(default=""),
    csrf_cookie: str = Form(default=""),
    device_id: str = Form(default=""),
    server_id: str = Form(default="erp1"),
    academic_year_code: str = Form(default="29"),
    semester_id: str = Form(default="1"),
):
    """The semester's courses, each with the link to its handout."""
    if not (re.fullmatch(r"\d{1,3}", academic_year_code) and re.fullmatch(r"\d{1,2}", semester_id)):
        raise HTTPException(status_code=400, detail="Invalid academic year or semester.")
    cookie_jar = _session_jar(php_sess_id, csrf_cookie, device_id, server_id)
    async with make_erp_client() as client:
        page, cookie_jar = await _authed_get(client, URL_HANDOUTS_PAGE, cookie_jar, username, password)
        soup = BeautifulSoup(page.text, "lxml")
        meta = soup.find("meta", {"name": "csrf-token"})
        field = soup.find("input", {"name": "_csrf"})
        token = (meta.get("content", "") if meta else "") or (field.get("value", "") if field else "")
        if not token:
            raise HTTPException(status_code=502, detail="Could not read the ERP handouts page.")
        resp, cookie_jar = await _follow_redirects_collecting_cookies(
            client, "POST", URL_HANDOUTS_LIST, cookie_jar, timeout=30,
            data={"_csrf": token, "DynamicModel[academicyear]": academic_year_code, "DynamicModel[semester]": semester_id},
            headers={"X-Requested-With": "XMLHttpRequest", "X-CSRF-Token": token, "Referer": URL_HANDOUTS_PAGE, "Origin": BASE_URL},
        )
        if is_login_failed(resp):
            raise HTTPException(status_code=401, detail="ERP session expired. Please re-login.")
        resp.raise_for_status()
    return {
        "success": True,
        **_session_response(cookie_jar, php_sess_id, device_id, server_id, unquote(csrf_cookie) if csrf_cookie else ""),
        "courses": _parse_handout_list(resp.text),
    }


@app.post("/fetch-handout-detail")
@_outpass_errors("HANDOUT DETAIL")
async def fetch_handout_detail(
    target_href: str = Form(...),
    username: str = Form(...),
    password: str = Form(...),
    php_sess_id: str = Form(default=""),
    csrf_cookie: str = Form(default=""),
    device_id: str = Form(default=""),
    server_id: str = Form(default="erp1"),
):
    """One handout, parsed. target_href is exactly the link /fetch-handouts returned."""
    url = target_href if target_href.startswith("http") else f"{BASE_URL}{target_href}"
    if not url.startswith(BASE_URL) or "viewhandout" not in url:
        raise HTTPException(status_code=400, detail="Not a handout link.")
    cookie_jar = _session_jar(php_sess_id, csrf_cookie, device_id, server_id)
    async with make_erp_client() as client:
        resp, cookie_jar = await _authed_get(client, url, cookie_jar, username, password)
    handout = _parse_handout(resp.text)
    if not handout["title"]:
        raise HTTPException(status_code=404, detail="Handout not found. Refresh the list and try again.")
    return {
        "success": True,
        **_session_response(cookie_jar, php_sess_id, device_id, server_id, unquote(csrf_cookie) if csrf_cookie else ""),
        "handout": handout,
    }




# ============================================================
# OBSERVATORY & LATENCY TELEMETRY (MongoDB + In-Memory Fallback)
# ============================================================

_latency_pings_col = None
_latency_daily_col = None
_rooms_col = None
_room_sched_col = None
_users_col = None

ROOM_CAMPUSES = {"KLVZA", "KLAZIZ", "KLCDOE", "KLBCH"}
ROOM_TTL_SECONDS = 150 * 24 * 3600
_ROOM_DAYS = {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"}
_ROOM_RE = re.compile(r"Room\s*No\.?\s*[-:]?\s*([A-Za-z0-9]+)", re.I)

MONGODB_URI = os.environ.get("MONGODB_URI", "")
if _pymongo_available and MONGODB_URI:
    try:
        _mongo_client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=4000)
        _mongo_client.admin.command("ping")
        _obs_db = _mongo_client["timetablekl"]
        _latency_pings_col = _obs_db["latency_pings"]
        _latency_daily_col = _obs_db["latency_daily_rollups"]
        _rooms_col = _obs_db["room_occupancy"]
        _room_sched_col = _obs_db["room_schedule"]
        _users_col = _obs_db["daily_users"]
        # 30-day native TTL auto-expiry on raw latency pings (2592000 seconds)
        try:
            _latency_pings_col.create_index("timestamp", expireAfterSeconds=2592000)
            _latency_daily_col.create_index([("date", ASCENDING), ("route", ASCENDING)], unique=True)
            _latency_daily_col.create_index("route")
            _rooms_col.create_index(
                [("campus", ASCENDING), ("term", ASCENDING), ("room", ASCENDING), ("day", ASCENDING), ("slot", ASCENDING)],
                unique=True,
            )
            _rooms_col.create_index("last_seen", expireAfterSeconds=ROOM_TTL_SECONDS)  # classes that stop being reported age out
            _room_sched_col.create_index(
                [("campus", ASCENDING), ("ay", ASCENDING), ("sem", ASCENDING), ("room", ASCENDING)], unique=True
            )
            _users_col.create_index([("date", ASCENDING), ("uid", ASCENDING)], unique=True)
            _users_col.create_index("at", expireAfterSeconds=USERS_KEEP_DAYS * 24 * 3600)  # old days age out
        except Exception as idx_err:
            logger.debug(f"[LATENCY] Index setup notice: {idx_err}")
        logger.info("✅ MongoDB connected — latency observatory persistent.")
    except Exception as e:
        logger.error(f"[OBSERVATORY] MongoDB init failed, using in-memory fallback: {e}")
        _latency_pings_col = None
        _latency_daily_col = None
        _rooms_col = None
        _room_sched_col = None


# ------------------ ROOM OCCUPANCY (collecting data for a future "free classrooms" screen) ------------------
def extract_room_slots(timetable: dict) -> set:
    """{(day, slot, ROOM)} for every timetable cell that names a room, e.g. '24AD3107 - L - S-57 - RoomNo-C607'."""
    found = set()
    for day, slots in (timetable or {}).items():
        if day not in _ROOM_DAYS or not isinstance(slots, dict):
            continue
        for slot, cell in slots.items():
            if not isinstance(cell, str) or cell.strip() in ("", "-"):
                continue
            match = _ROOM_RE.search(cell)
            try:
                number = int(slot)
            except (TypeError, ValueError):
                continue
            if match and 1 <= number <= 20 and 2 <= len(match.group(1)) <= 12:
                found.add((day, number, match.group(1).upper()))
    return found


def record_room_usage(campus: str, academic_year_code: str, semester_id: str, timetable: dict) -> None:
    """Remember that these rooms have a class at these slots. Taken from the timetable we just read from the ERP
    (not from anything the app uploads); no student ID is stored. Only a class can be recorded: a room with no
    record is simply unknown, not proven free. Runs in the background and never affects the response."""
    campus = (campus or "").strip().upper()
    if _rooms_col is None or campus not in ROOM_CAMPUSES:
        return
    entries = extract_room_slots(timetable)
    if not entries:
        return
    term = f"{academic_year_code}-{semester_id}"

    def _bg_worker():
        try:
            now = datetime.datetime.utcnow()
            new = 0
            for day, slot, room in entries:
                try:
                    result = _rooms_col.update_one(
                        {"campus": campus, "term": term, "room": room, "day": day, "slot": slot},
                        {"$set": {"last_seen": now}, "$setOnInsert": {"first_seen": now}},
                        upsert=True,
                    )
                    new += 1 if result.upserted_id is not None else 0
                except DuplicateKeyError:
                    pass  # another student's sync created the same record a moment earlier
            logger.info(f"[ROOMS] {campus} {term}: {len(entries)} class slots seen, {new} new")
        except Exception as e:
            logger.warning(f"[ROOMS] could not record room usage: {e}")

    threading.Thread(target=_bg_worker, daemon=True).start()


# ------------------ ROOM SCHEDULE FROM THE ERP (the "free classrooms" source of truth) ------------------
# One logged-in fetch per campus, a few times a day, into Mongo. Students never trigger it.
ROOMS_ERP_BASE = os.environ.get("ROOMS_ERP_BASE", "https://erp.kluniversity.in")
ROOMS_ERP_USER = os.environ.get("ROOMS_ERP_USER", "")
ROOMS_ERP_PASS = os.environ.get("ROOMS_ERP_PASS", "")
# campus code the app saves -> the ERP's number for that campus: Vijayawada, Aziznagar, Bachupally
ROOMS_CAMPUSES = {
    code.strip().upper(): camp.strip()
    for code, camp in (pair.split(":") for pair in os.environ.get("ROOMS_CAMPUSES", "KLVZA:1,KLAZIZ:2,KLBCH:5").split(",") if ":" in pair)
}
ROOMS_ACADEMIC_YEAR = os.environ.get("ROOMS_ACADEMIC_YEAR", "29")  # ERP's id for 2026-2027
ROOMS_SEMESTER = os.environ.get("ROOMS_SEMESTER", "2")          # 1 = odd, 2 = even
ROOMS_REFRESH_HOURS = float(os.environ.get("ROOMS_REFRESH_HOURS", "6"))
ROOMS_MIN_ROOMS = 10  # a fetch with fewer rooms than this, or under half of what we already hold, went wrong; keep the old data
_ROOM_PART_RE = re.compile(r"^(.*?)\s*-\s*(MA|A|B|C|D)$", re.I)
_ROOM_SLOTS = 7 * 24  # Mon..Sun x 24 slots, in the ERP's column order


def parse_room_schedule(html: str) -> dict:
    """{ROOM: {"name", "parts", "busy"}} where busy is 168 chars of 0/1 (day*24 + slot-1; Mon=0..Sun=6).
    A room's parts (C408-A, -B, -C, -D, -MA) are merged: busy if ANY part has a class. R505A and R505B stay separate rooms."""
    rooms: dict = {}
    import lxml.html  # much faster than BeautifulSoup for ~200k cells
    for tr in lxml.html.fromstring(html).xpath("//table//tbody/tr"):
        cells = [" ".join(td.text_content().split()) for td in tr.xpath("./td")]
        if len(cells) != _ROOM_SLOTS + 1:
            continue
        raw = cells[0].strip()
        match = _ROOM_PART_RE.match(raw)
        base, part = (match.group(1), match.group(2).upper()) if match else (raw, "")
        key = re.sub(r"\s+", "", base).upper()
        if not key:
            continue
        busy = [c not in ("", "-") for c in cells[1:]]
        room = rooms.setdefault(key, {"name": base.strip(), "parts": set(), "busy": [False] * _ROOM_SLOTS})
        room["parts"].add(part or "-")
        room["busy"] = [a or b for a, b in zip(room["busy"], busy)]
    return {
        k: {"name": v["name"], "parts": sorted(v["parts"]), "busy": "".join("1" if b else "0" for b in v["busy"])}
        for k, v in rooms.items()
    }


def store_room_schedule(campus: str, rooms: dict) -> int:
    """Upsert every room, then drop rooms that vanished from this fetch. Old data stays readable the whole time."""
    started = datetime.datetime.utcnow()
    for key, room in rooms.items():
        _room_sched_col.update_one(
            {"campus": campus, "ay": ROOMS_ACADEMIC_YEAR, "sem": ROOMS_SEMESTER, "room": key},
            {"$set": {"name": room["name"], "parts": room["parts"], "busy": room["busy"], "fetched_at": started}},
            upsert=True,
        )
    _room_sched_col.delete_many({
        "campus": campus, "ay": ROOMS_ACADEMIC_YEAR, "sem": ROOMS_SEMESTER, "fetched_at": {"$lt": started},
    })
    return len(rooms)


def _rooms_url(route: str, camp_id: str) -> str:
    return (
        f"{ROOMS_ERP_BASE}/index.php?r=timetables%2Funiversitymasteracademictimetableview%2F{route}"
        f"&UniversityMasterAcademicTimetableView%5Bcampid%5D={camp_id}"
        f"&UniversityMasterAcademicTimetableView%5Bacademicyear%5D={ROOMS_ACADEMIC_YEAR}"
        f"&UniversityMasterAcademicTimetableView%5Bsemesterid%5D={ROOMS_SEMESTER}&DynamicModel%5Bdownload_type%5D="
    )


async def _refresh_one_campus(client: httpx.AsyncClient, cookies: dict, campus: str, camp_id: str) -> int:
    started = time.time()
    page = _rooms_url("indexroomdaywisesearch", camp_id)
    landing, cookies = await _follow_redirects_collecting_cookies(client, "GET", page, cookies, timeout=60)
    csrf = extract_csrf(landing.text)
    headers = {"X-Requested-With": "XMLHttpRequest", "Referer": page, "Accept": "text/html, */*; q=0.01"}
    if csrf:
        headers["X-CSRF-Token"] = csrf
    res, cookies = await _follow_redirects_collecting_cookies(
        client, "GET", _rooms_url("roomtimetablealldaysget", camp_id), cookies, timeout=90, headers=headers
    )
    if res.status_code != 200 or is_login_failed(res):
        raise RuntimeError(f"room timetable request failed (status {res.status_code})")
    rooms = await asyncio.to_thread(parse_room_schedule, res.text)
    held = await asyncio.to_thread(
        _room_sched_col.count_documents, {"campus": campus, "ay": ROOMS_ACADEMIC_YEAR, "sem": ROOMS_SEMESTER}
    )
    need = max(ROOMS_MIN_ROOMS, held // 2)
    if len(rooms) < need:
        raise RuntimeError(f"only {len(rooms)} rooms parsed (expected at least {need}); keeping the old data")
    saved = await asyncio.to_thread(store_room_schedule, campus, rooms)
    _rooms_api_cache.pop(campus, None)
    logger.info(f"[ROOMS] {campus}: {saved} rooms refreshed in {time.time() - started:.1f}s")
    return saved


async def refresh_room_schedule() -> dict:
    """Log in once, then refresh every campus. One campus failing doesn't stop the others. -> {campus: rooms saved}"""
    if _room_sched_col is None:
        raise RuntimeError("MongoDB is not connected")
    if not (ROOMS_ERP_USER and ROOMS_ERP_PASS):
        raise RuntimeError("ROOMS_ERP_USER / ROOMS_ERP_PASS are not set")
    _response, cookies = await _login_worker(ROOMS_ERP_USER, ROOMS_ERP_PASS, ROOMS_ERP_BASE)
    done, failed = {}, {}
    async with _new_login_client() as client:
        for campus, camp_id in ROOMS_CAMPUSES.items():
            try:
                done[campus] = await _refresh_one_campus(client, cookies, campus, camp_id)
            except Exception as e:
                failed[campus] = repr(e)
                logger.warning(f"[ROOMS] {campus} failed: {e!r}")
    if failed and not done:
        raise RuntimeError(f"no campus refreshed: {failed}")
    return done


async def _room_schedule_loop():
    await asyncio.sleep(20)  # let the app finish starting
    while True:
        try:
            await refresh_room_schedule()
            wait = ROOMS_REFRESH_HOURS * 3600
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"[ROOMS] schedule refresh failed: {e!r}; trying again in 15 minutes")
            wait = 900
        await asyncio.sleep(wait)


# What the app reads: a campus's schedule for slots 1-11 in one small response (the app works out "free rooms" itself).
ROOMS_API_SLOTS = 11
ROOMS_API_CACHE_SECONDS = 300
_rooms_api_cache: dict = {}  # campus -> {"at": time, "body": dict}


def _rooms_api_body(campus: str) -> dict:
    docs = list(_room_sched_col.find(
        {"campus": campus, "ay": ROOMS_ACADEMIC_YEAR, "sem": ROOMS_SEMESTER},
        {"_id": 0, "name": 1, "busy": 1, "fetched_at": 1},
    ))
    rooms = []
    for d in sorted(docs, key=lambda d: d["name"]):
        busy = d["busy"]
        # keep slots 1..ROOMS_API_SLOTS of each of the 7 days
        rooms.append([d["name"], "".join(busy[day * 24: day * 24 + ROOMS_API_SLOTS] for day in range(7))])
    fetched = max((d["fetched_at"] for d in docs), default=None)
    return {
        "campus": campus, "slots": ROOMS_API_SLOTS,
        "fetched_at": fetched.strftime("%Y-%m-%dT%H:%M:%SZ") if fetched else None,
        "rooms": rooms,
    }


@app.get("/room-schedule")
async def room_schedule(campus: str = "KLVZA"):
    """Busy/free grid of every room (Mon..Sun x slots 1-11; '1' = a class is scheduled). Cached for a few minutes."""
    campus = campus.strip().upper()
    if campus not in ROOMS_CAMPUSES:
        raise HTTPException(status_code=404, detail="No room data for that campus.")
    if _room_sched_col is None:
        raise HTTPException(status_code=503, detail="Room data is not available right now.")
    now = time.time()
    cached = _rooms_api_cache.get(campus)
    if cached is None or now - cached["at"] > ROOMS_API_CACHE_SECONDS:
        body = await asyncio.to_thread(_rooms_api_body, campus)
        if not body["rooms"]:
            raise HTTPException(status_code=503, detail="Room data has not been loaded yet.")
        cached = _rooms_api_cache[campus] = {"at": now, "body": body}
    return JSONResponse(cached["body"], headers={"Cache-Control": f"public, max-age={ROOMS_API_CACHE_SECONDS}"})

_mem_latency_rollups = {}  # (date, route) -> stats dict

def record_latency(route_key: str, latency_ms: float, status_code: int = 200) -> None:
    """Non-blocking background telemetry logger: saves to MongoDB or in-memory fallback."""
    def _bg_worker():
        try:
            now = datetime.datetime.utcnow()
            today_str = now.strftime("%Y-%m-%d")
            lat = round(float(latency_ms), 2)

            if _latency_pings_col is not None and _latency_daily_col is not None:
                try:
                    _latency_pings_col.insert_one({
                        "route": route_key,
                        "latency_ms": lat,
                        "status_code": status_code,
                        "timestamp": now
                    })
                except Exception:
                    pass

                _latency_daily_col.update_one(
                    {"date": today_str, "route": route_key},
                    {
                        "$inc": {"count": 1, "total_latency_ms": lat},
                        "$min": {"min_latency_ms": lat},
                        "$max": {"max_latency_ms": lat},
                        "$set": {"last_updated": now}
                    },
                    upsert=True
                )
            else:
                key = (today_str, route_key)
                if key not in _mem_latency_rollups:
                    _mem_latency_rollups[key] = {
                        "count": 1,
                        "total_latency_ms": lat,
                        "min_latency_ms": lat,
                        "max_latency_ms": lat,
                        "last_updated": now
                    }
                else:
                    item = _mem_latency_rollups[key]
                    item["count"] += 1
                    item["total_latency_ms"] += lat
                    item["min_latency_ms"] = min(item["min_latency_ms"], lat)
                    item["max_latency_ms"] = max(item["max_latency_ms"], lat)
                    item["last_updated"] = now
        except Exception as err:
            logger.debug(f"[LATENCY] Telemetry record error: {err}")

    threading.Thread(target=_bg_worker, daemon=True).start()


# ============================================================
# R1 BENCHMARK OBSERVATORY & STATUS WEBSITE
# ============================================================

_BENCHMARK_ROUTES = [
    {"key": "timetable", "name": "Timetable", "path": "/fetch-timetable"},
    {"key": "attendance", "name": "Attendance", "path": "/fetch-attendance"},
    {"key": "cgpa", "name": "CGPA Ledger", "path": "/fetch-cgpa"},
    {"key": "internal_marks", "name": "Internal Marks", "path": "/fetch-marks-detail"},
    {"key": "internals_list", "name": "Internals List", "path": "/fetch-internals"},
    {"key": "internals_component", "name": "Internal Component", "path": "/fetch-internal-component"},
]

def get_benchmark_stats(time_range: str = "all") -> dict:
    """Aggregates latency metrics across 4 core routes from MongoDB (or in-memory fallback)."""
    now = datetime.datetime.utcnow()
    today_str = now.strftime("%Y-%m-%d")
    by_route = {}

    if time_range == "24h":
        if _latency_pings_col is not None:
            cutoff = now - datetime.timedelta(hours=24)
            pipeline = [
                {"$match": {"timestamp": {"$gte": cutoff}}},
                {"$group": {
                    "_id": "$route",
                    "count": {"$sum": 1},
                    "total_ms": {"$sum": "$latency_ms"},
                    "min_ms": {"$min": "$latency_ms"},
                    "max_ms": {"$max": "$latency_ms"},
                    "last_updated": {"$max": "$timestamp"}
                }}
            ]
            try:
                results = list(_latency_pings_col.aggregate(pipeline))
                by_route = {r["_id"]: r for r in results}
            except Exception as e:
                logger.debug(f"[LATENCY STATS] 24h ping agg error: {e}")
        if not by_route and _latency_daily_col is not None:
            try:
                results = list(_latency_daily_col.find({"date": today_str}))
                by_route = {
                    r["route"]: {
                        "_id": r["route"],
                        "count": r.get("count", 0),
                        "total_ms": r.get("total_latency_ms", 0.0),
                        "min_ms": r.get("min_latency_ms", 0.0),
                        "max_ms": r.get("max_latency_ms", 0.0),
                        "last_updated": r.get("last_updated")
                    }
                    for r in results
                }
            except Exception:
                pass
    else:
        match_filter = {}
        if time_range == "10d":
            start_date = (now.date() - datetime.timedelta(days=9)).strftime("%Y-%m-%d")
            match_filter = {"date": {"$gte": start_date}}
        elif time_range == "30d":
            start_date = (now.date() - datetime.timedelta(days=29)).strftime("%Y-%m-%d")
            match_filter = {"date": {"$gte": start_date}}

        if _latency_daily_col is not None:
            pipeline = [
                {"$match": match_filter},
                {"$group": {
                    "_id": "$route",
                    "count": {"$sum": "$count"},
                    "total_ms": {"$sum": "$total_latency_ms"},
                    "min_ms": {"$min": "$min_latency_ms"},
                    "max_ms": {"$max": "$max_latency_ms"},
                    "last_updated": {"$max": "$last_updated"}
                }}
            ]
            try:
                results = list(_latency_daily_col.aggregate(pipeline))
                by_route = {r["_id"]: r for r in results}
            except Exception as e:
                logger.debug(f"[LATENCY STATS] daily agg error: {e}")

    # Fallback to in-memory store if MongoDB returned no rows
    if not by_route and _mem_latency_rollups:
        mem_grouped = {}
        for (d_str, r_key), item in _mem_latency_rollups.items():
            if time_range == "24h" and d_str != today_str:
                continue
            if time_range == "10d":
                start_d = (now.date() - datetime.timedelta(days=9)).strftime("%Y-%m-%d")
                if d_str < start_d:
                    continue
            if time_range == "30d":
                start_d = (now.date() - datetime.timedelta(days=29)).strftime("%Y-%m-%d")
                if d_str < start_d:
                    continue

            if r_key not in mem_grouped:
                mem_grouped[r_key] = {
                    "_id": r_key,
                    "count": 0,
                    "total_ms": 0.0,
                    "min_ms": item["min_latency_ms"],
                    "max_ms": item["max_latency_ms"],
                    "last_updated": item["last_updated"]
                }
            g = mem_grouped[r_key]
            g["count"] += item["count"]
            g["total_ms"] += item["total_latency_ms"]
            g["min_ms"] = min(g["min_ms"], item["min_latency_ms"])
            g["max_ms"] = max(g["max_ms"], item["max_latency_ms"])
            g["last_updated"] = item["last_updated"]
        by_route = mem_grouped

    route_stats = []
    total_all_requests = 0
    total_all_ms = 0.0

    for r in _BENCHMARK_ROUTES:
        r_key = r["key"]
        data = by_route.get(r_key, {})
        cnt = data.get("count", 0)
        tot = data.get("total_ms", 0.0)
        min_val = data.get("min_ms", 0.0) if cnt > 0 else 0.0
        max_val = data.get("max_ms", 0.0) if cnt > 0 else 0.0
        avg_val = round(tot / cnt, 1) if cnt > 0 else 0.0
        last_up = data.get("last_updated")
        if isinstance(last_up, datetime.datetime):
            last_up_str = last_up.strftime("%Y-%m-%d %H:%M:%S UTC")
        else:
            last_up_str = "None"

        total_all_requests += cnt
        total_all_ms += tot

        route_stats.append({
            "key": r_key,
            "name": r["name"],
            "path": r["path"],
            "count": cnt,
            "avg_ms": avg_val,
            "min_ms": round(min_val, 1),
            "max_ms": round(max_val, 1),
            "last_updated": last_up_str
        })

    overall_avg = round(total_all_ms / total_all_requests, 1) if total_all_requests > 0 else 0.0

    return {
        "success": True,
        "time_range": time_range,
        "total_requests": total_all_requests,
        "overall_avg_ms": overall_avg,
        "database": "MongoDB Atlas" if _latency_daily_col is not None else "In-Memory",
        "routes": route_stats,
        "server_time": now.strftime("%Y-%m-%d %H:%M:%S UTC")
    }

# ------------------ DAILY ACTIVE USERS (anonymous) ------------------
# One count per person per day, across every endpoint, so we know roughly how many students use the app.
# Friend lookups (form field friend=1) are not counted.
# The ID (upper/lower case ignored) and the date are stored in the daily_users collection. A person counts once
# the server has answered one of their requests successfully (a wrong password or a random ID typed into the
# form doesn't count).
# This counts people who reached the server that day; someone who only opens the app and reads what is already
# saved on their phone does not call the server, so it is a floor on daily users, not the full number.
STATS_KEY = os.environ.get("STATS_KEY", "")
USERS_KEEP_DAYS = 120
_USER_ID_RE = re.compile(r"^[A-Za-z0-9]{6,20}$")
# The campuses the stats page lists by name. Anyone else with a campus goes under "other"; requests that carry no
# campus at all (an app version from before the campus was sent, or a profile not read yet) go under "unknown".
USER_CAMPUSES = tuple(c.strip().upper() for c in os.environ.get("USER_CAMPUSES", "KLVZA,KLAZIZ,KLBCH").split(",") if c.strip())
_CAMPUS_RE = re.compile(r"^[A-Z0-9]{2,12}$")


def _form_field(content_type: str, body: bytes, name: str) -> str:
    """One field of a form post. The app sends multipart/form-data; plain url-encoded forms work too."""
    if "multipart/form-data" in content_type:
        pattern = rb'name="' + re.escape(name.encode()) + rb'"[^\r\n]*\r?\n\r?\n(.*?)\r?\n--'
        found = re.search(pattern, body, re.S)
        return found.group(1).decode("utf-8", "ignore").strip() if found else ""
    form = urllib.parse.parse_qs(body.decode("utf-8", "ignore"))
    return (form.get(name) or [""])[0].strip()
_IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
_users_seen: dict = {"date": "", "ids": {}}  # today: id -> campus stored for it ("" if none yet), so the database is hit once per person


def _today_ist() -> str:
    return datetime.datetime.now(_IST).strftime("%Y-%m-%d")


def _anon_id(username: str) -> str:
    return username.strip().lower()


def _record_user_sync(date: str, uid: str, campus: str):
    if _users_col is None:
        return
    try:
        _users_col.update_one(
            {"date": date, "uid": uid},
            {"$setOnInsert": {"at": datetime.datetime.now(datetime.timezone.utc)}},
            upsert=True,
        )
        if campus:
            # fills in a missing campus; one that is already stored is never replaced or removed
            _users_col.update_one({"date": date, "uid": uid, "campus": {"$exists": False}}, {"$set": {"campus": campus}})
    except Exception as err:  # counting must never affect a request
        logger.warning(f"[USERS] could not record: {err}")


async def note_user(username: str, campus: str = ""):
    """Counts this ID once for today, with its campus when the request carried one."""
    if not username or not _USER_ID_RE.match(username.strip()):
        return
    date = _today_ist()
    if _users_seen["date"] != date:
        _users_seen["date"] = date
        _users_seen["ids"] = {}
    campus = (campus or "").strip().upper()
    if not _CAMPUS_RE.match(campus):
        campus = ""
    uid = _anon_id(username)
    stored = _users_seen["ids"].get(uid)
    # nothing new to write: already counted, and either it has a campus or this request has none to add
    if stored is not None and (stored or not campus):
        return
    _users_seen["ids"][uid] = campus
    await asyncio.to_thread(_record_user_sync, date, uid, campus)


class UserCountMiddleware:
    """Reads the username from form posts as they pass through (the request is forwarded untouched) and counts it
    when the answer is a success."""

    MAX_BODY = 64 * 1024

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)

        chunks, size = [], 0

        async def tee_receive():
            nonlocal size
            message = await receive()
            if message["type"] == "http.request" and size < self.MAX_BODY:
                piece = message.get("body", b"")
                chunks.append(piece)
                size += len(piece)
            return message

        status = {"code": 0}

        async def tee_send(message):
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
            await send(message)

        try:
            await self.app(scope, tee_receive, tee_send)
        finally:
            if 200 <= status["code"] < 400 and chunks:
                try:
                    content_type = dict(scope.get("headers") or []).get(b"content-type", b"").decode("latin-1").lower()
                    body = b"".join(chunks)
                    # the app marks a lookup of someone else's ID (a friend): that person didn't use the app
                    if _form_field(content_type, body, "friend") != "1":
                        await note_user(_form_field(content_type, body, "username"), _form_field(content_type, body, "campus"))
                except Exception as err:
                    logger.warning(f"[USERS] could not read the request: {err}")


app.add_middleware(UserCountMiddleware)


def _campus_bucket(campus: str) -> str:
    if not campus:
        return "unknown"  # no campus sent: an older app version, or the profile has not been read yet
    return campus if campus in USER_CAMPUSES else "other"


def _split_by_campus(counts: dict) -> dict:
    """{raw campus: people} -> one count for each listed campus, plus "other" and "unknown"."""
    split = {name: 0 for name in USER_CAMPUSES}
    split["other"] = 0
    split["unknown"] = 0
    for campus, people in counts.items():
        split[_campus_bucket(campus)] += people
    return split


@app.get("/stats/daily-users")
async def daily_users(key: str = "", days: int = 30):
    """Unique people per day (IST), newest first, in total and by campus. Needs STATS_KEY."""
    if not STATS_KEY or not hmac.compare_digest(key.encode(), STATS_KEY.encode()):
        raise HTTPException(status_code=404, detail="Not found")
    days = max(1, min(days, USERS_KEEP_DAYS))
    if _users_col is None:
        today = _today_ist()
        counts: dict = {}
        if _users_seen["date"] == today:
            for campus in _users_seen["ids"].values():
                counts[campus] = counts.get(campus, 0) + 1
        return {"database": "none", "days": [{"date": today, "users": sum(counts.values()), "campuses": _split_by_campus(counts)}]}
    since = (datetime.datetime.now(_IST) - datetime.timedelta(days=days - 1)).strftime("%Y-%m-%d")
    rows = await asyncio.to_thread(
        lambda: list(
            _users_col.aggregate(
                [
                    {"$match": {"date": {"$gte": since}}},
                    {"$group": {"_id": {"date": "$date", "campus": {"$ifNull": ["$campus", ""]}}, "people": {"$sum": 1}}},
                ]
            )
        )
    )
    per_day: dict = {}
    for row in rows:
        per_day.setdefault(row["_id"]["date"], {})[row["_id"]["campus"]] = row["people"]
    return {
        "days": [
            {"date": date, "users": sum(counts.values()), "campuses": _split_by_campus(counts)}
            for date, counts in sorted(per_day.items(), reverse=True)
        ]
    }


@app.get("/api/benchmarks/stats")
async def api_benchmarks_stats(range: str = "all"):
    """JSON API endpoint returning live latency statistics and rolling averages."""
    clean_range = range.lower().strip()
    if clean_range not in ("24h", "10d", "30d", "all"):
        clean_range = "all"
    stats = get_benchmark_stats(clean_range)
    return JSONResponse(content=stats)

@app.get("/benchmarks", response_class=HTMLResponse)
@app.get("/benchmarks/", response_class=HTMLResponse)
@app.get("/status", response_class=HTMLResponse)
async def benchmarks_website():
    """Serves the complete retro-terminal benchmark and latency dashboard."""
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>TimeTableKL · R1 Benchmark Observatory</title>
    <style>
        :root {
            --bg-color: #F6F4EE;
            --text-color: #111111;
            --border-color: #D3CEBE;
            --pill-bg: #EAE6D9;
            --bar-color: #0284C7;
            --bar-accent: #E25C27;
            --active-tab-bg: #111111;
            --active-tab-text: #F6F4EE;
            --grid-line: #E2DDD0;
            --card-bg: #FFFFFF;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: ui-monospace, "SF Mono", "Cascadia Code", "JetBrains Mono", Menlo, Consolas, monospace;
        }

        body {
            background-color: var(--bg-color);
            color: var(--text-color);
            padding: 24px 20px 60px;
            max-width: 1180px;
            margin: 0 auto;
            -webkit-font-smoothing: antialiased;
        }

        /* TABS HEADER */
        .tabs-nav {
            display: flex;
            flex-wrap: wrap;
            gap: 2px;
            background-color: var(--border-color);
            padding: 1px;
            border: 1px solid var(--border-color);
            margin-bottom: 28px;
        }

        .tab-button {
            background-color: var(--pill-bg);
            color: #444;
            border: none;
            padding: 9px 18px;
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 0.5px;
            cursor: pointer;
            transition: all 0.15s ease;
            text-transform: uppercase;
        }

        .tab-button:hover {
            background-color: #DFDAC9;
            color: #000;
        }

        .tab-button.active {
            background-color: var(--active-tab-bg);
            color: var(--active-tab-text);
        }

        /* HEADER & FILTERS */
        .main-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            flex-wrap: wrap;
            gap: 16px;
            margin-bottom: 12px;
        }

        .title-row {
            display: flex;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
        }

        h1 {
            font-size: 20px;
            font-weight: 900;
            letter-spacing: 0.5px;
            text-transform: uppercase;
        }

        .metric-badge {
            background: #111;
            color: #fff;
            padding: 4px 10px;
            font-size: 11px;
            font-weight: 700;
            border-radius: 3px;
            display: inline-flex;
            align-items: center;
            gap: 4px;
        }

        .subtitle {
            font-size: 13px;
            color: #555;
            margin-top: 4px;
        }

        /* FILTER CONTROLS */
        .range-controls {
            display: flex;
            gap: 6px;
            align-items: center;
        }

        .range-btn {
            background: transparent;
            border: 1px solid #111;
            color: #111;
            padding: 5px 12px;
            font-size: 11px;
            font-weight: 800;
            cursor: pointer;
            text-transform: uppercase;
            transition: all 0.1s ease;
        }

        .range-btn.active, .range-btn:hover {
            background: #111;
            color: #fff;
        }

        /* VERDICT BANNER */
        .verdict-banner {
            background-color: #111;
            color: #fff;
            padding: 16px 20px;
            border-radius: 4px;
            margin: 20px 0 32px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
        }

        .verdict-text {
            display: flex;
            flex-direction: column;
            gap: 4px;
        }

        .verdict-tag {
            font-size: 10px;
            color: #e25c27;
            font-weight: 800;
            letter-spacing: 1px;
            text-transform: uppercase;
        }

        .verdict-message {
            font-size: 14px;
            font-weight: 700;
        }

        .verdict-meta {
            font-size: 12px;
            color: #999;
            text-align: right;
        }

        /* CHART CONTAINER */
        .chart-card {
            background: #FAF8F5;
            border: 1px solid var(--border-color);
            padding: 32px 24px 20px;
            margin-bottom: 32px;
            position: relative;
        }

        .legend-row {
            display: flex;
            justify-content: flex-end;
            align-items: center;
            gap: 16px;
            margin-bottom: 24px;
            font-size: 12px;
            font-weight: 700;
        }

        .legend-item {
            display: flex;
            align-items: center;
            gap: 6px;
        }

        .legend-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
        }

        .chart-viewport {
            height: 360px;
            position: relative;
            display: flex;
            margin-left: 70px;
            margin-bottom: 40px;
            border-bottom: 2px solid #333;
        }

        /* Y-AXIS GRID */
        .y-axis {
            position: absolute;
            left: -70px;
            top: 0;
            bottom: 0;
            width: 60px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            pointer-events: none;
        }

        .y-label {
            font-size: 11px;
            color: #666;
            text-align: right;
            line-height: 1;
        }

        .grid-lines {
            position: absolute;
            left: 0;
            right: 0;
            top: 0;
            bottom: 0;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            pointer-events: none;
        }

        .grid-line {
            width: 100%;
            height: 1px;
            border-top: 1px dashed var(--grid-line);
        }

        /* BARS AREA */
        .bars-container {
            position: relative;
            z-index: 2;
            width: 100%;
            height: 100%;
            display: flex;
            justify-content: space-around;
            align-items: flex-end;
        }

        .bar-group {
            display: flex;
            flex-direction: column;
            align-items: center;
            height: 100%;
            justify-content: flex-end;
            width: 120px;
            position: relative;
        }

        .bar-fill {
            width: 44px;
            background-color: var(--bar-color);
            transition: height 0.6s cubic-bezier(0.16, 1, 0.3, 1);
            position: relative;
            cursor: pointer;
            border-top: 2px solid #015f91;
        }

        .bar-fill:hover {
            opacity: 0.9;
            filter: brightness(1.1);
        }

        .bar-value {
            position: absolute;
            top: -24px;
            left: 50%;
            transform: translateX(-50%);
            font-size: 11px;
            font-weight: 800;
            color: #111;
            white-space: nowrap;
        }

        .route-label {
            position: absolute;
            bottom: -32px;
            left: 50%;
            transform: translateX(-50%);
            font-size: 12px;
            font-weight: 700;
            white-space: nowrap;
            color: #222;
        }

        /* CARDS TABLE */
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }

        .stat-card {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            padding: 16px;
        }

        .stat-card-title {
            font-size: 11px;
            color: #666;
            text-transform: uppercase;
            font-weight: 700;
            margin-bottom: 6px;
        }

        .stat-card-value {
            font-size: 22px;
            font-weight: 900;
            color: #111;
        }

        .stat-card-sub {
            font-size: 11px;
            color: #777;
            margin-top: 4px;
        }

        /* DATA TABLE */
        .table-card {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            overflow-x: auto;
        }

        table {
            width: 100%;
            border-collapse: collapse;
            font-size: 12px;
            text-align: left;
        }

        th {
            background-color: var(--pill-bg);
            padding: 12px 16px;
            border-bottom: 1px solid var(--border-color);
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        td {
            padding: 12px 16px;
            border-bottom: 1px solid #ECE7DA;
            color: #222;
        }

        tr:hover td {
            background-color: #FAF8F2;
        }

        .status-pill {
            display: inline-block;
            padding: 3px 8px;
            font-size: 10px;
            font-weight: 800;
            border-radius: 2px;
            background: #E6F4EA;
            color: #137333;
        }

        /* FOOTER */
        .footer {
            margin-top: 32px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 11px;
            color: #777;
            border-top: 1px solid var(--border-color);
            padding-top: 16px;
            flex-wrap: wrap;
            gap: 8px;
        }

        .refresh-btn {
            background: #111;
            color: #fff;
            border: none;
            padding: 6px 12px;
            font-size: 11px;
            font-weight: 700;
            cursor: pointer;
        }
    </style>
</head>
<body>

    <!-- NAVIGATION TABS -->
    <div class="tabs-nav">
        <button class="tab-button" onclick="selectTab(1)">[01] TIMETABLE GRAPH</button>
        <button class="tab-button" onclick="selectTab(2)">[02] ATTENDANCE GRAPH</button>
        <button class="tab-button" onclick="selectTab(3)">[03] CGPA GRAPH</button>
        <button class="tab-button active" onclick="selectTab(4)">[04] ALL-ROUTES SPECTRUM</button>
        <button class="tab-button" onclick="selectTab(5)">[05] PEAK CONCURRENCY (RPS)</button>
    </div>

    <!-- MAIN HEADER -->
    <div class="main-header">
        <div>
            <div class="title-row">
                <h1 id="view-title">ALL-ROUTES LATENCY SPECTRUM (SINGLE REQUEST)</h1>
                <span class="metric-badge">&darr; LOWER IS BETTER (MS)</span>
            </div>
            <div class="subtitle" id="view-subtitle">Continuous live latency telemetry · Real student traffic via EC2 & KL ERP</div>
        </div>

        <div class="range-controls">
            <button class="range-btn" onclick="setRange('24h')">LAST 24H</button>
            <button class="range-btn" onclick="setRange('10d')">LAST 10 DAYS</button>
            <button class="range-btn" onclick="setRange('30d')">LAST 30 DAYS</button>
            <button class="range-btn active" onclick="setRange('all')">ALL TIME</button>
        </div>
    </div>

    <!-- VERDICT BANNER -->
    <div class="verdict-banner">
        <div class="verdict-text">
            <div class="verdict-tag">VERDICT // LOWER IS BETTER (ms)</div>
            <div class="verdict-message" id="verdict-msg">R1 Telemetry Engine — Live continuous sample averages over 4 core routes</div>
        </div>
        <div class="verdict-meta" id="verdict-meta">
            Database: Connecting...<br>
            Updated: Just now
        </div>
    </div>

    <!-- SUMMARY CARDS -->
    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-card-title">Total Requests Sampled</div>
            <div class="stat-card-value" id="card-total-req">0</div>
            <div class="stat-card-sub" id="card-total-sub">Across 4 monitored routes</div>
        </div>
        <div class="stat-card">
            <div class="stat-card-title">Average Latency (Running Avg)</div>
            <div class="stat-card-value" id="card-avg-latency">0 ms</div>
            <div class="stat-card-sub">Weighted across all sampled pings</div>
        </div>
        <div class="stat-card">
            <div class="stat-card-title">Fastest Recorded Route</div>
            <div class="stat-card-value" id="card-fastest">--</div>
            <div class="stat-card-sub" id="card-fastest-sub">Sub-second execution</div>
        </div>
        <div class="stat-card">
            <div class="stat-card-title">Persistence & TTL Retention</div>
            <div class="stat-card-value" id="card-db-mode">MongoDB Atlas</div>
            <div class="stat-card-sub">30-day raw TTL + daily rollups</div>
        </div>
    </div>

    <!-- CHART CARD -->
    <div class="chart-card">
        <div class="legend-row">
            <div class="legend-item">
                <div class="legend-dot" style="background-color: var(--bar-color);"></div>
                <span>TimeTableKL Live (Real Endpoints)</span>
            </div>
            <div class="legend-item">
                <span id="sample-indicator" style="color: #666;">Sampled: 0 requests</span>
            </div>
        </div>

        <div class="chart-viewport">
            <!-- Y-Axis Scale (0 to 7000 ms) -->
            <div class="y-axis">
                <div class="y-label">7000 ms</div>
                <div class="y-label">5250 ms</div>
                <div class="y-label">3500 ms</div>
                <div class="y-label">1750 ms</div>
                <div class="y-label">0 ms</div>
            </div>

            <!-- Horizontal Dashed Grid Lines -->
            <div class="grid-lines">
                <div class="grid-line"></div>
                <div class="grid-line"></div>
                <div class="grid-line"></div>
                <div class="grid-line"></div>
                <div class="grid-line" style="border-top: none;"></div>
            </div>

            <!-- Interactive Bars -->
            <div class="bars-container" id="bars-container">
                <!-- Injected via JavaScript -->
            </div>
        </div>
    </div>

    <!-- DETAILED ROUTES TABLE -->
    <div class="table-card">
        <table>
            <thead>
                <tr>
                    <th>Route Key</th>
                    <th>Endpoint Path</th>
                    <th>Total Requests (N)</th>
                    <th>Average Latency</th>
                    <th>Min / Max Latency</th>
                    <th>Last Sampled</th>
                    <th>Status</th>
                </tr>
            </thead>
            <tbody id="routes-tbody">
                <!-- Injected via JavaScript -->
            </tbody>
        </table>
    </div>

    <!-- FOOTER -->
    <div class="footer">
        <div>
            TimeTableKL R1 Observability · AWS API Gateway Rotator Protected · Decoupled Cloud Storage
        </div>
        <div style="display: flex; align-items: center; gap: 12px;">
            <span id="auto-refresh-label">Auto-refresh in 10s</span>
            <button class="refresh-btn" onclick="fetchStats()">SYNC NOW</button>
        </div>
    </div>

    <script>
        let currentRange = 'all';
        let countdown = 10;
        const MAX_Y_MS = 7000;

        function setRange(range) {
            currentRange = range;
            document.querySelectorAll('.range-btn').forEach(btn => {
                btn.classList.toggle('active', btn.textContent.toLowerCase().includes(range));
            });
            fetchStats();
        }

        function selectTab(idx) {
            document.querySelectorAll('.tab-button').forEach((btn, i) => {
                btn.classList.toggle('active', i === idx - 1);
            });
            const titles = {
                1: "TIMETABLE ROUTE LATENCY GRAPH",
                2: "ATTENDANCE ROUTE LATENCY GRAPH",
                3: "CGPA LEDGER ROUTE LATENCY GRAPH",
                4: "ALL-ROUTES LATENCY SPECTRUM (SINGLE REQUEST)",
                5: "PEAK CONCURRENCY & RPS ESTIMATION"
            };
            document.getElementById('view-title').textContent = titles[idx] || titles[4];
            fetchStats();
        }

        async function fetchStats() {
            try {
                countdown = 10;
                const res = await fetch('/api/benchmarks/stats?range=' + currentRange);
                const data = await res.json();
                renderUI(data);
            } catch (err) {
                console.error("Failed to fetch benchmark stats:", err);
            }
        }

        function renderUI(data) {
            // Update Summary Cards
            document.getElementById('card-total-req').textContent = data.total_requests.toLocaleString();
            document.getElementById('card-avg-latency').textContent = (data.overall_avg_ms || 0) + ' ms';
            document.getElementById('card-db-mode').textContent = data.database || 'MongoDB Atlas';
            document.getElementById('sample-indicator').textContent = 'Sampled: ' + data.total_requests.toLocaleString() + ' requests';

            document.getElementById('verdict-meta').innerHTML = 
                'Storage: ' + data.database + '<br>' +
                'Updated: ' + (data.server_time || 'Just now');

            let fastest = null;
            let fastestMs = Infinity;

            const barsContainer = document.getElementById('bars-container');
            const tbody = document.getElementById('routes-tbody');
            barsContainer.innerHTML = '';
            tbody.innerHTML = '';

            data.routes.forEach(r => {
                if (r.count > 0 && r.avg_ms < fastestMs) {
                    fastestMs = r.avg_ms;
                    fastest = r.name;
                }

                // Render Bar
                const group = document.createElement('div');
                group.className = 'bar-group';

                const barFill = document.createElement('div');
                barFill.className = 'bar-fill';
                
                // Height calculation relative to MAX_Y_MS (7000ms)
                const clampedMs = Math.min(r.avg_ms, MAX_Y_MS);
                const heightPercent = r.count > 0 ? Math.max((clampedMs / MAX_Y_MS) * 100, 3) : 2;
                barFill.style.height = heightPercent + '%';

                const barVal = document.createElement('div');
                barVal.className = 'bar-value';
                barVal.textContent = r.count > 0 ? (r.avg_ms + ' ms') : '0 ms';

                const routeLabel = document.createElement('div');
                routeLabel.className = 'route-label';
                routeLabel.textContent = r.name;

                barFill.appendChild(barVal);
                group.appendChild(barFill);
                group.appendChild(routeLabel);
                barsContainer.appendChild(group);

                // Render Table Row
                const tr = document.createElement('tr');
                tr.innerHTML = 
                    '<td><strong>' + r.key + '</strong></td>' +
                    '<td><code>' + r.path + '</code></td>' +
                    '<td>' + r.count.toLocaleString() + '</td>' +
                    '<td><strong>' + (r.count > 0 ? r.avg_ms + ' ms' : '--') + '</strong></td>' +
                    '<td>' + (r.count > 0 ? (r.min_ms + ' ms / ' + r.max_ms + ' ms') : '--') + '</td>' +
                    '<td>' + r.last_updated + '</td>' +
                    '<td><span class="status-pill">' + (r.count > 0 ? 'ACTIVE' : 'IDLE') + '</span></td>';
                tbody.appendChild(tr);
            });

            if (fastest) {
                document.getElementById('card-fastest').textContent = fastest;
                document.getElementById('card-fastest-sub').textContent = fastestMs + ' ms avg latency';
                document.getElementById('verdict-msg').textContent = 
                    'Fastest live route: ' + fastest + ' (' + fastestMs + ' ms) · Total ' + data.total_requests.toLocaleString() + ' requests tracked';
            } else {
                document.getElementById('card-fastest').textContent = 'Awaiting pings';
                document.getElementById('card-fastest-sub').textContent = 'Send requests to generate stats';
            }
        }

        // Auto-refresh ticker
        setInterval(() => {
            countdown--;
            document.getElementById('auto-refresh-label').textContent = 'Auto-refresh in ' + countdown + 's';
            if (countdown <= 0) {
                fetchStats();
            }
        }, 1000);

        fetchStats();
    </script>
</body>
</html>
"""
    return HTMLResponse(content=html_content)



