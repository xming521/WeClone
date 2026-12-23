"""Single-owner authentication and in-memory data keys for the web UI."""

import asyncio
import hashlib
import os
import secrets
import sqlite3
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Callable

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from weclone.server.errors import ApiError, error_response, security_response
from weclone.utils import secure_storage as secure

SESSION_SECONDS = 2 * 60 * 60
# Bounds of the session length the owner may choose. In encrypted mode a session keeps the data key in memory until
# it ends, so the upper bound limits that exposure; the lower one keeps a session long enough to finish a review.
SESSION_RANGE = (15 * 60, 7 * 24 * 60 * 60)
COOKIE = "weclone_session"


class AuthStore:
    """Sessions and the owner's web settings, shared by every run the server shows."""

    def __init__(self, database: Path):
        self.path = database
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        self.path.chmod(0o600)
        self._keys: dict[str, tuple[float, bytes]] = {}
        # Until when personal assistants may read, with the key of the session that allowed it in encrypted mode.
        # Like session keys it lives only in memory, so a restart ends it.
        self._assistant: tuple[float, bytes | None] | None = None
        self._key_lock = threading.RLock()
        self._generation = ""
        # Called with the data key after each sign-in in encrypted mode.
        self.on_unlock: Callable[[bytes], None] | None = None
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS auth_state (
                    id INTEGER PRIMARY KEY CHECK(id=1), generation TEXT NOT NULL,
                    failures INTEGER NOT NULL DEFAULT 0, blocked_until REAL NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS sessions (hash TEXT PRIMARY KEY, expires REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            """)
            db.execute("BEGIN IMMEDIATE")
            self._sync_generation(db)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def _sync_generation(self, db):
        generation = secure.get_auth_generation() if secure.is_initialized() else ""
        row = db.execute("SELECT generation FROM auth_state WHERE id=1").fetchone()
        if row is None or row[0] != generation:
            db.execute("DELETE FROM sessions")
            db.execute("INSERT OR REPLACE INTO auth_state VALUES (1,?,0,0)", (generation,))
            self.forget_keys()
        self._generation = generation

    def setup(self, password: str, confirmation: str):
        if password != confirmation:
            raise ApiError(422, "password_mismatch", "两次输入的密码不一致")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if secure.is_initialized():
                raise ApiError(409, "already_set_up", "已设置密码，请使用现有密码登录")
            try:
                secure.ensure_initialized(password)
            except secure.SecurityError:
                # Another request set the password first. Other faults go to the app's own handler.
                if secure.is_initialized():
                    raise ApiError(409, "already_set_up", "已设置密码，请使用现有密码登录") from None
                raise
            finally:
                secure.lock()
            self._sync_generation(db)
        return self.login(password)

    def setting(self, key: str) -> str | None:
        with self.connect() as db:
            row = db.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def save_setting(self, key: str, value: str):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, value))

    def session_seconds(self) -> int:
        value = self.setting("session_seconds")
        return int(value) if value else SESSION_SECONDS

    def set_session_seconds(self, seconds: int):
        self.save_setting("session_seconds", str(seconds))

    @contextmanager
    def attempt(self, db, now):
        """Checks a password inside the block; five wrong ones in a row lock both sign-in and password change for a
        minute."""
        failures, blocked_until = db.execute(
            "SELECT failures, blocked_until FROM auth_state WHERE id=1"
        ).fetchone()
        if blocked_until > now:
            raise ApiError(429, "too_many_attempts", "尝试次数过多，请一分钟后再试")
        try:
            yield
        except secure.InvalidPassword:
            failures = (0 if blocked_until else failures) + 1
            db.execute(
                "UPDATE auth_state SET failures=?, blocked_until=? WHERE id=1",
                (failures, now + 60 if failures >= 5 else 0),
            )
            db.commit()
            raise ApiError(401, "password_wrong", "密码错误") from None
        db.execute("UPDATE auth_state SET failures=0, blocked_until=0 WHERE id=1")

    def change_password(self, old_password: str, new_password: str, confirmation: str):
        """Keeps the data key and every encrypted file; every session ends, and a new one starts for this request."""
        if new_password != confirmation:
            raise ApiError(422, "password_mismatch", "两次输入的密码不一致")
        if not secure.is_initialized():
            raise ApiError(409, "not_set_up", "请先设置密码")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._sync_generation(db)
            with self.attempt(db, time.time()):
                secure.change_password(old_password, new_password)
            # The manifest has a new auth revision: this ends the sessions and forgets their keys.
            self._sync_generation(db)
        return self.login(new_password)

    def login(self, password: str):
        if not secure.is_initialized():
            raise ApiError(409, "not_set_up", "请先设置密码")
        now = time.time()
        seconds = self.session_seconds()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._sync_generation(db)
            with self.attempt(db, now):
                verified_key = secure.unlock_key(password)
            key = None
            if secure.is_encrypted_mode():
                key = verified_key
            token = secrets.token_urlsafe(32)
            expires = now + seconds
            self.prune_keys(now)
            db.execute("DELETE FROM sessions WHERE expires<=?", (now,))
            digest = self.digest(token)
            db.execute("INSERT INTO sessions VALUES (?,?)", (digest, expires))
            if key is not None:
                with self._key_lock:
                    self._keys[digest] = (expires, key)
        if key is not None and self.on_unlock is not None:
            self.on_unlock(key)
        return token, expires

    @staticmethod
    def digest(token: str):
        return hashlib.sha256(token.encode()).hexdigest()

    def prune_keys(self, now=None):
        now = time.time() if now is None else now
        with self._key_lock:
            for digest, (expires, _) in list(self._keys.items()):
                if expires <= now:
                    del self._keys[digest]
            if self._assistant is not None and self._assistant[0] <= now:
                self._assistant = None

    def forget_keys(self):
        with self._key_lock:
            self._keys.clear()
            self._assistant = None

    def allow_assistant(self, key: bytes | None, seconds: float) -> float:
        expires = time.time() + seconds
        with self._key_lock:
            self._assistant = (expires, key)
        return expires

    def stop_assistant(self):
        with self._key_lock:
            self._assistant = None

    def assistant_access(self) -> tuple[float, bytes | None] | None:
        """Until when assistants may read and the key they read with, None when they may not."""
        self.prune_keys()
        # A new password ends access as it ends sessions.
        with self.connect() as db:
            self._sync_generation(db)
        with self._key_lock:
            return self._assistant

    def expiry(self, token: str):
        self.prune_keys()
        if not token:
            return None
        digest = self.digest(token)
        with self.connect() as db:
            self._sync_generation(db)
            row = db.execute(
                "SELECT expires FROM sessions WHERE hash=? AND expires>?", (digest, time.time())
            ).fetchone()
        if row and secure.is_encrypted_mode():
            # A cookie cannot recover a key lost at service restart.
            with self._key_lock:
                if digest not in self._keys:
                    return None
        return row[0] if row else None

    def key(self, token: str):
        with self._key_lock:
            entry = self._keys.get(self.digest(token))
            return entry[1] if entry else None

    def logout(self, token: str):
        digest = self.digest(token)
        with self.connect() as db:
            db.execute("DELETE FROM sessions WHERE hash=?", (digest,))
        with self._key_lock:
            self._keys.pop(digest, None)


class Login(BaseModel):
    password: str = Field(min_length=1, max_length=256)


class Setup(Login):
    confirmation: str = Field(min_length=1, max_length=256)


class PasswordChange(BaseModel):
    old_password: str = Field(min_length=1, max_length=256)
    password: str = Field(min_length=1, max_length=256)
    confirmation: str = Field(min_length=1, max_length=256)


class SessionLength(BaseModel):
    seconds: int = Field(ge=SESSION_RANGE[0], le=SESSION_RANGE[1])


def install_auth(app, store: AuthStore, demo_password: str | None = None):
    app.state.auth_store = store
    public = {"/api/auth/status", "/api/auth/setup", "/api/auth/login", "/api/auth/session"}

    async def authorize(request: Request, call_next):
        path = request.url.path
        if (
            request.method not in {"GET", "HEAD", "OPTIONS"}
            and request.headers.get("X-WeClone-Request") != "1"
        ):
            response = error_response(403, "request_rejected", "请求验证失败")
        elif path in public:
            response = await call_next(request)
        else:
            token = request.cookies.get(COOKIE, "")
            if not store.expiry(token):
                response = error_response(401, "login_required", "请先输入访问密码")
            else:
                key = store.key(token)
                if secure.is_encrypted_mode() and key is None:
                    response = error_response(401, "unlock_required", "请重新输入密码解锁")
                elif key is not None:
                    with secure.use_key(key):
                        response = await call_next(request)
                else:
                    response = await call_next(request)
        return response

    @app.middleware("http")
    async def authenticate(request: Request, call_next):
        path = request.url.path
        private = path == "/api" or path.startswith(("/api/", "/v1/"))
        if not private:
            return await call_next(request)
        try:
            if path.startswith("/v1/") and COOKIE not in request.cookies:
                # Chat bots call the clone's model with their token instead of the owner's session.
                response = await app.state.bot_gate(request, call_next)
            else:
                response = await authorize(request, call_next)
        except secure.SecurityError as exc:
            response = security_response(exc, 409)
        response.headers["Cache-Control"] = "no-store"
        return response

    def session_response(token, expires, request):
        response = JSONResponse({"expires_at": expires})
        response.set_cookie(
            COOKIE,
            token,
            max_age=max(1, int(expires - time.time())),
            httponly=True,
            secure=request.url.scheme == "https",
            samesite="strict",
            path="/",
        )
        return response

    @app.get("/api/auth/status")
    def status():
        return {
            "initialized": secure.is_initialized(),
            "storage_mode": "encrypted" if secure.is_encrypted_mode() else "plaintext",
            # Only the demo's fixed password, shown on the sign-in page.
            "demo_password": demo_password,
            "session_seconds": store.session_seconds(),
            "session_range": SESSION_RANGE,
        }

    @app.post("/api/auth/setup")
    def setup(body: Setup, request: Request):
        return session_response(*store.setup(body.password, body.confirmation), request)

    @app.post("/api/auth/login")
    def login(body: Login, request: Request):
        return session_response(*store.login(body.password), request)

    @app.post("/api/auth/password")
    def change_password(body: PasswordChange, request: Request):
        if demo_password is not None:
            raise ApiError(409, "demo_password_fixed", "演示模式的密码固定，不能修改")
        return session_response(
            *store.change_password(body.old_password, body.password, body.confirmation), request
        )

    @app.put("/api/auth/session-length")
    def session_length(body: SessionLength):
        store.set_session_seconds(body.seconds)
        return {"session_seconds": body.seconds}

    @app.get("/api/auth/session")
    def session(request: Request):
        return {"expires_at": store.expiry(request.cookies.get(COOKIE, ""))}

    @app.post("/api/auth/logout")
    def logout(request: Request):
        store.logout(request.cookies.get(COOKIE, ""))
        response = JSONResponse({"ok": True})
        response.delete_cookie(
            COOKIE, path="/", httponly=True, secure=request.url.scheme == "https", samesite="strict"
        )
        return response

    async def clear_expired_keys():
        while True:
            await asyncio.sleep(1)
            store.prune_keys()
            try:
                generation = secure.get_auth_generation() if secure.is_initialized() else ""
                if generation != store._generation:
                    with store.connect() as db:
                        store._sync_generation(db)
            except secure.SecurityError:
                store.forget_keys()

    # Wraps whatever lifespan the app already has. Routers included later, such as inference, nest inside it.
    previous_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def key_cleanup(running_app):
        task = asyncio.create_task(clear_expired_keys())
        try:
            async with previous_lifespan(running_app) as state:
                yield state
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            store.forget_keys()

    app.router.lifespan_context = key_cleanup
