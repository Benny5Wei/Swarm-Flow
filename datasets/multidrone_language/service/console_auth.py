"""Optional local accounts. Session tokens never persist; privileges checked on every request."""
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import threading
import time
from http.cookies import SimpleCookie, CookieError


class LoginRequired(PermissionError):
    pass


class Accounts:
    roles = ('admin', 'operator', 'reviewer', 'viewer')

    def __init__(self, root, required=False):
        self.path = Path(root)/'system/console/accounts.json'
        self.lock = threading.RLock()
        self.users = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.required = required
        self.sessions = {}
        self.failures = {}

    @property
    def enabled(self):
        return self.required or bool(self.users)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as f:
            json.dump(self.users, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        os.chmod(self.path, 0o600)

    def list(self):
        with self.lock:
            return [{'username': n, 'role': u['role'], 'disabled': u.get('disabled', False)} for n,u in self.users.items()]

    def put(self, raw, bootstrap=False):
        if not isinstance(raw,dict):raise ValueError('账户必须是对象')
        with self.lock:
            if bootstrap and self.users:
                raise PermissionError('管理员已存在，请登录')
            name, role = raw.get('username'), raw.get('role', 'viewer')
            if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_.-]{3,40}', name) or role not in self.roles:
                raise ValueError('用户名须为 3–40 个字母、数字、点、短横线或下划线；角色不合法')
            old = self.users.get(name)
            if bootstrap:
                role = 'admin'
            disabled = raw.get('disabled', False)
            if bootstrap and disabled:raise ValueError('首个管理员不能停用')
            if type(disabled) is not bool:
                raise ValueError('disabled 必须是布尔值')
            if old and old['role'] == 'admin' and not old.get('disabled') and (role != 'admin' or disabled):
                if not any(n != name and u['role'] == 'admin' and not u.get('disabled') for n,u in self.users.items()):
                    raise ValueError('不能停用或降级最后一个管理员')
            password = raw.get('password', '')
            if not isinstance(password, str):
                raise ValueError('密码必须是字符串')
            if password or not old:
                if not isinstance(password, str) or not 12 <= len(password) <= 256:
                    raise ValueError('密码长度须为 12–256 字符')
                salt = secrets.token_hex(24)
                hashed = hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), 600000).hex()
                record = {'salt': salt, 'hash': hashed, 'iterations': 600000}
            else:
                record = dict(old)
            record.update(role=role, disabled=disabled)
            self.users[name] = record
            self.save()
            self.sessions = {k:v for k,v in self.sessions.items() if v['username'] != name}
            return {'username': name, 'role': role, 'disabled': disabled}

    def login(self, raw, peer):
        if not isinstance(raw, dict):
            raise LoginRequired('用户名或密码错误')
        name, password = raw.get('username'), raw.get('password')
        if not isinstance(name, str) or not isinstance(password, str) or len(name)>40 or len(password)>256:
            raise LoginRequired('用户名或密码错误')
        with self.lock:
            now = time.monotonic()
            self.failures = {k:v for k,v in self.failures.items() if now-v[1] < 300}
            count, _ = self.failures.get(peer, (0, now))
            if count >= 10:
                raise LoginRequired('尝试过多，请五分钟后重试')
            u = self.users.get(name)
            salt = bytes.fromhex(u['salt']) if u else b'unknown-user-salt'
            hashed = hashlib.pbkdf2_hmac('sha256', password.encode(), salt, 600000).hex()
            if not u or u.get('disabled') or not hmac.compare_digest(hashed, u['hash']):
                self.failures[peer] = (count+1, now)
                raise LoginRequired('用户名或密码错误')
            self.failures.pop(peer, None)
            token = secrets.token_urlsafe(40)
            self.sessions = {k:v for k,v in self.sessions.items() if v['expires']>now}
            self.sessions[hashlib.sha256(token.encode()).hexdigest()] = {'username': name, 'expires': now+28800}
            return token

    def token_key(self, cookie):
        c = SimpleCookie()
        try:
            c.load(cookie or '')
            token = c['swarm_session'].value
        except (KeyError, ValueError, CookieError):
            return ''
        return hashlib.sha256(token.encode()).hexdigest()

    def identity(self, cookie):
        with self.lock:
            if not self.enabled:
                return {'username': 'local', 'role': 'admin', 'authenticated': False}
            s = self.sessions.get(self.token_key(cookie))
            u = self.users.get(s['username']) if s and s['expires'] > time.monotonic() else None
            if not u or u.get('disabled'):
                raise LoginRequired('请先登录')
            return {'username': s['username'], 'role': u['role'], 'authenticated': True}

    def logout(self, cookie):
        with self.lock:
            self.sessions.pop(self.token_key(cookie), None)

    @staticmethod
    def authorize(actor, permission):
        allow = {'read': {'admin','operator','reviewer','viewer'}, 'operate': {'admin','operator'},
                 'review': {'admin','reviewer'}, 'admin': {'admin'}}
        if actor['role'] not in allow[permission]:
            raise PermissionError('当前账户没有此操作权限')
