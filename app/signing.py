"""Signs report records so the Verify tab can tell whether a link was made by this site.

The signature shows that the record was not changed afterwards. It does not show that the
answer is medically right. The same scheme is used by the hosted functions.
"""
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path

KEY_FILE = Path(__file__).resolve().parent.parent / '.report-key'
STORE = KEY_FILE.with_name('report-records.json')
STORE_LOCK = threading.Lock()
CODE = re.compile(r'SO-(SC|BC)-\d{6}-[0-9A-F]{4}-[0-9A-F]{4}')
MODELS = ['ResNet baseline', 'ConvNeXt V2', 'Hybrid']
LABELS = ['MildDemented', 'ModerateDemented', 'NonDemented', 'VeryMildDemented']


def key():
    """REPORT_KEY from the environment, else a private file created on first use."""
    if os.environ.get('REPORT_KEY'):
        return os.environ['REPORT_KEY'].encode()
    if not KEY_FILE.exists():
        KEY_FILE.write_text(secrets.token_hex(32))
    return KEY_FILE.read_text().strip().encode()


def pack(data):
    return base64.urlsafe_b64encode(data).decode().rstrip('=')


def unpack(text):
    return base64.urlsafe_b64decode(text + '=' * (-len(text) % 4))


def seal(body):
    return pack(hmac.new(key(), body.encode(), hashlib.sha256).digest()[:16])


def shorten(d):
    """A compact list for the link, so that the QR code stays easy to scan."""
    if 'answers' in d:
        rows = [[MODELS.index(n), LABELS.index(label), round(p * 1000)] for n, label, p in d['answers']]
        return [d['id'][3:], d['made'], int(d['unsure']), rows]
    return [d['id'][3:], d['made'], d['unsure'], d['count'], [[MODELS.index(n), *v] for n, v in d['totals']]]


def expand(short):
    out = {'id': 'SO-' + short[0], 'made': short[1]}
    if short[0].startswith('SC'):
        out['unsure'] = bool(short[2])
        out['answers'] = [[MODELS[n], LABELS[label], p / 1000] for n, label, p in short[3]]
    else:
        out['unsure'], out['count'] = short[2], short[3]
        out['totals'] = [[MODELS[row[0]], row[1:]] for row in short[4]]
    return out


def clean(record):
    """Keep only the expected fields, in the expected shape. Raises ValueError otherwise."""
    code = str(record['id'])
    match = CODE.fullmatch(code)
    if not match:
        raise ValueError('code')
    out = {'id': code}
    if match[1] == 'SC':
        rows = record['answers']
        if not 1 <= len(rows) <= 3:
            raise ValueError('answers')
        out['answers'] = [[MODELS[MODELS.index(n)], LABELS[LABELS.index(label)], round(min(max(float(p), 0), 1), 3)]
                          for n, label, p in rows]
        out['unsure'] = bool(record['unsure'])
    else:
        out['count'] = int(record['count'])
        out['unsure'] = int(record['unsure'])
        if not (1 <= out['count'] <= 1000 and 0 <= out['unsure'] <= out['count'] and len(record['totals']) <= 3):
            raise ValueError('totals')
        out['totals'] = [[MODELS[MODELS.index(n)], [int(v) for v in values][:4]] for n, values in record['totals']]
    return out


def sign(record):
    data = clean(record)
    data['made'] = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%MZ')
    body = pack(json.dumps(shorten(data), separators=(',', ':')).encode())
    remember(data)
    return body + '.' + seal(body)


def records():
    return json.loads(STORE.read_text()) if STORE.exists() else {}


def remember(data):
    """Keep each report so that its number can be typed in later. The first record wins."""
    with STORE_LOCK:
        kept = records()
        kept.setdefault(data['id'], data)
        STORE.write_text(json.dumps(kept))


def lookup(code):
    return records().get(str(code).strip().upper())


def check(token):
    """The signed record, or None when the link was changed or made elsewhere."""
    body, _, mark = str(token).partition('.')
    if not body or not hmac.compare_digest(seal(body).encode(), mark.encode()):
        return None
    return expand(json.loads(unpack(body)))
