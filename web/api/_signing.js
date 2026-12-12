/* The same signing scheme as app/signing.py. REPORT_KEY is set in the hosting service, never in code. */
const crypto = require('crypto');

const CODE = /^SO-(SC|BC)-\d{6}-[0-9A-F]{4}-[0-9A-F]{4}$/;
const MODELS = ['ResNet baseline', 'ConvNeXt V2', 'Hybrid'];
const LABELS = ['MildDemented', 'ModerateDemented', 'NonDemented', 'VeryMildDemented'];

const seal = body => {
  if (!process.env.REPORT_KEY) throw new Error('REPORT_KEY is not set');
  return crypto.createHmac('sha256', process.env.REPORT_KEY.trim()).update(body).digest().subarray(0, 16).toString('base64url');
};
const need = ok => { if (!ok) throw new Error('bad record'); };
const whole = (v, low, high) => { const n = Math.trunc(Number(v)); need(n >= low && n <= high); return n; };
const at = (list, v) => { const i = list.indexOf(v); need(i >= 0); return i; };

function shorten(record, made) {
  const match = CODE.exec(String(record.id));
  need(match);
  const id = record.id.slice(3);
  if (match[1] === 'SC') {
    need(Array.isArray(record.answers) && record.answers.length >= 1 && record.answers.length <= 3);
    const rows = record.answers.map(([n, label, p]) =>
      [at(MODELS, n), at(LABELS, label), Math.round(Math.min(Math.max(Number(p) || 0, 0), 1) * 1000)]);
    return [id, made, record.unsure ? 1 : 0, rows];
  }
  const count = whole(record.count, 1, 1000);
  need(Array.isArray(record.totals) && record.totals.length <= 3);
  return [id, made, whole(record.unsure, 0, count), count,
    record.totals.map(([n, values]) => [at(MODELS, n), ...values.slice(0, 4).map(v => whole(v, 0, count))])];
}

function expand(short) {
  const out = { id: 'SO-' + short[0], made: short[1] };
  if (short[0].startsWith('SC')) {
    out.unsure = Boolean(short[2]);
    out.answers = short[3].map(([n, label, p]) => [MODELS[n], LABELS[label], p / 1000]);
  } else {
    out.unsure = short[2];
    out.count = short[3];
    out.totals = short[4].map(([n, ...values]) => [MODELS[n], values]);
  }
  return out;
}

function sign(record) {
  const made = new Date().toISOString().slice(0, 16) + 'Z';
  const body = Buffer.from(JSON.stringify(shorten(record, made))).toString('base64url');
  return body + '.' + seal(body);
}

function check(token) {
  const [body, mark = ''] = String(token).split('.');
  const good = Buffer.from(seal(body || ''));
  const given = Buffer.from(mark);
  if (!body || given.length !== good.length || !crypto.timingSafeEqual(good, given)) return null;
  return expand(JSON.parse(Buffer.from(body, 'base64url').toString()));
}

module.exports = { sign, check };
