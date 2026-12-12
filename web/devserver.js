/* Serves web/dist on this computer the way the hosting service would, to test it before deploying.
   node web/devserver.js      then open http://127.0.0.1:8100 */
const fs = require('fs');
const http = require('http');
const path = require('path');

const DIST = path.join(__dirname, 'dist');
const KEY = path.join(__dirname, '..', '.report-key');
if (!process.env.REPORT_KEY && fs.existsSync(KEY)) process.env.REPORT_KEY = fs.readFileSync(KEY, 'utf8');
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json',
  '.png': 'image/png', '.wasm': 'application/wasm', '.woff2': 'font/woff2' };

http.createServer((req, res) => {
  const route = decodeURIComponent(req.url.split('?')[0]);
  const api = /^\/api\/(sign|verify)$/.exec(route);
  if (api) {
    let text = '';
    req.on('data', part => { text += part; });
    req.on('end', () => {
      res.status = code => { res.statusCode = code; return res; };
      res.json = body => { res.setHeader('Content-Type', 'application/json'); res.end(JSON.stringify(body)); };
      try { req.body = JSON.parse(text); } catch (e) { req.body = {}; }
      require(path.join(DIST, 'api', api[1] + '.js'))(req, res);
    });
    return;
  }
  let file = path.join(DIST, route === '/' ? 'index.html' : route);
  if (!path.extname(file)) file += '.html';
  if (!file.startsWith(DIST) || file.startsWith(path.join(DIST, 'api')) || !fs.existsSync(file)) { res.statusCode = 404; return res.end('not found'); }
  res.setHeader('Content-Type', TYPES[path.extname(file)] || 'application/octet-stream');
  fs.createReadStream(file).pipe(res);
}).listen(8100, '127.0.0.1', () => console.log('http://127.0.0.1:8100'));
