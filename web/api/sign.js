const { sign } = require('./_signing');

module.exports = (req, res) => {
  if (req.method !== 'POST') return res.status(405).json({ error: 'POST only' });
  try {
    res.status(200).json({ token: sign(req.body) });
  } catch (problem) {
    res.status(400).json({ error: 'That report could not be signed.' });
  }
};
