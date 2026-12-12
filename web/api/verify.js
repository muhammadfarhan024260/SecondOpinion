const { check } = require('./_signing');

module.exports = (req, res) => {
  if (req.method !== 'POST') return res.status(405).json({ error: 'POST only' });
  const body = req.body || {};
  // looking a report up by its number needs a database, which the hosted site does not have yet
  if (body.code) return res.status(501).json({ error: 'Typing a number is not available online yet. Open the report link or scan its code.' });
  try {
    res.status(200).json({ record: check(body.token) });
  } catch (problem) {
    res.status(400).json({ error: 'The link is incomplete.' });
  }
};
