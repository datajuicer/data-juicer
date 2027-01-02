// Only fixed label names can cross the write boundary.
const levels = [
  'L1: Small change',
  'L2: Operator or feature',
  'L3: Core framework',
  'L4: Architecture or dependency',
];

function assessment(body) {
  const section = (body || '').replace(/\r/g, '').split(/^## Review level \(optional\)[ \t]*$/m)[1];
  const lines = (section || '').split(/^#{1,6} /m)[0].split('\n');
  const checked = lines.filter(line => /^- \[[xX]\] /.test(line));
  const choices = checked.map(line => line.match(/^- \[[xX]\] L([1-4])\b/)?.[1]).filter(Boolean);
  return {
    level: choices.length === 1 ? levels[Number(choices[0]) - 1] : undefined,
    security: checked.some(line => /^- \[[xX]\] Security review requested\b/.test(line)),
  };
}

module.exports = async function sync(github, context, triage) {
  const pr = context.payload.pull_request;
  const issue = {...context.repo, issue_number: pr.number};
  const {issues, pulls} = github.rest;
  const {data} = await pulls.get({...context.repo, pull_number: pr.number});
  if (data.state !== 'open' || data.head.sha !== pr.head.sha || data.base.ref !== 'main') return;
  // A title edit can invalidate triage without changing the head commit.
  if (data.title !== pr.title) triage = null;

  const self = assessment(data.body);
  const current = data.labels.map(label => label.name);
  const existing = levels.filter(name => current.includes(name));
  const automated = new Set();
  if (existing.length) {
    // A human may have removed and reapplied the same level. Use the latest event.
    const events = await github.paginate(issues.listEvents, {...issue, per_page: 100});
    for (const event of events) {
      const name = event.label?.name;
      if (!existing.includes(name)) continue;
      if (event.event === 'labeled' && event.actor?.login === 'github-actions[bot]') automated.add(name);
      else if (['labeled', 'unlabeled'].includes(event.event)) automated.delete(name);
    }
  }
  // Treat unknown provenance as manual. Never remove security or unrelated labels.
  const manual = existing.some(name => !automated.has(name));
  const suggested = ['triage_only', 'rules_only'].includes(triage?.review?.status) ? triage.labels?.[0] : null;
  const target = self.level || (levels.includes(suggested) ? suggested : null);
  const add = [];
  if (!manual && target && !current.includes(target)) add.push(target);
  if ((self.security || triage?.manual_specialist === true) && !current.includes('security')) add.push('security');
  if (add.length) await issues.addLabels({...issue, labels: add});
  for (const name of automated) {
    if (manual || (target && name !== target)) await issues.removeLabel({...issue, name});
  }
};
