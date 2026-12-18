// Prompt construction, output limits and post-processing for the three tasks.
// Shared by the app (src/app.js) and the evaluation runner (evals/runner.js).

export const PROMPT_VERSION = 'text-assistant-v3';

export const TASKS = {
  summarize: {
    label: 'Summarize',
    system: 'You summarize text. Use only facts stated in the text. Copy names, numbers, times and dates exactly. Never add information.',
    instruction: 'Summarize this text in 2 to 4 sentences.',
    maxTokens: () => 160,
  },
  rewrite: {
    label: 'Rewrite',
    system: 'You rewrite text to be clear, polite and professional. Keep every fact, name, number and date exactly. Do not add information. Reply with the rewritten text only.',
    instruction: 'Rewrite this text clearly and politely.',
    // Rewrites are roughly as long as the input; allow some growth.
    maxTokens: inputTokens => Math.min(512, Math.max(64, Math.ceil(inputTokens * 1.4) + 32)),
    // Long free-form output loops without a mild penalty at temperature 0.
    sampling: { repeatPenalty: 1.1 },
    // No worked example: SmolLM2-135M copied its content into unrelated rewrites.
  },
  actions: {
    label: 'Extract action items',
    system: 'You extract action items: tasks the text says someone will do or must do. Write one per line as "- task | Owner: name | Due: date". Copy owners and dates exactly as written. Write MISSING when the text does not state the owner or the date. Never guess. If there are no action items, reply exactly: No action items found.',
    instruction: 'List the action items in this text.',
    maxTokens: () => 256,
    // One worked example (names/dates absent from real inputs, so copying them is caught by checkActionItems).
    examples: [
      ['Sprint notes: Ana will email the client by Monday. The report is due May 5. Lunch was great.',
        '- Email the client | Owner: Ana | Due: Monday\n- Finish the report | Owner: MISSING | Due: May 5'],
      ['The demo went well and the weather was sunny.', 'No action items found.'],
    ],
  },
};

export const NO_ACTIONS = 'No action items found.';

/** Sampling for a task: shared defaults plus any per-task override. */
export const samplingFor = (task, defaults) => ({ ...defaults, ...(TASKS[task].sampling ?? {}) });

/**
 * Remove formatting the small model sometimes echoes from the prompt
 * (a leading "Text:" label, wrapping quotes) and exact duplicate lines.
 */
export function cleanOutput(output) {
  let text = output.trim().replace(/^(text|rewritten text|summary|answer)\s*:\s*/i, '');
  text = text.replace(/^"{1,3}\s*([\s\S]*?)\s*"{1,3}$/, '$1').trim();
  const seen = new Set();
  return text.split('\n').filter(line => {
    const key = line.trim().toLowerCase();
    if (key && seen.has(key)) return false;
    seen.add(key); return true;
  }).join('\n').trim();
}

/** Chat messages sent to the SDK. The pasted text is delimited, never interpreted as instructions. */
export function buildMessages(task, text) {
  const spec = TASKS[task];
  if (!spec) throw new Error(`Unknown task: ${task}`);
  const user = input => `${spec.instruction}\n\nText:\n"""\n${input}\n"""`;
  return [
    { role: 'system', content: spec.system },
    ...(spec.examples ?? []).flatMap(([input, answer]) => [{ role: 'user', content: user(input) }, { role: 'assistant', content: answer }]),
    { role: 'user', content: user(text) },
  ];
}

/**
 * ChatML rendering used only to count tokens on the main thread. The worker
 * applies the GGUF's own template; BUDGET.safetyMarginTokens covers drift.
 */
export function renderForCounting(messages) {
  return messages.map(m => `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`).join('') + '<|im_start|>assistant\n';
}

/**
 * Check a request against the context budget.
 * Returns { ok, promptTokens, maxTokens, total, limit, message }.
 */
export function checkBudget({ task, text, countTokens, budget }) {
  if (!text.trim()) {
    return { ok: false, reason: 'empty', message: 'Paste or type some text first.' };
  }
  const inputTokens = countTokens(text);
  const promptTokens = countTokens(renderForCounting(buildMessages(task, text)));
  const maxTokens = TASKS[task].maxTokens(inputTokens);
  const total = promptTokens + maxTokens + budget.safetyMarginTokens;
  const limit = budget.contextTokens;
  if (total > limit) {
    const over = total - limit;
    const keep = Math.max(0, inputTokens - over);
    return {
      ok: false, reason: 'too-long', inputTokens, promptTokens, maxTokens, total, limit,
      message: `This text is too long: about ${inputTokens} tokens of input plus ${maxTokens} reserved for the answer exceeds the ${limit}-token budget by ${over}. Shorten it to roughly ${keep} input tokens (about ${Math.round(keep * 3.5).toLocaleString()} characters of English) or split it into parts.`,
    };
  }
  return { ok: true, inputTokens, promptTokens, maxTokens, total, limit };
}

const normalise = s => s.toLowerCase().replace(/[\s.,;:!?"'()*_`]+/g, ' ').trim();
const isMissing = v => /^(missing|none|n\/a|unknown|not (stated|specified|given)|-|tbd)?$/i.test(v.trim());

/**
 * Parse model output for the action-item task and flag any owner or date that does
 * not appear in the source text. The model is small; this guard makes invented
 * assignments visible instead of trusting it.
 */
export function checkActionItems(output, source) {
  const text = normalise(source);
  const lines = output.split('\n').map(l => l.trim()).filter(Boolean);
  const items = [];
  let none = false;
  for (const line of lines) {
    if (normalise(line).startsWith(normalise(NO_ACTIONS))) { none = true; continue; }
    const body = line.replace(/^([-*•]|\d+[.)])\s*/, '');
    const parts = body.split('|').map(p => p.trim());
    const field = name => {
      const part = parts.find(p => p.toLowerCase().startsWith(`${name}:`));
      return part === undefined ? undefined : part.slice(name.length + 1).trim();
    };
    const owner = field('owner');
    const due = field('due');
    const item = { task: parts[0], owner: owner ?? 'MISSING', due: due ?? 'MISSING', flags: [] };
    if (owner === undefined || due === undefined) item.flags.push('format');
    for (const [key, value] of [['owner', item.owner], ['due', item.due]]) {
      if (isMissing(value)) { item[key] = 'MISSING'; continue; }
      if (!text.includes(normalise(value))) item.flags.push(`${key}-not-in-text`);
    }
    items.push(item);
  }
  return { items, none: none && items.length === 0 };
}

/** Render checked items back to text, marking unverified fields. */
export function formatActionItems({ items, none }) {
  if (none || items.length === 0) return NO_ACTIONS;
  return items.map(i => {
    const owner = i.flags.includes('owner-not-in-text') ? `${i.owner} [not in text — verify]` : i.owner;
    const due = i.flags.includes('due-not-in-text') ? `${i.due} [not in text — verify]` : i.due;
    return `- ${i.task} | Owner: ${owner} | Due: ${due}`;
  }).join('\n');
}
