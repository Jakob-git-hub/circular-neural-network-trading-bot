// The Trade tab. Uses $, esc, get, pct, num and lines from index.html.
(() => {
const box = $("#trade"), TOKEN = document.querySelector("meta[name=token]").content;
const money = (v, d = 0) => v == null ? "–" : (v < 0 ? "−" : "") + "$" + Math.abs(v).toLocaleString("en-US", {minimumFractionDigits: d, maximumFractionDigits: d});
const plus = v => { v = Math.round(v); return (v > 0 ? "+" : "") + money(v || 0); }, shares = v => (v || 0).toLocaleString("en-US", {maximumFractionDigits: 4});
const ny = t => new Date(t).toLocaleString("en-GB", {timeZone: "America/New_York", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit"});
const table = (head, rows) => `<div class="wide scroll"><table><thead><tr>${head.map(h => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(c => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
const note = (text, kind = "") => `<div class="note ${kind}"><span>${esc(String(text).replace(/([^.!?…])$/, "$1."))}</span></div>`;
const wait = text => `<div class="wait" role="status">${esc(text)}</div>`;
// shown while a model runs, about the size of the table that follows
const bones = `<div class="bones" aria-hidden="true">${[92, 84, 88, 76, 81, 70].map(w => `<span style="width:${w}%"></span>`).join("")}</div>`;
let state = null, models = [], pick = localStorage.getItem("model"), decision = null, working = false, period = "1M";

async function post(path, body = {}) {
  const r = await fetch("/api/trade/" + path, {method: "POST", headers: {"X-Token": TOKEN, "Content-Type": "application/json"}, body: JSON.stringify(body)});
  const j = await r.json();
  if (!r.ok) throw new Error(j.error);
  return j;
}
async function busy(where, text, work) {
  if (working) return;
  working = true; buttons(); $(where).innerHTML = wait(text) + (where === "#decision" ? bones : "");
  try { await work(); } catch (e) { $(where).innerHTML = note(e.message, "bad"); }
  working = false; buttons();
}
const buttons = () => {
  box.querySelectorAll("button").forEach(b => b.disabled = working);
  const loading = state && state.download && state.download.running;
  if (loading) $("#preview").disabled = $("#update").disabled = true;
  if ($("#send") && state.market && !state.market.open) $("#send").disabled = true;
};

box.innerHTML = `
<div class="card" id="setup" hidden><h2>Connect your Alpaca paper account</h2>
  <p>Step 1 of 2, about a minute. Open <a href="https://app.alpaca.markets/paper/dashboard/overview" target="_blank" rel="noreferrer">Alpaca's paper dashboard</a>, find API Keys, press Generate, and paste both parts here.</p>
  <form id="keys2"><div class="fields"><label>Key, starts with PK<input id="key" autocomplete="off" spellcheck="false"></label>
  <label>Secret<input id="secret" type="password" autocomplete="off"></label></div><button class="main">Connect</button></form><div id="setupmsg"></div>
  <p class="mute">Step 2 downloads ten years of daily prices by itself. Your keys stay on this computer and are never committed.</p></div>
<div id="ready" hidden>
<div id="top"></div>
<div class="stats" id="stats"></div>
<div class="day" id="day"></div>
<div class="card"><h2>Trade a model</h2>
  <div id="model"></div><p class="mute" id="about"></p>
  <details id="ruleset"><summary id="rulesum"></summary><form id="rules" class="fields"></form></details>
  <button class="main" id="preview">Preview trades</button>
  <div id="decision"></div>
  <div id="auto" class="sub"></div><div id="automsg"></div>
  <details class="sub"><summary>Add a model</summary><p>A model is one Python file whose <code>predict(data)</code> returns a prediction per symbol: up or down, a chance of rising, an expected return, a score or ready positions. The dashboard decides the trades. This makes one from the template and selects it.</p>
  <form id="add" class="row"><input id="newname" maxlength="50" placeholder="Name, such as My transformer" aria-label="Model name"><button>Create file</button></form><div id="addmsg"></div></details></div>
<div class="card" id="equitycard" hidden><div class="row"><h2 class="grow">Account value</h2><select id="span" aria-label="Period"><option value="1M">1 month</option><option value="3M">3 months</option><option value="1A">1 year</option></select></div><div class="tip" id="tipE"></div><div id="equity"></div></div>
<div class="card" id="held"><div class="row"><h2 class="grow">Positions</h2><button id="flat">Close all…</button></div><div id="positions"></div></div>
<div class="card" id="ordercard"><div class="row"><h2 class="grow">Orders</h2><button id="cancel">Cancel open orders</button></div><div id="ordermsg"></div><div id="orders"></div>
  <details class="sub"><summary>Past runs</summary><div id="history"></div></details></div>
<details class="foot"><summary>Prices and connection</summary><div id="prices"></div><div class="row"><button id="update">Update prices</button><button id="disconnect">Disconnect Alpaca</button></div><div id="pricemsg"></div></details>
</div>`;

const clock = t => { const f = z => new Date(t).toLocaleTimeString("en-GB", {timeZone: z, hour: "2-digit", minute: "2-digit"}), a = f("America/New_York"), b = f(undefined); return a === b ? a : `${a} New York, ${b} here`; };
const day = t => new Date(t).toLocaleDateString("en-GB", {timeZone: "America/New_York", weekday: "short"});
function stats() {
  const a = state.account, m = state.market;
  const cell = (label, value, extra = "") => `<div><span class="mute">${label}</span><b>${value}</b><span class="mute">${extra}</span></div>`;
  put($("#stats"), cell("Account value", money(a.equity), "paper money") + cell("Today", plus(a.today), a.last_equity && Math.round(a.today) ? pct(a.today / a.last_equity, 2) : "")
    + cell("Invested", money(a.long + a.short), a.short ? `${money(a.long)} bought, ${money(a.short)} short` : ""));
  today(m);
  const d = state.download;
  put($("#top"), a.blocked ? note("Alpaca has blocked trading on this account.", "bad")
    : d.running ? note(`Downloading prices${d.total ? `, part ${d.done + 1 > d.total ? d.total : d.done + 1} of ${d.total}` : ""}. You can preview trades when this is done.`)
    : d.error ? note(`Prices did not download: ${d.error}`, "bad") : "");
}
// The trading day as one line: how far it is, when orders for the close are due, what fills there.
function today(m) {
  if (!m.open) { put($("#day"), `<p class="say"><b>US market closed.</b> It opens ${day(m.opens)} ${clock(m.opens)}.</p>`); return; }
  const close = Date.parse(m.closes), [h, min] = new Date(close).toLocaleTimeString("en-GB", {timeZone: "America/New_York", hour: "2-digit", minute: "2-digit"}).split(":").map(Number);
  const opened = close - (h * 60 + min - 570) * 6e4, last = close - 10 * 6e4, now = Date.now(), left = Math.max(0, Math.round((close - now) / 6e4));
  const at = t => Math.min(100, Math.max(0, (t - opened) / (close - opened) * 100)).toFixed(2), waiting = state.orders.filter(o => o.open && o.at_close).length;
  const a = state.auto, run = close - a.minutes * 6e4;
  const next = waiting ? `${count(waiting, "order")} will fill at the close, ${clock(close)}.`
    : a.on && now < run ? `The automatic trade is at ${clock(run)}.`
    : now < last ? `Orders for the closing auction are accepted until ${clock(last)}.` : "It is too late for orders in today's closing auction.";
  put($("#day"), `<p class="say"><b>US market open</b>, ${left >= 60 ? Math.floor(left / 60) + " h " : ""}${left % 60} min left. ${next}</p>
    <div class="line" aria-hidden="true"><div class="past" style="width:${at(now)}%"></div>${a.on && now < run ? `<i class="due" style="left:${at(run)}%"></i>` : ""}<i class="end ${waiting ? "due" : ""}"></i><i class="now" style="left:${at(now)}%"></i></div>
    <div class="ends"><span>${clock(opened)}</span><span>${clock(close)}</span></div>`);
}
function lists() {
  put($("#positions"), state.positions.length ? table(["Symbol", "Shares", "Value", "Profit", "Entry", "Price", ""],
    state.positions.map(p => [esc(p.symbol), shares(p.qty), money(p.value), plus(p.profit), money(p.entry, 2), money(p.price, 2), p.ours ? "" : "not from here"])) : `<div class="empty"><b>No positions yet</b>What you hold and what it earns appears here after your first trade.</div>`);
  const waiting = state.orders.filter(o => o.open).length;
  put($("#ordermsg"), waiting ? `<p>${count(waiting, "order")} waiting to fill.</p>` : "");
  put($("#orders"), table(["Symbol", "Order", "Status", "Price", "New York time"],
    state.orders.map(o => [esc(o.symbol), `${esc(o.side)} ${shares(o.qty)}`, o.open && o.at_close ? "waiting for the close" : esc(o.status.replace(/_/g, " ")), o.price ? money(o.price, 2) : "–", ny(o.time)])));
  $("#ordercard").hidden = !state.orders.length;
  $("#cancel").hidden = !state.orders.some(o => o.open && o.ours);
  $("#flat").hidden = !state.positions.some(p => p.ours);
}
function auto() {
  const a = state.auto, m = models.find(x => x.id === a.model);
  if (a.on) {
    put($("#auto"), `<div class="row"><span class="grow"><b>Automatic trading is on.</b> ${esc(m ? m.name : a.model)} trades each market day, ${a.minutes} minutes before the close. Keep this computer awake and the dashboard running.</span><button id="autooff">Turn off</button></div>`);
    $("#autooff").onclick = () => busy("#automsg", "Turning off…", async () => { await post("auto", {on: false}); $("#automsg").innerHTML = ""; await refresh(); });
  } else if (!$("#minutes") || document.activeElement !== $("#minutes")) {
    const minutes = $("#minutes") ? $("#minutes").value : a.minutes;
    put($("#auto"), `<div class="row"><span>Trade this model every market day without asking,</span><input id="minutes" type="number" min="15" max="380" value="${esc(minutes)}" aria-label="Minutes before the close"><span class="grow">minutes before the close</span><button id="autoon">Turn on</button></div>`);
    $("#autoon").onclick = () => busy("#automsg", "Turning on…", async () => { await saveRules(); await post("auto", {on: true, model: pick, minutes: +$("#minutes").value}); $("#automsg").innerHTML = ""; await refresh(); });
  }
}
async function refresh() {
  try { state = await get("/api/trade/status"); } catch (e) { $("#top").innerHTML = note(e.message, "bad"); $("#ready").hidden = false; return; }
  $("#setup").hidden = state.connected; $("#ready").hidden = !state.connected;
  if (!state.connected) return;
  stats(); lists(); auto(); buttons();
}
async function watch() {
  while (state && state.download.running) { await new Promise(r => setTimeout(r, 1500)); await refresh(); }
  await prices();
}
async function prices() {
  const p = await get("/api/trade/prices"), have = p.symbols;
  if (!have.length) { $("#prices").innerHTML = `<p>No prices yet.</p>`; return p; }
  const last = have.map(s => s.last).sort().at(-1), rows = have.reduce((a, s) => a + s.days, 0);
  $("#prices").innerHTML = `<p>${have.length} symbols, ${rows.toLocaleString("en-US")} daily bars, through ${when(last)}. They update by themselves before a model runs.</p>${table(["Symbol", "Days", "First", "Last"], have.map(s => [esc(s.symbol), s.days, when(s.first), when(s.last)]))}`;
  return p;
}
async function history() {
  const h = (await get("/api/trade/history")).entries;
  $("#history").innerHTML = h.length ? table(["New York time", "Model", "Sent by", "Accepted", "Refused", "Problem"], h.map(e => [ny(e.time), esc(e.model), esc(e.by), e.sent, e.failed,
    esc(e.message || (e.orders || []).filter(o => !o.ok).map(o => `${o.symbol}: ${o.message}`).slice(0, 3).join("; "))])) : `<p class="mute">None yet.</p>`;
  const last = h[0];                       // a failed automatic run must not hide in a list
  if (last && last.by === "automatic" && /^no trades/.test(last.message || "")) $("#automsg").innerHTML = note(`Automatic run on ${ny(last.time)}: ${last.message}`, "bad");
}
async function equity() {
  const points = (await get("/api/trade/equity?period=" + period)).points;
  $("#equitycard").hidden = points.length < 2 && period === "1M";
  if (points.length < 2) return;
  lines($("#equity"), $("#tipE"), [{name: "Account value", color: "var(--s1)", points}], {fmt: v => money(v)});
}

// Kinds of prediction: what the model says, how one is shown, and which rules apply to it.
const signed = (v, d) => (v > 0 ? "+" : "") + pct(v, d);
const KINDS = {
  up_down: {says: "Predicts up or down", head: "Predicts", show: v => v > 0 ? "↑ up" : "↓ down", rules: ["falls"]},
  probability: {says: "Predicts the chance of rising", head: "Chance of rising", show: v => pct(v, 1), rules: ["falls", "buy_above", "short_below"], percent: true},
  expected_return: {says: "Predicts the return", head: "Expected return", show: v => signed(v, 2), rules: ["falls", "buy_above", "short_below"], percent: true},
  scores: {says: "Predicts a score, higher is better", head: "Score", show: v => minus(String(+v.toPrecision(3))), rules: ["style", "count", "buy_above", "short_below"]},
  weights: {says: "Decides the positions itself", head: "", show: v => pct(v, 1), rules: []}};
const FIELDS = [
  ["style", "Pick trades by", [["long_only", "Buy the best"], ["long_short", "Buy the best, short the worst"], ["proportional", "All, sized by score"]]],
  ["count", "How many to buy (and short)", {min: 1, max: 500, step: 1}],
  ["falls", "When it expects a fall", [["short", "Sell short"], ["cash", "Stay in cash"]]],
  ["buy_above", {probability: "Buy above, % chance", expected_return: "Buy above, % return", scores: "Buy only if score is above"}, {step: "any"}],
  ["short_below", {probability: "Short below, % chance", expected_return: "Short below, % return", scores: "Short only if score is below"}, {step: "any"}],
  ["budget", "Budget in dollars", {min: 100, step: 100}],
  ["max_weight", "Largest position, % of budget", {min: 1, max: 100, step: 1}], ["when", "Send orders", [["now", "Right away"], ["close", "In the closing auction"]]]];
const inPercent = (key, m) => key === "max_weight" || (KINDS[m.output].percent && (key === "buy_above" || key === "short_below"));
function form() {
  const m = models.find(x => x.id === pick); if (!m) return;
  localStorage.setItem("model", pick);
  $("#about").innerHTML = m.error ? note(`${m.file}: ${m.error}`, "bad") : `${esc(m.description)} ${KINDS[m.output].says}. ${m.symbols.length} symbols, <code>${esc(m.file)}</code>${m.test ? ` · ${m.test.passed ? "✓ passed" : "✕ did not pass"} the model test on ${when(m.test.tested_on)}` : ""}`;
  if (m.error) m.output = "weights";           // its rules cannot be used until it is fixed
  $("#rules").innerHTML = FIELDS.map(([key, label, kind]) => {
    const value = inPercent(key, m) ? +(m.rules[key] * 100).toFixed(4) : m.rules[key], text = typeof label === "string" ? label : label[m.output] || "";
    return `<label data-field="${key}"><span>${text}</span>` + (Array.isArray(kind) ? `<select name="${key}">${kind.map(([v, t]) => `<option value="${v}" ${v === value ? "selected" : ""}>${t}</option>`).join("")}</select>`
      : `<input name="${key}" type="number" value="${value}" ${Object.entries(kind).map(([a, b]) => `${a}="${b}"`).join(" ")}>`) + "</label>";
  }).join("");
  // form.style is the CSS object, so the field is read through elements
  const reveal = () => { const e = $("#rules").elements, style = e.style.value, cash = e.falls.value === "cash", scores = m.output === "scores", uses = KINDS[m.output].rules;
    const hide = {style: !uses.includes("style"), falls: !uses.includes("falls"), count: !scores || style === "proportional",
      buy_above: !uses.includes("buy_above") || (scores && style === "proportional"), short_below: !uses.includes("short_below") || (scores ? style !== "long_short" : cash)};
    box.querySelectorAll("[data-field]").forEach(l => l.hidden = !!hide[l.dataset.field]); };
  $("#rules").elements.style.onchange = $("#rules").elements.falls.onchange = reveal; reveal(); summary();
}
// the closed row still says what applies, so nothing is hidden before sending
function summary() {
  const m = models.find(x => x.id === pick), v = n => $("#rules").elements[n].value, falls = v("falls") === "cash" ? "hold cash instead of shorting" : "sell short what should fall";
  const how = {weights: "", up_down: `buy every "up" in equal parts, ${falls}, `, probability: `buy above ${v("buy_above")}%, larger when surer, ${falls}, `, expected_return: `buy above ${v("buy_above")}%, larger for more return, ${falls}, `,
    scores: v("style") === "proportional" ? "all sized by score, " : v("style") === "long_only" ? `buy the best ${v("count")}, ` : `buy the best ${v("count")} and short the worst ${v("count")}, `}[m.output];
  $("#rulesum").textContent = `Rules: ${how}${money(+v("budget"))} budget, at most ${v("max_weight")}% in one symbol, ` + (v("when") === "close" ? "in the closing auction" : "right away");
}
async function loadModels(select) {
  models = (await get("/api/trade/models")).models;
  pick = select || (models.some(m => m.id === pick) ? pick : (models[0] || {}).id);
  const label = m => esc(m.name) + (m.error ? " (error)" : "");
  $("#model").innerHTML = models.length <= 5
    ? `<div class="choices" role="radiogroup" aria-label="Model">${models.map(m => `<label><input type="radio" name="model" value="${m.id}" ${m.id === pick ? "checked" : ""}><span>${label(m)}</span></label>`).join("")}</div>`
    : `<select aria-label="Model">${models.map(m => `<option value="${m.id}" ${m.id === pick ? "selected" : ""}>${label(m)}</option>`).join("")}</select>`;
  form();
}
async function saveRules() {
  const m = models.find(x => x.id === pick), rules = Object.fromEntries([...$("#rules").elements].map(e => [e.name, e.value]));
  for (const key in rules) if (inPercent(key, m)) rules[key] = +(rules[key] / 100).toFixed(8);
  m.rules = (await post("rules", {model: pick, rules})).rules;
}
function bar(v, most) {
  const w = most ? Math.abs(v) / most * 50 : 0;
  return `<span class="track"><i class="${v < 0 ? "down" : "up"}" style="width:${w}%"></i></span>`;
}
function showDecision(where) {
  const d = decision, moves = d.rows.filter(r => r.target !== r.held || r.weight || r.note), most = Math.max(...d.rows.map(r => Math.abs(r.weight)), 0);
  const longs = d.rows.filter(r => r.weight > 0).length, shorts = d.rows.filter(r => r.weight < 0).length;
  const total = d.orders.reduce((a, o) => a + (o.value || 0), 0), kind = KINDS[d.output], predicts = d.output !== "weights", n = d.orders.length, noted = moves.some(r => r.note);
  const act = r => { const c = r.target - r.held; if (!c) return r.held ? "keep " + shares(r.held) : "–";
    if (r.held * r.target < 0) return `${c > 0 ? "buy" : "sell"} ${shares(Math.abs(c))} in two orders`;
    return (c > 0 ? r.held < 0 ? "buy back " : "buy " : r.held > 0 ? "sell " : "short ") + shares(Math.abs(c)); };
  let h = n ? `<div class="row send"><button class="main" id="send">Send ${n} paper order${n > 1 ? "s" : ""}</button><span>${money(total)} in total, ${d.when === "close" ? "filled in the closing auction" : "filled now at the market price"}.${state.market.open ? "" : " The market is closed. Preview again once it opens."}</span></div><div id="sendmsg"></div>`
    : `<p><b>No trades needed.</b> Your positions already match.</p>`;
  h += d.notes.map(x => note(x)).join("");
  if (moves.length) h += (longs + shorts ? `<p class="mute">${count(longs, "symbol")} to hold (blue)${shorts ? `, ${shorts} to sell short (orange)` : ""}.</p>` : "")
    + table(["Symbol", "Order", ...(predicts ? [kind.head] : []), "Of budget", "", "Price", ...(noted ? [""] : [])],
    moves.sort((a, b) => b.weight - a.weight).map(r => [esc(r.symbol), act(r), ...(predicts ? [r.value == null ? "–" : kind.show(r.value)] : []), pct(r.weight, 1), bar(r.weight, most), money(r.price, 2), ...(noted ? [`<span class="mute">${esc(r.note)}</span>`] : [])]));
  if (predicts && d.scores.length) h += `<details><summary>All ${count(d.scores.length, "prediction")}</summary>${table(["Symbol", kind.head], d.scores.map(([s, v]) => [esc(s), kind.show(v)]))}</details>`;
  if (d.printed.trim()) h += `<details><summary>What the model printed</summary><pre>${esc(d.printed)}</pre></details>`;
  $(where).innerHTML = h;
  again(true);
  if ($("#send")) $("#send").onclick = send;
}
// only one button stands out: Preview, and after a preview, Send
function again(shown) { $("#preview").textContent = shown ? "Preview again" : "Preview trades"; $("#preview").classList.toggle("main", !shown); }
function clear(text = "") { decision = null; $("#decision").innerHTML = text; again(false); }
const send = () => busy("#sendmsg", "Sending…", async () => {
  const d = decision, r = await post("send", {decision: d.id}), bad = r.results.filter(x => !x.ok), good = r.sent === 1 ? "1 order" : `${r.sent} orders`;
  const next = d.when === "close" ? `They fill in today's closing auction at ${clock(state.market.closes)}.` : "They fill within seconds.";
  clear((r.sent ? `<div class="done fresh" role="status"><svg viewBox="0 0 40 40" aria-hidden="true"><circle cx="20" cy="20" r="16" transform="rotate(-90 20 20)"/><path d="M13 20.5l5 5 9.5-10.5"/></svg><div><b>Alpaca accepted ${good} for ${esc(d.name)}</b><p>${next} <a href="#ordercard">See your orders</a></p></div></div>` : "") + bad.map(x => note(`${x.symbol} was not sent or refused: ${x.message}`, "bad")).join(""));
  await refresh(); await history();
});

$("#preview").onclick = () => busy("#decision", "Updating prices and running the model…", async () => { await saveRules(); decision = await post("decide", {model: pick}); showDecision("#decision"); prices(); });
$("#flat").onclick = () => busy("#decision", "Working out the closing orders…", async () => { decision = await post("decide", {flat: true}); showDecision("#decision"); $("#decision").scrollIntoView({block: "center"}); });
$("#cancel").onclick = () => busy("#ordermsg", "Cancelling…", async () => { const r = await post("cancel"); await refresh(); $("#ordermsg").innerHTML = note(`Asked Alpaca to cancel ${count(r.cancelled, "order")}.`); $("#ordermsg").shown = null; });
$("#update").onclick = async () => { try { await post("download"); await refresh(); watch(); } catch (e) { $("#pricemsg").innerHTML = note(e.message, "bad"); } };
$("#disconnect").onclick = async () => { await post("disconnect"); refresh(); };
$("#model").onchange = e => { pick = e.target.value; clear(); form(); };
$("#rules").onsubmit = e => { e.preventDefault(); $("#preview").click(); };
$("#rules").oninput = () => { summary(); if (decision) clear(note("The rules changed. Preview the trades again.")); };
$("#span").onchange = e => { period = e.target.value; equity(); };
$("#add").onsubmit = e => { e.preventDefault(); busy("#addmsg", "Creating…", async () => { const r = await post("new-model", {name: $("#newname").value}); await loadModels(r.id); $("#newname").value = ""; $("#addmsg").innerHTML = note(`Created trading_models/${r.id}.py and selected it. Open it in your editor and fill in predict().`, "good"); }); };
$("#keys2").onsubmit = e => { e.preventDefault(); busy("#setupmsg", "Checking with Alpaca…", async () => { await post("connect", {key: $("#key").value, secret: $("#secret").value}); $("#key").value = $("#secret").value = ""; $("#setupmsg").innerHTML = ""; await start(); }); };

async function start() {
  await loadModels(); await refresh();
  if (!state || !state.connected) return;
  const p = await prices(), have = new Set(p.symbols.map(s => s.symbol));
  if (p.wanted.some(s => !have.has(s)) && !state.download.running) try { await post("download"); await refresh(); } catch (e) { $("#top").innerHTML = note(e.message, "bad"); }
  watch(); history(); equity();
}
window.useModel = async id => { clear(); await loadModels(id); };
start();
setInterval(() => { if (!document.hidden && !working && !box.hidden) refresh(); }, 15000);
// a model file edited or added outside shows up when you come back to the page
window.addEventListener("focus", () => { if (!working && !decision && !$("#rules").contains(document.activeElement)) loadModels(); });
})();
