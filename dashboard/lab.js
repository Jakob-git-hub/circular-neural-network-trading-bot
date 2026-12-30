// The Test lab tab. Uses $, esc and get from index.html.
(() => {
const box = $("#lab"), TOKEN = document.querySelector("meta[name=token]").content;
const note = (text, kind = "") => `<div class="note ${kind}"><span>${esc(String(text).replace(/([^.!?…])$/, "$1."))}</span></div>`;
let timer = null, message = "";
async function post(path, body = {}) {
  const r = await fetch("/api/lab/" + path, {method: "POST", headers: {"X-Token": TOKEN, "Content-Type": "application/json"}, body: JSON.stringify(body)});
  const j = await r.json(); if (!r.ok) throw new Error(j.error); return j;
}
// the tab is opened during the click, because browsers block it after a wait
async function open(file, make) {
  const tab = window.open("", "_blank");
  if (tab) tab.document.write("<p style='font:15px system-ui;padding:24px'>Starting Jupyter. This takes a few seconds the first time.</p>");
  try {
    const name = make ? (await post("new", {name: make})).file : file, url = (await post("open", {name})).url;
    if (tab) { tab.opener = null; tab.location = url; message = ""; }
    else message = `<div class="note"><a href="${esc(url)}" target="_blank" rel="noreferrer">Open the notebook</a></div>`;
  } catch (e) { if (tab) tab.close(); message = note(e.message, "bad"); }
  show();
}
async function show() {
  clearTimeout(timer);
  let s; try { s = await get("/api/lab/status"); } catch (e) { box.innerHTML = note(e.message, "bad"); return; }
  const intro = `<p>Write a model in a notebook. The prices are already there, and one line runs the same test on every model.</p>`;
  if (!s.ready) {
    put(box, `<div class="card"><h2>Test lab</h2>${intro}` + (s.setup.running ? `<div class="wait" role="status">Setting up. This takes several minutes. You can use the other tabs meanwhile.</div>` : (s.setup.error ? note(s.setup.error, "bad") : "") + `<button class="main" id="labsetup">Set up the lab</button><p class="mute">Once only. Installs Jupyter, PyTorch and scikit-learn inside this project's folder.</p>`) + `</div>`);
    if ($("#labsetup")) $("#labsetup").onclick = async () => { try { await post("setup"); show(); } catch (e) { box.firstChild.insertAdjacentHTML("beforeend", note(e.message, "bad")); } };
    else timer = setTimeout(() => { if (!box.hidden) show(); }, 3000);
    return;
  }
  const verdict = r => r ? `${r.passed ? `<span class="ok">✓ Passed</span>` : "✕ Did not pass"}, ${when(r.tested_on)}` : `<span class="mute">Not tested yet</span>`;
  put(box, `<div class="card"><h2>New model</h2>${intro}${s.test_ready ? "" : note("The test package is not in this copy of the project yet, so notebooks open but cannot load data.", "bad")}
    <form id="labnew" class="row"><input id="labname" maxlength="50" placeholder="Name, such as Late reversal" aria-label="Model name"><button class="main">Create notebook</button></form><div id="labmsg">${message}</div></div>`
    + (s.notebooks.length ? `<div class="card"><h2>Your notebooks</h2><div class="wide"><table><thead><tr><th>Model</th><th class="l">Latest test</th><th></th></tr></thead><tbody>${s.notebooks.map(n => `<tr><td>${esc(n.name)}</td><td class="l">${verdict(n.result)}</td><td><button data-open="${esc(n.file)}">Open</button> <button data-export="${esc(n.file)}">${n.traded ? "Update paper trading" : "Use for paper trading"}</button></td></tr>`).join("")}</tbody></table></div><p class="mute">Keep the dashboard running while a notebook is working.</p></div>` : `<div class="card"><h2>Your notebooks</h2><div class="empty"><b>No notebooks yet</b>Each model you create is listed here with its latest test result.</div></div>`));
  $("#labnew").onsubmit = e => { e.preventDefault(); if ($("#labname").value.trim()) open(null, $("#labname").value); else $("#labname").focus(); };
  box.querySelectorAll("[data-open]").forEach(b => b.onclick = () => open(b.dataset.open));
  box.querySelectorAll("[data-export]").forEach(b => b.onclick = async () => {
    try { const r = await post("export", {name: b.dataset.export}); showTab("trade"); window.useModel(r.id); }
    catch (e) { $("#labmsg").innerHTML = note(e.message, "bad"); $("#labmsg").scrollIntoView({block: "center"}); }
  });
}
window.showLab = show;
window.addEventListener("focus", () => { if (!box.hidden && !($("#labname") && ($("#labname").value || document.activeElement === $("#labname")))) show(); });
})();
