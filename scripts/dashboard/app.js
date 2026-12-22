const $ = id => document.getElementById(id);
const reference = {
  id: "g2", name: "G2 reference", samples: 22500, rounds: 1,
  source: "docs/g2-review.md", metrics: [
    {round: 1, validation: {accuracy: .1422}, test: {accuracy: .1322}}
  ]
};
const percent = n => (n * 100).toFixed(2) + "%";
let selected = reference;
let previous = "";
let pending = false;

function chart(metrics) {
  const top = Math.max(.2, Math.ceil(Math.max(...metrics.flatMap(m =>
    [m.validation.accuracy, m.test.accuracy])) * 10) / 10);
  const x = i => 45 + (i + .5) * 570 / metrics.length;
  const y = v => 178 - v / top * 155;
  let svg = '<svg class="chart" viewBox="0 0 630 215" role="img" aria-label="Validation in blue and test accuracy in green by round">';
  for (let i = 0; i <= 4; i++) {
    const tick = top * i / 4;
    svg += `<path d="M45 ${y(tick)}H615" stroke="#dde6ef"/>
      <text x="36" y="${y(tick)+4}" text-anchor="end">${+(100*tick).toFixed(1)}%</text>`;
  }
  if (metrics.length > 3) {
    for (const [key, color] of [["validation", "#3166d6"], ["test", "#0c9a85"]]) {
      const points = metrics.map((m,i) => x(i) + "," + y(m[key].accuracy)).join(" ");
      svg += `<polyline points="${points}" fill="none" stroke="${color}" stroke-width="2"/>`;
    }
    for (const i of [0, Math.floor(metrics.length / 2), metrics.length - 1]) {
      svg += `<text x="${x(i)}" y="202" text-anchor="middle">${i+1}</text>`;
    }
    return svg + "</svg>";
  }
  metrics.forEach((m,i) => {
    svg += `<text x="${x(i)}" y="202" text-anchor="middle">Round ${i+1}</text>`;
    ["validation","test"].forEach((key,j) => {
      const v = m[key].accuracy;
      svg += `<rect x="${x(i)-50+52*j}" y="${y(v)}" width="48" height="${178-y(v)}"
        rx="4" fill="${j ? "#0c9a85" : "#3166d6"}"><title>${key} ${percent(v)}</title></rect>
        <text x="${x(i)-26+52*j}" y="${y(v)-6}" text-anchor="middle">${percent(v)}</text>`;
    });
  });
  return svg + "</svg>";
}

function show(run) {
  selected = run;
  $("title").textContent = run.name;
  const source = run === reference ? "Recorded G2 evidence" : new Date(run.started).toLocaleString();
  $("description").textContent = run.samples
    ? `2 clients · ${run.samples.toLocaleString()} images each · Plain FedAvg · ${source}`
    : run.status + " · " + new Date(run.started).toLocaleString();
  document.querySelectorAll("tbody tr[data-id]").forEach(tr =>
    tr.classList.toggle("selected", tr.dataset.id === run.id));
  const display = $("display");
  display.replaceChildren();
  if (!run.metrics) {
    const pre = document.createElement("pre");
    pre.textContent = run.output || "No output recorded.";
    display.append(pre);
    return;
  }
  const last = run.metrics.at(-1);
  display.innerHTML = `<div class="stats">
    <div>● Validation<b>${percent(last.validation.accuracy)}</b></div>
    <div>● Test<b>${percent(last.test.accuracy)}</b></div>
    <div>Final round<b>${+last.round} / ${+run.rounds}</b></div></div>
    <h3>Accuracy by round</h3><div class="scroll">${chart(run.metrics)}</div>`;
  if (run !== reference) {
    display.insertAdjacentHTML("beforeend", `<details><summary>Client training details</summary>
      <div class="scroll"><table><thead><tr><th>Round</th><th>Client</th><th>Loss</th><th>Training time</th></tr></thead>
      <tbody>${run.metrics.flatMap(m => m.client_metrics.map(c =>
        `<tr><td>${+m.round}</td><td>${+c.client_id}</td><td>${c.loss.toFixed(4)}</td><td>${c.duration_seconds.toFixed(2)} s</td></tr>`
      )).join("")}</tbody></table></div></details>`);
  }
}

function renderRuns(runs) {
  $("rows").replaceChildren();
  for (const run of runs) {
    const row = $("rows").insertRow();
    row.dataset.id = run.id;
    const button = document.createElement("button");
    button.textContent = run.name + " · " + new Date(run.started).toLocaleString();
    button.onclick = () => { show(run); $("lab").scrollIntoView(); };
    row.insertCell().append(button);
    const last = run.metrics?.at(-1);
    for (const value of [run.status, run.rounds || "—", last ? percent(last.validation.accuracy) : "—",
      last ? percent(last.test.accuracy) : "—", run.seconds + " s"]) row.insertCell().textContent = value;
  }
}

function disable(value) {
  for (const id of ["start","tests","ckks","preset"]) $(id).disabled = value;
}

async function refresh() {
  if (pending) return;
  pending = true;
  try {
    const response = await fetch("/api/state");
    const {presets, active, runs} = await response.json();
    if (!$("preset").length) {
      for (const [id,[name,samples]] of Object.entries(presets))
        if (samples) $("preset").add(new Option(name,id));
      $("preset").onchange = () => {
        const [,samples,n] = presets[$("preset").value];
        $("settings").textContent = `${samples.toLocaleString()} images per client · ${n} round${n===1?"":"s"} · 1 epoch each`;
      };
      $("preset").onchange();
    }
    $("connection").textContent = active ? "● Running" : "● Local server";
    disable(!!active);
    $("status").textContent = active
      ? active.name + " running · " + Math.max(0,Math.floor((Date.now()-Date.parse(active.started))/1000)) + " s elapsed"
      : "Requires Docker Desktop and fedshield:dev. Training also requires local CIFAR-10.";
    const latest = runs[0]?.id || "empty";
    if (latest !== previous) {
      renderRuns(runs);
      show(previous ? runs[0] || reference : runs.find(r => r.metrics) || runs[0] || reference);
      previous = latest;
    }
  } catch {
    $("connection").textContent = "Disconnected";
    $("status").textContent = "Check the dashboard server. Retrying…";
    disable(true);
  } finally { pending = false; }
}

async function start(kind) {
  disable(true);
  try {
    const response = await fetch("/api/run/" + kind, {method:"POST",headers:{"X-FedShield":"run"}});
    if (!response.ok && response.status !== 409) throw new Error(`Run request failed with HTTP ${response.status}`);
    await refresh();
  } catch { $("status").textContent = "Could not start the run. Check the server."; }
}
$("start").onclick = () => start($("preset").value);
for (const id of ["ckks","tests"]) $(id).onclick = () => start(id);
$("reference").onclick = () => { show(reference); $("lab").scrollIntoView(); };
$("export").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(selected,null,2)],{type:"application/json"}));
  a.download = "fedshield-" + selected.id + ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href),1000);
};
disable(true);
await refresh();
setInterval(refresh, 2000);
