"use strict";

const TYPE_COLORS = {
  theme: "#7fd4ff", mood: "#ffb86b", genre: "#b388ff",
  instrumentation: "#7ce38b", style: "#ff7fa8",
};

let ws = null;
let tiles = {};          // id -> {el, fill, slider, typeEl}
let draggingId = null;
let lastWeightSend = 0;

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = () => {
    document.getElementById("conn").classList.remove("down");
    send({ type: "hello" });
  };
  ws.onmessage = (e) => handle(JSON.parse(e.data));
  ws.onclose = () => {
    document.getElementById("conn").classList.add("down");
    setTimeout(connect, 1000);
  };
}

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

function handle(msg) {
  if (msg.type === "catalog") buildGrid(msg.influences);
  else if (msg.type === "state") applyState(msg);
  else if (msg.type === "error") toast(msg.message);
}

function buildGrid(influences) {
  const grid = document.getElementById("grid");
  grid.innerHTML = "";
  tiles = {};
  for (const inf of influences) {
    const color = inf.color || TYPE_COLORS[inf.type] || "#9fb4d0";
    const el = document.createElement("div");
    el.className = "tile";
    el.style.setProperty("--c", color);
    el.innerHTML = `
      <div class="fill"></div>
      <div class="dot"></div>
      <div class="label">${inf.label}</div>
      <div class="type">${inf.type}</div>
      <input class="slider" type="range" min="0.1" max="1" step="0.01" value="1">`;
    const slider = el.querySelector(".slider");
    el.addEventListener("click", (ev) => {
      if (ev.target === slider) return;
      send({ type: "toggle", id: inf.id });
    });
    slider.addEventListener("pointerdown", () => { draggingId = inf.id; });
    slider.addEventListener("pointerup", () => {
      send({ type: "set_weight", id: inf.id, weight: parseFloat(slider.value) });
      draggingId = null;
    });
    slider.addEventListener("input", () => {
      const now = performance.now();
      if (now - lastWeightSend > 100) {  // throttle drag updates
        lastWeightSend = now;
        send({ type: "set_weight", id: inf.id, weight: parseFloat(slider.value) });
      }
    });
    grid.appendChild(el);
    tiles[inf.id] = { el, fill: el.querySelector(".fill"), slider };
  }
}

function applyState(s) {
  const activeById = {};
  for (const a of s.active) activeById[a.id] = a;
  for (const [id, t] of Object.entries(tiles)) {
    const a = activeById[id];
    if (a) {
      t.el.classList.toggle("active", a.user_weight > 0);
      t.fill.style.width = `${(a.smoothed_weight * 100).toFixed(1)}%`;
      if (draggingId !== id && a.user_weight > 0) t.slider.value = a.user_weight;
    } else {
      t.el.classList.remove("active");
      t.fill.style.width = "0%";
    }
  }
  document.getElementById("stat-buffer").textContent = s.buffer_s.toFixed(1);
  document.getElementById("stat-rtf").textContent = s.rtf.toFixed(2);
  const src = document.getElementById("stat-source");
  src.textContent = s.source;
  src.className = `badge ${s.source}`;
}

let toastTimer = null;
function toast(message) {
  const el = document.getElementById("toast");
  el.textContent = message;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2500);
}

connect();
