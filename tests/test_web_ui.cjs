// Run with Node 20+ using node --test tests/test_web_ui.cjs.
// No browser or physical camera access. Use the live local API only when opted in.
const {test} = require("node:test");
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const vm = require("node:vm");
const web = join(__dirname, "..", "web");
const html = readFileSync(join(web, "index.html"), "utf8");

function element(tag) {
  return {
    tag, children: [], value: "", textContent: "", disabled: false, hidden: false,
    dataset: {}, listeners: {}, style: {}, readyState: 3,
    append(...nodes) { this.children.push(...nodes); },
    replaceChildren(...nodes) { this.children = nodes; },
    get options() { return this.children; },
    setAttribute(key, v) { this[key] = v; },
    removeAttribute(key) { delete this[key]; },
    addEventListener(key, cb) { (this.listeners[key] ??= []).push(cb); },
    dispatch(key) { for (const fn of this.listeners[key] ?? []) fn({target: this}); },
    classList: {toggle() {}, add() {}, remove() {}},
  };
}

async function createUI(fetch) {
  const nodes = {};
  for (const [,tag,id] of html.matchAll(/<(\w+) [^>]*?\bid="([^"]+)"/g)) {
    assert.ok(!nodes[id], "duplicate id " + id);
    nodes[id] = element(tag);
  }
  for (const key of ["device","compare-device"]) nodes[key].value = "cpu";
  for (const key of ["threshold","compare-threshold"]) nodes[key].value = "50";
  const document = {
    getElementById(id) { assert.ok(nodes[id], "unknown id " + id); return nodes[id]; },
    querySelectorAll() { return []; }, querySelector() { return element("a"); },
    createElement: element
  };
  const navigator = {mediaDevices: {}};
  const context = vm.createContext({document, navigator, window:element("window"), fetch,
    URL, URLSearchParams, AbortController, Blob, setTimeout, console});
  const run = code => vm.runInContext(code, context);
  run(readFileSync(join(web,"app.js"), "utf8"));
  await run(readFileSync(join(web,"compare.js"), "utf8"));
  return {nodes, context, run, navigator};
}

const fixtures = [1,2,3].map(n => ({
  id:"E0"+n, model:"YOLOv8n — Run "+n, sha256:"hash"+n, status:"ready", weights_bytes:10
}));
const mockFetch = async url => ({ok:true, json:async () => {
  if (url === "/api/models") return {models: fixtures.map(m => m.model)};
  if (url === "/api/experiments") return {experiments: fixtures};
  return {width:3, height:3, results:fixtures.map(m => ({...m, rows:[], processing_ms:1,
    counts:{Uncertain:0}, image:"data:image/png;base64,AA=="}))};
}});

test("comparison keeps zero-detection models in CSV and clears stale results", async () => {
  const {nodes,context,run} = await createUI(mockFetch);
  context.file = Object.assign(new Blob(["fake"], {type:"image/png"}), {name:"photo.png"});
  run("pickComparison(file)");
  await run("runComparison()");
  assert.equal(nodes["compare-cards"].children.length, 3);
  assert.equal(nodes["compare-export"].disabled, false);
  run("download = text => globalThis.exported = text; exportComparison()");
  const records = context.exported.split("\r\n");
  assert.equal(records.length, 4);
  assert.ok(records.every(line => line.split(",").length === 20));
  assert.equal(run("state.history.length"), 0);
  nodes["compare-threshold"].value = "20";
  nodes["compare-threshold"].dispatch("input");
  assert.equal(nodes["compare-export"].disabled, true);
  assert.equal(nodes["threshold"].value, "20");
  assert.equal(run("comparison.data"), null);
});

test("camera release, late permission response, disconnected and denied streams", async () => {
  const {run,navigator,nodes} = await createUI(mockFetch);
  let stops=0, ended;
  const track = {stop(){stops++;}, addEventListener(key, cb){if(key === "ended") ended=cb;}};
  const stream = {getTracks:()=>[track], getVideoTracks:()=>[track]};
  navigator.mediaDevices.getUserMedia = async options => {
    assert.equal(options.audio,false);
    return stream;
  };
  run("setMode('live')");
  await run("startCamera()");
  assert.equal(nodes.camera.srcObject, stream);
  await run("state.live = true; analyze()");
  assert.equal(nodes.camera.srcObject, null);
  assert.equal(stops, 1);
  const pending = run("startCamera()");
  run("navigate('compare')");
  await pending;
  assert.equal(stops, 2);
  assert.equal(nodes.camera.srcObject, null);
  await run("navigate('analyze'); startCamera()");
  ended();
  assert.equal(stops, 3);
  assert.equal(nodes.camera.srcObject, null);
  navigator.mediaDevices.getUserMedia = async () => {throw Error("Access denied");};
  await run("startCamera()");
  assert.match(nodes.message.textContent, /denied/);
});

test("all three local API responses render, zoom and export against one image", {
  skip: !process.env.SMART_RECYCLING_TEST_IMAGE
}, async () => {
  const {run,context,nodes} = await createUI((path,options) =>
    fetch("http://127.0.0.1:8502" + path, {...options, redirect:"error"}));
  const bytes = readFileSync(process.env.SMART_RECYCLING_TEST_IMAGE);
  context.file = Object.assign(new Blob([bytes], {type:"image/jpeg"}), {name:"validation.jpg"});
  run("pickComparison(file)");
  assert.equal(nodes["compare-run"].disabled, false);
  await run("runComparison()");
  assert.equal(nodes["compare-export"].disabled, false, nodes["compare-message"].textContent);
  const data = run("comparison.data");
  assert.equal(data.results.length, 3);
  assert.equal(data.image_sha256,require("node:crypto").createHash("sha256").update(bytes).digest("hex"));
  assert.equal(nodes["compare-cards"].children.length, 3);
  nodes["compare-zoom"].showModal = () => {};
  for (const [index,card] of nodes["compare-cards"].children.entries()) {
    assert.equal(card.children.at(-1).download, "E0" + (index+1) + "_annotated.png");
    card.children[1].dispatch("click");
    assert.equal(nodes["zoom-image"].src, data.results[index].image);
    assert.ok(data.results[index].image.startsWith("data:image/png;base64,iVBOR"));
  }
  run("download = text => globalThis.exported = text; exportComparison()");
  const records = context.exported.split("\r\n");
  assert.equal(records.length, 1 + data.results.reduce((n,m) => n+Math.max(m.rows.length,1),0));
  assert.ok(records.slice(1).every(line => line.includes(data.image_sha256) && line.includes(data.rules_sha256)));
  console.log("Detected objects",data.results.map(m=>m.rows.length),"CSV data rows",records.length-1);
});
