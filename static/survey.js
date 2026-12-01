"use strict";

const element = id => document.getElementById(id);
const state = { workspaces: [], captures: [], survey: null, current: null, spots: [], tools: {}, points: [], pixel: null, results: [], active: null, tab: "measure", batch: null,
  handover: { resultId: null, editors: [], suggestedFor: null, sheet: null, file: null, inspection: null } };
const labels = {
  minimum_cover:"Required coverage", min_coverage:"Required scale support",
  minimum_support:"Required image support", blue_trace_threshold:"Blue trace-cue threshold",
  half_width_mm:"Sample half-width (mm)", spacing_mm:"Station spacing (mm)",
  min_change:"Minimum crossing contrast", shift_x:"Horizontal shift (px)", shift_y:"Vertical shift (px)",
  second_shift_x:"Second photo horizontal shift (px)", second_shift_y:"Second photo vertical shift (px)",
  overlap_difference:"Overlap light difference", change_delta:"Minimum Lab difference",
  datum_y:"Depth datum row (px)", station_mm:"Horizontal station interval (mm)",
  sample_radius:"Vertical half-window (px)", minimum_contrast:"Minimum supported contrast",
  min_mm:"Minimum layer thickness (mm)", max_mm:"Maximum layer thickness (mm)",
  relief_radius:"Grain relief radius (px)", grain_contrast:"Local grain threshold",
  maximum_pixels:"Maximum grain footprint", cell_mm:"Grid square side (mm)",
  required_fraction:"Required measured fraction", max_settle_mm:"Maximum displacement (mm)",
  transmitted_max:"Maximum transmitted lens signal", oblique_max:"Maximum oblique lens signal",
  cell_px:"Section cell size (px)", rim_px:"Optical border width (px)", minimum_light:"Minimum original light",
  descriptor:"Image cue", radius:"Sampling radius (px)", gain_limit:"Maximum channel gain",
  max_conflict:"Maximum luminance difference", delta_light:"Luminance change limit",
  footprint_px:"Search footprint (px)", minimum_pixels:"Minimum pixels", reference_area_mm2:"Known area (mm²)",
  magenta_floor:"Copper tone colour cue", cyan_floor:"Cyan contrast", threshold_margin:"Cue ambiguity",
  minimum_clearance_mm:"Minimum image margin (mm)", maximum_blue_trace_cue:"Maximum blue trace cue",
};
const palettes = {
  vitrail:"linear-gradient(90deg,#171e35,#3b426d,#836598,#c490ad,#fbddb5)",
  icefire:"linear-gradient(90deg,#0a2953,#61b4de,#f5f6f1,#bb3a45,#5b0a21)",
  gray:"linear-gradient(90deg,#161719,#f8f8f8)",
  moss:"linear-gradient(90deg,#0a181a,#167053,#abc069,#f9efa7)",
};
const tabs = ["measure", "results", "exchange"];

const fetchJSON = async (url, opts = {}) => {
  const response = await fetch(url, opts);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The request did not complete.");
  return data;
};
const json = (body, method = "POST") => ({ method, headers: {"Content-Type":"application/json"}, body: JSON.stringify(body) });
const capURL = (id, suffix) => "/api/captures/" + id + "/" + suffix;
const resURL = (id, suffix = "") => "/api/results/" + id + (suffix ? "/" + suffix : "");
const surveyURL = (suffix = "") => "/api/workspaces/" + state.survey.id + (suffix ? "/" + suffix : "");
const operation = () => element("operation").value;
const op = () => state.tools[operation()];
const make = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
};
const itemLabel = (key) => labels[key] || key.replaceAll("_", " ");
const valueLabel = value => value === null || value === undefined ? "—" : typeof value === "boolean" ? (value ? "Yes" : "No") : typeof value === "object" ? JSON.stringify(value) : String(value);
const err = error => notice(error.message, true);

function notice(value, error = false) {
  element("notice").textContent = value;
  element("notice").classList.toggle("error", error);
}
function longDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? String(value) : date.toLocaleString([], {hour12:false});
}
function option(value, title) {
  const item = make("option", title);
  item.value = value;
  return item;
}
function settings(values) {
  return new URLSearchParams(values).toString();
}
function setTools(tools) {
  state.tools = tools;
  const groups = new Map();
  const options = [];
  for (const [id, tool] of Object.entries(tools)) {
    if (!groups.has(tool.group)) {
      const group = make("optgroup");
      group.label = tool.group;
      groups.set(tool.group, group);
      options.push(group);
    }
    groups.get(tool.group).append(option(id, tool.title));
  }
  const selector = element("operation");
  selector.replaceChildren(...options);
  if (tools["layer-trace"]) selector.value = "layer-trace";
}
async function listSurveys() {
  const data = await fetchJSON("/api/workspaces");
  state.workspaces = data.workspaces;
  const picker = element("survey-select");
  picker.replaceChildren(option("", "Choose a survey"), ...data.workspaces.map(item => option(item.id, item.title)));
  if (state.survey) picker.value = state.survey.id;
}
async function loadSurvey(id, selected) {
  const data = await fetchJSON("/api/workspaces/" + id);
  state.survey = data.workspace;
  state.captures = data.captures;
  state.current = null;
  state.active = null;
  state.spots = [];
  element("survey-select").value = id;
  element("survey-title").textContent = data.workspace.title;
  element("survey-location").textContent = data.workspace.location || "Local survey";
  element("upload-capture").disabled = false;
  element("saved-detail").hidden = true;
  resetMarks();
  paintCaptures();
  if (state.captures.length) {
    await selectCapture(state.captures.find(item => item.id === selected) || state.captures[0]);
  } else {
    element("download-native-photo").hidden = true;
    element("figure").hidden = true;
    element("empty-view").hidden = false;
    element("capture-name").textContent = "Section viewer";
    element("capture-info").textContent = "Import a profile photograph and its measured support mask.";
    updateFields();
  }
  await listFindings();
  remember();
}
function remember() {
  if (state.survey) localStorage.setItem("snowsection-last", JSON.stringify({survey:state.survey.id,capture:state.current?.id}));
}
function paintCaptures() {
  const current = state.current?.id;
  const list = state.captures.map(item => {
    const button = make("button", undefined, "capture-button");
    button.type = "button";
    button.setAttribute("aria-pressed", String(item.id === current));
    const preview = make("img");
    preview.alt = "";
    preview.loading = "lazy";
    preview.src = capURL(item.id, "view.png") + "?view=original";
    const desc = make("span");
    const name = make("strong", item.measurement.name);
    const timestamp = make("small", item.measurement.captured_at.substring(11,16) + " UTC · " + item.width + "×" + item.height);
    desc.append(name, timestamp);
    button.append(preview, desc);
    button.addEventListener("click", () => selectCapture(item).catch(err));
    return button;
  });
  element("capture-list").replaceChildren(...list);
}
async function selectCapture(item) {
  state.current = item;
  resetMarks();
  paintCaptures();
  element("capture-name").textContent = item.measurement.name;
  const phase = item.measurement.stage === "unrecorded" ? "" : " · " + item.measurement.stage;
  const light = item.measurement.light_mode === "unrecorded" ? "" : " · " + item.measurement.light_mode + phase;
  element("capture-info").textContent = longDate(item.measurement.captured_at) + light + " · " + item.measurement.mm_per_pixel + " mm/px · " + Math.round(item.valid_fraction * 100) + "% valid" + (item.measurement.synthetic ? " · Synthetic exercise" : "");

  element("empty-view").hidden = true;
  element("figure").hidden = false;
  updateFields();
  showTab("measure");
  await Promise.all([paintView(), listSpots()]);
  remember();
}
async function paintView() {
  const item = state.current;
  if (!item) return;
  element("download-native-photo").href = capURL(item.id,"data/supplied");
  element("download-native-photo").hidden = false;
  const view = element("view-style").value;
  const palette = element("palette").value;
  const response = await fetch(capURL(item.id,"view.png") + "?" + settings({view,palette}));
  if (!response.ok) throw new Error("The selected frame could not be displayed.");
  const blob = await response.blob();
  if (state.current?.id !== item.id || view !== element("view-style").value || palette !== element("palette").value) return;
  const image = element("capture-image");
  const fresh = URL.createObjectURL(blob);
  if (image.dataset.blob) URL.revokeObjectURL(image.dataset.blob);
  image.dataset.blob = fresh;
  image.src = fresh;
  const lower = response.headers.get("X-Display-Lower"), upper = response.headers.get("X-Display-Upper");
  element("scale-left").textContent = lower === null ? (view === "support" ? "Detector support" : "Original image") : lower + " luminance";
  element("scale-right").textContent = upper === null ? "" : upper;
  element("gradient").hidden = lower === null;
  element("gradient").style.background = palettes[palette];
  drawOverlay();
}
function resetMarks() {
  state.points = [];
  state.pixel = null;
  element("clear-marks").disabled = true;
  element("save-spot").disabled = true;
  element("point-reading").textContent = "";
  element("marks-status").textContent = "";
  drawOverlay();
}
function drawOverlay() {
  const canvas = element("overlay");
  const active = state.current;
  if (!active) return;
  canvas.width = active.width;
  canvas.height = active.height;
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  if (!state.points.length) return;
  const coords = state.points;
  context.strokeStyle = "#ecf4c2";
  context.fillStyle = "#e9d48d55";
  context.lineWidth = Math.max(1, canvas.width / 450);
  context.beginPath();
  context.moveTo(coords[0][0], coords[0][1]);
  for (const [x,y] of coords.slice(1)) context.lineTo(x,y);
  if (op()?.drawing === "polygon" && coords.length >= 3) {
    context.closePath();
    context.fill();
  }
  context.stroke();
  for (const [x,y] of coords) {
    context.fillStyle = "#faeec7";
    context.beginPath();
    context.arc(x,y,Math.max(2,canvas.width / 200),0,2*Math.PI);
    context.fill();
  }
}
function pointer(event) {
  const bounds = element("overlay").getBoundingClientRect();
  const item = state.current;
  if (!item || !bounds.width || !bounds.height) return null;
  const x = Math.max(0, Math.min(item.width - 1, Math.floor((event.clientX - bounds.left) * item.width / bounds.width)));
  const y = Math.max(0, Math.min(item.height - 1, Math.floor((event.clientY - bounds.top) * item.height / bounds.height)));
  return [x,y];
}
async function pick(event) {
  const item = state.current;
  const mark = pointer(event);
  if (!mark || !item) return;
  state.pixel = mark;
  if (op().drawing !== "none") {
    if ((op().drawing === "pair" && state.points.length === 2) || op().drawing === "point") state.points = [];
    if (state.points.length < 24) state.points.push(mark);
    element("clear-marks").disabled = !state.points.length;
    element("marks-status").textContent = state.points.length + (state.points.length === 1 ? " mark" : " marks");
    drawOverlay();
  }
  await readNativePoint(item,mark);
}
async function readNativePoint(item,mark) {
  const observed = await fetchJSON(capURL(item.id,"read") + "?" + settings({x:mark[0],y:mark[1]}));
  if (state.current?.id !== item.id || state.pixel !== mark) return;
  element("point-reading").textContent = "Pixel " + mark.join(", ") + " · " + (observed.centre_rgb === null ? "Unmeasured" : "RGB " + observed.centre_rgb.join(" / "));
  element("save-spot").disabled = !observed.valid;
}
async function listSpots() {
  const item = state.current;
  if (!item) {
    element("spots").replaceChildren();
    return;
  }
  const data = await fetchJSON(capURL(item.id,"spots"));
  if (state.current?.id !== item.id) return;
  state.spots = data.spots;
  const sheet = element("spot-contact");
  sheet.hidden = !state.spots.length;
  sheet.href = capURL(item.id,"spot-sheet.png");
  element("spots").replaceChildren(...data.spots.map(spot => {
    const marker = make("div", spot.title, "spot-item");
    marker.append(make("small", spot.x + ", " + spot.y + " · " + "RGB " + valueLabel(spot.observed.median_rgb)));
    return marker;
  }));
}
function configureField(key, initial) {
  const label = make("label", itemLabel(key), "field");
  const options = {descriptor:["blue_trace","copper_tone","shade"], model:["translation","rigid","affine"], palette:Object.keys(palettes)};
  const entry = options[key] ? make("select") : make("input");
  if (options[key]) entry.append(...options[key].map(value => option(value,value)));
  if (typeof initial === "number") {
    entry.type = "number";
    entry.step = "any";
  }
  entry.value = initial;
  entry.dataset.parameter = key;
  label.append(entry);
  return label;
}
function updateFields() {
  const tool = op();
  if (!tool) return;
  const instructions = {
    polygon:"Click three or more vertices to draw a measurement area. No marks selects the full frame.",
    line:"Click along the trace to add vertices. No marks uses the suggested line.",
    pair:"Click the two required locations on the image.",
    point:"Choose the measured source pixel.",
    none:"Click a pixel for a RGB reading.",
  };
  element("drawing-instructions").textContent = {
    "layer-trace":"Mark a window enclosing one visible boundary. Depth is measured from the datum row.",
    "band-thickness":"Mark the window containing both flanks of a thin, darker layer.",
    "ice-lens":"Choose transmitted light first and the oblique exposure second, from the same recorded stage.",
    "settling-compare":"Select a before and after photograph under the same light.",
    "settling-depth":"Mark a window around a darkening boundary in both aligned stages.",
  }[operation()] || instructions[tool.drawing];
  element("parameter-fields").replaceChildren(...Object.entries(tool.defaults).map(([field, value]) => configureField(field,value)));
  element("advanced").value = "";
  const trace = [[115,122],[606,122],[606,181],[115,181]];
  const band = [[100,197],[614,197],[614,260],[100,260]];
  const grains = [[170,264],[444,264],[444,350],[170,350]];
  const examples = {
    overlap:{tiles:[{x:0,y:0},{x:4,y:-3}]},
    scale:{references:[{points:[[535,466],[635,466]],length_mm:24}]},
    "layer-trace":{points:trace},
    "band-thickness":{points:band},
    "grain-footprints":{points:grains},
    "grain-grid":{points:grains},
    "dual-coverage":{points:[[100,130],[614,130],[614,401],[100,401]]},
    "ice-lens":{points:[[100,204],[614,204],[614,255],[100,255]]},
    "settling-compare":{points:[[100,98],[614,98],[614,274],[100,274]],shift_x:-4,shift_y:3},
    "settling-depth":{points:trace,shift_x:-4,shift_y:3},
  };
  element("advanced").placeholder = JSON.stringify(examples[operation()] || {});
  configureControlPatches(state.current?.measurement.synthetic && examples[operation()]);
  const others = state.captures.filter(item => item.id !== state.current?.id);
  const extra = element("other-captures");
  if (tool.maximum === 2) {
    const choice = make("select");
    choice.id = "secondary";
    choice.append(option("","Choose a capture"), ...others.map(x => option(x.id,x.measurement.name)));
    const paired = others.find(item => {
      const source = state.current?.measurement;
      if (!source) return false;
      if (["ice-lens","dual-coverage"].includes(operation())) return item.measurement.stage === source.stage && item.measurement.light_mode === "raking";
      if (["settling-compare","settling-depth"].includes(operation())) return item.measurement.stage === "after" && item.measurement.light_mode === source.light_mode;
      return false;
    });
    if (paired) choice.value = paired.id;
    const label = make("label","Second capture");
    label.append(choice);
    extra.replaceChildren(label);
  } else if (tool.maximum > 2) {
    const listing = make("div", undefined, "check-list");
    for (const item of others) {
      const label = make("label", item.measurement.name, "check");
      const check = make("input");
      check.value = item.id;
      check.type = "checkbox";
      check.className = "timed-choice";
      label.prepend(check);
      listing.append(label);
    }
    extra.replaceChildren(make("p","Additional captures"), listing);
  } else {
    extra.replaceChildren();
  }
  element("preview").disabled = !state.current;
  element("save").disabled = !state.current;
  element("analysis-result").hidden = true;
}
function configureControlPatches(example) {
  const container = element("control-patches");
  container.replaceChildren();
  container.hidden = !example;
  if (!example) return;
  const demo = make("button", "Load exercise positions");
  demo.type = "button";
  demo.addEventListener("click", () => {
    element("advanced").value = JSON.stringify(example,null,2);
    element("clear-marks").click();
    notice("Exercise positions loaded.");
  });
  container.append(demo);
}

function inputForMeasurement(save) {
  const selected = state.current;
  const tool = op();
  if (!selected) throw new Error("Choose a capture first.");
  const captures = [selected.id];
  if (tool.maximum === 2 && element("secondary")?.value) captures.push(element("secondary").value);
  if (tool.maximum > 2) captures.push(...Array.from(document.querySelectorAll(".timed-choice:checked")).map(item => item.value));
  const params = {};
  for (const input of document.querySelectorAll("[data-parameter]")) {
    if (!input.value) continue;
    params[input.dataset.parameter] = input.type === "number" ? Number(input.value) : input.value;
  }
  const custom = element("advanced").value.trim();
  if (custom || ["overlap","classify","scale"].includes(operation())) {
    const advanced = JSON.parse(custom || element("advanced").placeholder);
    if (!advanced || typeof advanced !== "object" || Array.isArray(advanced)) throw new Error("Advanced parameters must be a JSON object.");
    Object.assign(params, advanced);
  }
  if (state.points.length) {
    if (tool.drawing === "pair" && state.points.length !== 2) throw new Error("Mark two locations on the image.");
    if (tool.drawing === "line" && state.points.length < 2) throw new Error("Mark at least two profile points.");
    if (tool.drawing === "polygon" && state.points.length < 3) throw new Error("Mark at least three polygon vertices.");
    if (tool.drawing === "pair") params.markers = state.points;
    else if (tool.drawing === "point") [params.x,params.y] = state.points[0];
    else if (tool.drawing !== "none") params.points = state.points;
  }
  if (captures.length < tool.minimum) throw new Error("Select at least " + tool.minimum + " captures.");
  return { operation:operation(), captures, params, save };
}
function metrics(target, statistics) {
  const stats = make("div",undefined,"metrics");
  for (const [name,value] of Object.entries(statistics || {})) {
    const metric = make("div", undefined, "metric");
    metric.append(make("strong",valueLabel(value)), make("small",itemLabel(name)));
    stats.append(metric);
  }
  target.replaceChildren(stats);
}
function profileChart(item) {
  const values =  item.blue_trace_cue || item.reference_blue_trace_cue || item.luminance;
  if (!Array.isArray(values)) return null;
  const finite = values.filter(x => x !== null);
  if (!finite.length) return null;
  const canvas = make("canvas",undefined,"profile-chart");
  canvas.width = 360;
  canvas.height = 120;
  const draw = canvas.getContext("2d");
  const min = Math.min(...finite), max = Math.max(...finite);
  draw.strokeStyle = "#a9e5ae";
  draw.lineWidth = 1.7;
  draw.beginPath();
  let pen = false;
  for (const [index,value] of values.entries()) {
    if (value === null) {pen = false; continue;}
    const x = 8 + index / Math.max(1, values.length - 1) * 344;
    const y = 109 - (value - min) / Math.max(0.01,max - min) * 98;
    if (!pen) draw.moveTo(x,y);
    else draw.lineTo(x,y);
    pen = true;
  }
  draw.stroke();
  return canvas;
}
function reportData(target, report) {
  const result = [];
  if (report.legend) result.push(make("p",report.legend));
  if (report.decision?.reason) result.push(make("p",report.decision.reason));
  if (report.profile) {
    const profile = profileChart(report.profile);
    if (profile) result.push(profile);
  }
  for (const [key, rows] of Object.entries(report)) {
    if (key === "captures" || !Array.isArray(rows) || !rows.length || Array.isArray(rows[0]) || typeof rows[0] !== "object") continue;
    const detail = make("details",undefined,"data-block");
    const summary = make("summary",itemLabel(key) + " · " + rows.length);
    const content = make("div",undefined,"table-scroll");
    const table = make("table");
    const header = make("tr");
    const cols = Object.keys(rows[0]);
    header.append(...cols.map(name => make("th",itemLabel(name))));
    table.append(header);
    for (const row of rows.slice(0, 120)) {
      const tr = make("tr");
      tr.append(...cols.map(name => make("td",valueLabel(row[name]))));
      table.append(tr);
    }
    content.append(table);
    detail.append(summary,content);
    result.push(detail);
  }
  target.replaceChildren(...result);
}
async function measure(save) {
  const body = inputForMeasurement(save);
  notice(save ? "Saving finding…" : "Measuring…");
  element("save").disabled = element("preview").disabled = true;
  try {
    const response = await fetchJSON(surveyURL("measure"), json(body));
    const report = response.report;
    element("analysis-result").hidden = false;
    element("analysis-title").textContent = report.title;
    metrics(element("analysis-stats"), report.statistics);
    reportData(element("analysis-details"), report);
    notice(save ? "Finding saved." : "Measurement complete.");
    if (save) {
      await listFindings();
      await showFinding(response.id);
      showTab("results");
    }
  } finally {
    element("save").disabled = element("preview").disabled = !state.current;
  }
}
function showTab(key) {
  state.tab = key;
  for (const tab of tabs) {
    element(tab + "-panel").hidden = tab !== key;
    if (tab === key) element(tab + "-tab").setAttribute("aria-current", "page");
    else element(tab + "-tab").removeAttribute("aria-current");
  }
}
async function listFindings() {
  if (!state.survey) return;
  const data = await fetchJSON(surveyURL("results"));
  state.results = data.results;
  element("result-count").textContent = data.results.length || "";
  paintFindings();
}
function paintFindings() {
  const choices = state.results.map(item => {
    const button = make("button",item.title + (item.review ? " · " + item.review.status : ""));
    button.setAttribute("aria-pressed", String(item.id === state.active?.id));
    button.addEventListener("click", () => showFinding(item.id).catch(err));
    return button;
  });
  element("saved-list").replaceChildren(...choices.length ? choices : [make("p","No findings have been saved.")]);
  element("exchange-items").replaceChildren(...state.results.map(item => {
    const label = make("label",item.title,"check");
    const checkbox = make("input");
    checkbox.type = "checkbox";
    checkbox.value = item.id;
    label.prepend(checkbox);
    return label;
  }));
  paintHandoverResults();
}
async function showFinding(id) {
  const [data, layers] = await Promise.all([fetchJSON(resURL(id)),fetchJSON(resURL(id,"layers"))]);
  state.active = data;
  element("saved-detail").hidden = false;
  element("saved-title").textContent = data.report.title;
  element("saved-info").textContent = longDate(data.created_at) + " · " + data.report.unit + " · " + data.report.captures.map(cap => cap.name).join(", ");
  element("result-layer").replaceChildren(option("none","Measurements only"), ...layers.layers.map(layer => option(layer,itemLabel(layer))));
  if (layers.layers.includes(data.report.default_layer)) element("result-layer").value = data.report.default_layer;
  element("table-choice").replaceChildren(...data.tables.map(table => option(table,itemLabel(table))));
  element("eligible").textContent = data.review.eligibility.reason;
  element("verify-result").disabled = !data.review.eligibility.eligible;
  element("status-history").replaceChildren(...data.review.history.map(row => make("p",row.status + " · " + row.reviewer + " · " + longDate(row.recorded_at) + (row.note ? " · " + row.note : ""))));
  metrics(element("saved-stats"), data.report.statistics);
  reportData(element("saved-data"), data.report);
  updateEvidenceLinks();
  paintFindings();
}
function updateEvidenceLinks() {
  const id = state.active?.id;
  if (!id) return;
  const layer = element("result-layer").value;
  const selected = {layer};
  element("saved-image").src = resURL(id,"view.png") + "?" + settings(selected);
  element("download-plate").href = resURL(id,"plate.png") + "?" + settings(selected);
  element("download-grid").href = resURL(id,"grid.csv");
  element("download-table").href = resURL(id,"table.csv") + "?" + settings({name:element("table-choice").value});
}
async function review(status) {
  const data = state.active;
  if (!data) return;
  const payload = {
    status, revision:data.review.decision?.revision || 0, reviewer:element("reviewer").value,
    note:element("review-note").value,
  };
  await fetchJSON(resURL(data.id,"review"),json(payload));
  await listFindings();
  await showFinding(data.id);
  notice("Inspection decision saved.");
}
async function saveBundle() {
  if (!state.survey) return;
  const ids = Array.from(element("exchange-items").querySelectorAll(":checked")).map(input => input.value);
  if (!ids.length) throw new Error("Mark the findings to include first.");
  const response = await fetch(surveyURL("exchange"), json({results:ids,include_captures:element("with-original").checked}));
  if (!response.ok) throw new Error((await response.json()).error);
  await saveDownload(response,"snowsection-evidence.zip");
}
async function saveDownload(response, name) {
  const anchor = make("a");
  const href = URL.createObjectURL(await response.blob());
  anchor.href = href;
  anchor.download = name;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(href),3000);
}
const on = (id,event,handler) => element(id).addEventListener(event,handler);
const click = (id,action) => on(id,"click",() => Promise.resolve().then(action).catch(err));
const submit = (id,action) => on(id,"submit",ev => {ev.preventDefault(); Promise.resolve().then(action).catch(err);});
on("overlay","pointermove",ev => {
  const point = pointer(ev);
  if (point) element("cursor-position").textContent = "x " + point[0] + " · y " + point[1];
});
on("overlay","click",ev => pick(ev).catch(err));
on("capture-image","load",drawOverlay);
on("operation","change",() => {resetMarks(); updateFields();});
on("survey-select","change",ev => {if (ev.target.value) loadSurvey(ev.target.value).catch(err);});
on("view-style","change",() => paintView().catch(err));
on("palette","change",() => paintView().catch(err));
on("result-layer","change",updateEvidenceLinks);
on("table-choice","change",updateEvidenceLinks);
click("clear-marks",resetMarks);
click("open-demo",async () => {
  notice("Opening the sample profile…");
  const survey = await fetchJSON("/api/workspaces/demo",json({}));
  await listSurveys();
  await loadSurvey(survey.id);
  notice("Sample profile ready.");
});
click("new-survey",() => element("survey-dialog").showModal());
click("upload-capture",() => element("upload-dialog").showModal());
click("save-spot",() => element("spot-dialog").showModal());
for (const key of tabs) click(key + "-tab",() => showTab(key));
for (const button of document.querySelectorAll("[data-close]")) button.addEventListener("click",() => element(button.dataset.close).close());
click("preview",() => measure(false));
click("save",() => measure(true));
click("retake-result",() => review("retake"));
click("reproduce-result",async () => {
  if (!state.active) return;
  const data = await fetchJSON(resURL(state.active.id,"reproduce"),json({}));
  notice(data.match ? "The rerun matches the saved report and all measurement planes." : "One or more saved measurements differ from a rerun.", !data.match);
});
click("export-exchange",saveBundle);
click("export-field-sheet",async () => {
  if (!state.survey) return;
  const ids = Array.from(element("exchange-items").querySelectorAll(":checked")).map(input => input.value);
  if (!ids.length) throw new Error("Mark the findings to include first.");
  const response = await fetch(surveyURL("field-sheet.pdf"),json({results:ids}));
  if (!response.ok) throw new Error((await response.json()).error);
  await saveDownload(response,"snowsection-field-sheet.pdf");
});
submit("batch-form",async () => {
  if (!state.survey) throw new Error("Open the target survey first.");
  const form = element("batch-form");
  const data = await fetchJSON(surveyURL("intake/preview"),{method:"POST",body:new FormData(form)});
  state.batch = {survey:state.survey.id, file:form.elements.bundle.files[0], checksum:data.checksum};
  element("batch-verification").replaceChildren(
    make("p",data.title + " · " + data.count + " capture(s)"),
    ...data.captures.map(item => make("p",item.name + " · " + item.measured_pixels + " measured pixels"))
  );
  element("batch-commit").disabled = false;
});
click("batch-commit",async () => {
  const form = element("batch-form");
  const batch = state.batch;
  if (!state.survey || !batch || batch.survey !== state.survey.id || batch.file !== form.elements.bundle.files[0]) {
    throw new Error("Preview the selected capture archive in this survey first.");
  }
  const body = new FormData(form);
  body.set("checksum",batch.checksum);
  const data = await fetchJSON(surveyURL("intake/commit"),{method:"POST",body});
  await loadSurvey(state.survey.id);
  element("batch-commit").disabled = true;
  notice(data.previously_imported ? "This capture archive was previously imported." : "Capture archive imported.");
});
submit("survey-form",async () => {
  const form = element("survey-form");
  const survey = await fetchJSON("/api/workspaces",json(Object.fromEntries(new FormData(form))));
  element("survey-dialog").close();
  form.reset();
  await listSurveys();
  await loadSurvey(survey.id);
});
submit("upload-form",async () => {
  if (!state.survey) return;
  const form = element("upload-form");
  const item = await fetchJSON(surveyURL("captures"),{method:"POST",body:new FormData(form)});
  element("upload-dialog").close();
  form.reset();
  await listSurveys();
  await loadSurvey(state.survey.id,item.id);
  notice("Capture saved.");
});
submit("spot-form",async () => {
  if (!state.current || !state.pixel) return;
  const form = element("spot-form");
  const body = Object.fromEntries(new FormData(form));
  [body.x,body.y] = state.pixel;
  await fetchJSON(capURL(state.current.id,"spots"),json(body));
  element("spot-dialog").close();
  form.reset();
  await listSpots();
});
submit("review-form",() => review("verified"));
submit("check-exchange",async () => {
  const form = element("check-exchange");
  const response = await fetchJSON("/api/exchange/verify",{method:"POST",body:new FormData(form)});
  element("restore-exchange").hidden = !response.originals.every(item => item.original_included);
  element("exchange-verification").replaceChildren(
    make("p",response.survey + " · " + response.results.length + " findings · all declared checksums verified."),
    ...response.originals.map(item => make("p",item.name + " · " + (item.original_included ? "Original plane checked" : "Reference only")))
  );
});
click("restore-exchange",async () => {
  const form = element("check-exchange");
  const data = await fetchJSON("/api/exchange/restore",{method:"POST",body:new FormData(form)});
  await listSurveys();
  await loadSurvey(data.survey.id);
  notice("Restored " + data.results + " findings for independent review.");
});
async function boot() {
  const toolData = await fetchJSON("/api/tools");
  setTools(toolData.tools);
  updateFields();
  await listSurveys();
  let recent = null;
  try { recent = JSON.parse(localStorage.getItem("snowsection-last")); } catch {}
  if (recent?.survey && state.workspaces.some(item => item.id === recent.survey)) await loadSurvey(recent.survey,recent.capture);
}
boot().catch(err);

// ---------- Authorized dual-photo colour handover ----------
const HO_REASON_TEXT = {
  authorization_scope_insufficient: "授权范围不够 · authorization scope insufficient",
  source_not_captured: "原照没拍实 · source photo not captured",
  both: "两类限制同时发生 · both limits",
  recomputable: "落在授权证据内 · recomputable",
};

function hoTable(headers, rows) {
  const table = make("table");
  const head = make("tr");
  for (const h of headers) head.append(make("th", h));
  const thead = make("thead"); thead.append(head); table.append(thead);
  const tbody = make("tbody");
  for (const row of rows) {
    const tr = make("tr");
    for (const cell of row) tr.append(make("td", cell === null || cell === undefined ? "" : String(cell)));
    tbody.append(tr);
  }
  table.append(tbody);
  return table;
}

function handoverBadge(available) {
  return make("span", available ? "AVAILABLE · 可做" : "BLOCKED · 证据不足",
    "ho-badge " + (available ? "ok" : "blocked"));
}

function paintHandoverResults() {
  const select = element("handover-result");
  if (!select) return;
  const previous = state.handover.resultId || select.value;
  const choices = state.results.map(item => option(item.id,
    item.title + " · " + item.operation + (item.review ? " · " + item.review.status : " · unreviewed")));
  select.replaceChildren(...(choices.length ? choices : [option("", "Save a colour-change finding first")]));
  const preferred = state.results.find(r => r.id === previous)
    || state.results.find(r => r.operation === "lab-pair")
    || state.results.find(r => r.operation === "settling-compare")
    || state.results[0];
  if (preferred) {
    select.value = preferred.id;
    state.handover.resultId = preferred.id;
    if (state.handover.suggestedFor !== preferred.id) loadHandoverSuggest(preferred.id).catch(err);
  }
}

function drawRegionRect(card, canvas) {
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  let values;
  try { values = readRegionInputs(card); } catch { return; }
  const [left, top, right, bottom] = values;
  context.lineWidth = Math.max(1.5, canvas.width / 320);
  context.fillStyle = "rgba(255,217,122,0.15)";
  context.strokeStyle = "#ffd97a";
  context.fillRect(left, top, right - left, bottom - top);
  context.strokeRect(left, top, right - left, bottom - top);
}

function readRegionInputs(card) {
  const values = [];
  for (const axis of ["left", "top", "right", "bottom"]) {
    const input = card.querySelector('input[data-axis="' + axis + '"]');
    const value = Number(input.value);
    if (!Number.isFinite(value)) throw new Error("Region coordinates must be whole pixel numbers.");
    values.push(Math.round(value));
  }
  const [left, top, right, bottom] = values;
  if (!(left < right && top < bottom)) throw new Error("Each authorization region needs left < right and top < bottom.");
  return values;
}

function buildRegionCard(cap, markerSummary) {
  const card = make("div", undefined, "region-card");
  const head = make("div", undefined, "region-card-head");
  head.append(make("strong", cap.role === "reference"
    ? "① Reference photo · 第一张（基准原图网格）"
    : "② Moving photo · 第二张（对位后采样）"));
  head.append(make("small", cap.name + " · " + cap.width + "×" + cap.height +
    " · " + cap.valid_count + " supported px · " + cap.capture_id.slice(0, 8)));
  card.append(head);

  const wrap = make("div", undefined, "region-thumb-wrap");
  const image = make("img");
  image.className = "region-thumb";
  image.src = capURL(cap.capture_id, "view.png") + "?view=original";
  image.alt = cap.name;
  const canvas = make("canvas", undefined, "region-canvas");
  canvas.width = cap.width;
  canvas.height = cap.height;
  wrap.append(image, canvas);
  card.append(wrap);

  const inputs = make("div", undefined, "region-inputs");
  const axes = [["left", "L · left"], ["top", "T · top"], ["right", "R · right"], ["bottom", "B · bottom"]];
  cap.suggested_region.forEach((value, index) => {
    const label = make("label", axes[index][1]);
    const input = make("input");
    input.type = "number";
    input.min = "0";
    input.step = "1";
    input.value = value;
    input.dataset.axis = axes[index][0];
    input.dataset.role = cap.role;
    input.addEventListener("input", () => drawRegionRect(card, canvas));
    label.append(input);
    inputs.append(label);
  });
  card.append(inputs);

  if (markerSummary) card.append(make("small", markerSummary, "region-marker-note"));
  requestAnimationFrame(() => drawRegionRect(card, canvas));
  return card;
}

async function loadHandoverSuggest(resultId) {
  state.handover.resultId = resultId;
  const data = await fetchJSON("/api/results/" + resultId + "/handover/suggest");
  state.handover.suggestedFor = resultId;
  state.handover.editors = data.captures;
  const markerNote = role => {
    if (!data.markers.length) return "The carried alignment is a stated shift/transform without recorded marker pairs; independent marker refit is not possible from this record (adopt mode still works).";
    const inside = data.markers.filter(m => role === "reference" ? m.reference_in_suggested : m.moving_in_suggested).length;
    return "Recorded alignment markers: " + inside + "/" + data.markers.length + " lie inside the suggested region.";
  };
  const host = element("handover-region-editors");
  host.replaceChildren(...data.captures.map(cap => buildRegionCard(cap, markerNote(cap.role))));
  element("handover-plan-output").replaceChildren(
    make("p", "Suggested regions cover the saved measurement polygon and its mapped footprint. Edit the rectangles to the actually authorized regions, then analyze or build."));
}

function collectHandoverBody() {
  const id = element("handover-result").value;
  if (!id) throw new Error("Choose a saved colour-difference record first.");
  const cards = Array.from(element("handover-region-editors").querySelectorAll(".region-card"));
  if (cards.length !== 2) throw new Error("The two authorization region editors have not loaded yet.");
  const operator = element("handover-operator").value;
  const issuer = element("handover-issuer").value;
  const authorizations = cards.map(card => {
    const role = card.querySelector("input[data-role]").dataset.role;
    const editor = state.handover.editors.find(item => item.role === role);
    return {
      capture_id: editor.capture_id,
      region: readRegionInputs(card),
      granted_by: operator || issuer,
      scope: "External transmission limited to the declared authorized original-image region and its derived preview/readings.",
    };
  });
  return {
    issuer_lab: issuer,
    operator: operator,
    recipient_lab: element("handover-recipient").value,
    grant_reference: element("handover-grant").value,
    note: element("handover-note").value,
    authorizations,
  };
}

function handoverScopeTable(scope) {
  return hoTable(["Scope item · 范围项", "Pixels / value"], [
    ["Candidate readings in the original measurement area · 候选读数", scope.candidate_pixels],
    [HO_REASON_TEXT.recomputable, scope.recomputable_pixels + " (" +
      ((scope.recomputable_share_of_candidate || 0) * 100).toFixed(1) + "%)"],
    [HO_REASON_TEXT.authorization_scope_insufficient, scope.blocked_authorization_scope_pixels],
    [HO_REASON_TEXT.source_not_captured, scope.blocked_source_not_captured_pixels],
    [HO_REASON_TEXT.both, scope.blocked_both_pixels],
    ["Reference photo lacks support in-region · 参考片区域内缺支持", scope.reference_unsupported_pixels],
    ["Full edge ledger / readings files", "scope/edge-ledger.csv · readings/local-colour-readings.csv"],
  ]);
}

function handoverCapabilityList(caps) {
  const host = make("div", undefined, "ho-capabilities");
  const definitions = [
    ["adopt_verified_alignment_recompute", "A. Adopt the carried alignment and recompute only evidenced local ΔE · 采用原对位，只复算有证局部色差"],
    ["independent_registration_check", "B. Independently refit alignment from the shared marker images · 坚持独立核对对位"],
    ["receipt", "C. Keep a receipt and wait for shareable alignment originals · 证据不足保留回执"],
    ["single_handover_sheet", "D. Recognize only this handover sheet as review qualification · 只认这份交接单"],
  ];
  for (const [key, label] of definitions) {
    const item = caps[key] || { available: false, reason: "Not declared." };
    const row = make("div", undefined, "ho-cap-row");
    const body = make("div");
    body.append(make("strong", label));
    if (item.reason) body.append(make("small", item.reason + (item.reason_code ? " [" + item.reason_code + "]" : "")));
    row.append(body, handoverBadge(item.available));
    host.append(row);
  }
  return host;
}

function buildHandoverSheetView(sheet, consistency) {
  const view = make("div", undefined, "ho-sheet-view");
  const head = make("div", undefined, "ho-sheet-head");
  head.append(make("h4", sheet.identity.operation_title + " · handover " + sheet.sheet_id.slice(0, 8)));
  head.append(make("p", sheet.identity.workspace_title + " · result " + sheet.identity.result_id.slice(0, 8) +
    " · fingerprint " + sheet.identity.result_fingerprint.slice(0, 12)));
  head.append(make("p", "Issuer " + sheet.issuer_lab + (sheet.operator ? " / " + sheet.operator : "") +
    " → recipient " + (sheet.recipient_lab || "not specified") + " · grant " + (sheet.grant_reference || "auto")));
  if (consistency) {
    head.append(make("p", consistency.matches_shipped_summary
      ? "✓ Checksums, pixel hashes and fresh recomputation all match the sheet."
      : "⚠ Recomputation differs from the shipped summary: " + (consistency.differing_sections || []).join(","),
      consistency.matches_shipped_summary ? "ho-ok-text" : "ho-warn-text"));
  }
  view.append(head);

  view.append(make("h5", "Carried registration and original coordinates · 沿用原单对位与原图坐标"));
  const align = sheet.alignment;
  view.append(make("p", align.model + " · marker pairs " + (align.markers || []).length +
    " · RMS " + (align.rms_px === null || align.rms_px === undefined ? "n/a (stated shift)" : align.rms_px + " px") +
    " · source review " + align.review_status + (align.reviewer ? " by " + align.reviewer : "")));
  const matrixTable = hoTable(["x→x′", "y→x′", "t x", "x→y′", "y→y′", "t y"],
    align.matrix.map(row => row.map(v => Number(v).toFixed(3))));
  matrixTable.classList.add("ho-matrix");
  view.append(matrixTable);
  view.append(make("p", align.qualification || sheet.coordinate_convention, "ho-qualification"));

  view.append(make("h5", "Authorized regions · 每照一块授权原像区域"));
  view.append(hoTable(["Role", "Photo", "Original size", "Authorized rect [l,t,r,b] (original px)", "Grant"],
    sheet.authorizations.map(a => [
      a.role, a.name, a.original_width + "×" + a.original_height,
      "[" + a.region.join(",") + "] → crop " + a.crop_width + "×" + a.crop_height,
      a.grant_id + (a.granted_by ? " · " + a.granted_by : ""),
    ])));

  view.append(make("h5", "Actually recomputable scope and edge records · 实际可复算范围与边缘分别记"));
  view.append(handoverScopeTable(sheet.scope));

  view.append(make("h5", "Operations the recipient can actually perform · 包里可分辨的实际操作"));
  view.append(handoverCapabilityList(sheet.capabilities));

  const limits = make("details", undefined, "data-block");
  limits.append(make("summary", "Review qualification and limits · 复核资格与边界声明"));
  const list = make("ul", "ho-statements");
  for (const statement of sheet.review_qualification.statements) list.append(make("li", statement));
  limits.append(list);
  view.append(limits);
  return view;
}

function renderHandoverPlan(sheet) {
  const output = element("handover-plan-output");
  output.replaceChildren(buildHandoverSheetView(sheet, null));
}

function renderHandoverInspection(data) {
  const output = element("handover-inspection");
  output.replaceChildren(buildHandoverSheetView(data.sheet, data.consistency));
}

async function handoverAction(url, fields) {
  const form = new FormData();
  form.append("bundle", state.handover.file);
  for (const [key, value] of Object.entries(fields || {})) {
    if (value !== undefined && value !== null) form.append(key, value);
  }
  const response = await fetch(url, { method: "POST", body: form });
  if (!response.ok) {
    let message = "The handover action did not complete.";
    try { message = (await response.json()).error || message; } catch {}
    throw new Error(message);
  }
  return response;
}

function renderAdoptResult(data) {
  const output = element("handover-recompute-output");
  output.replaceChildren();
  const box = make("div", undefined, "ho-result-box");
  box.append(make("h4", "Local colour difference recomputation · 有证局部色差复算"));
  box.append(make("p", "Adopted carried alignment from source result " +
    data.alignment_adopted.source_result_id.slice(0, 8) + " (original review: " +
    data.alignment_adopted.original_review_status + "). " + data.row_count +
    " readings are keyed by original pixel coordinates."));
  metrics(box, data.statistics);
  const changes = make("details", undefined, "data-block");
  changes.append(make("summary", "Channel median shifts · " + data.changes.length + " channels"));
  changes.append(hoTable(["Cue", "Median Δ Lab", "P90 |Δ|"],
    data.changes.map(c => [c.cue, c.median, c.p90_absolute])));
  box.append(changes);
  const sample = make("details", undefined, "data-block");
  sample.append(make("summary", "First " + data.sample_rows.length + " readings · original x,y and ΔLab"));
  sample.append(hoTable(["x_orig", "y_orig", "local x", "local y", "ΔL*", "Δa*", "Δb*", "ΔE"],
    data.sample_rows.map(row => row.map(v => v === null ? "" : v))));
  box.append(sample);
  box.append(make("p", data.consistency.matches_shipped_summary
    ? "✓ Reproduction matches the sender's shipped summary."
    : "⚠ Summary mismatch: " + (data.consistency.differing_sections || []).join(","),
    data.consistency.matches_shipped_summary ? "ho-ok-text" : "ho-warn-text"));
  output.append(box);
}

function renderAlignmentResult(data) {
  const output = element("handover-align-output");
  output.replaceChildren();
  const box = make("div", undefined, "ho-result-box");
  box.append(make("h4", "Independent alignment check · 独立对位核对"));
  if (!data.available) {
    box.append(make("p", "Blocked — " + data.reason + " [" + data.reason_code + "]", "ho-warn-text"));
    if (data.missing_markers && data.missing_markers.length) {
      box.append(hoTable(["Marker", "Reference [x,y]", "Second [x,y]", "Missing cause"],
        data.missing_markers.map(m => [m.index + 1, m.reference.join(","), m.second.join(","),
          (m.reasons || []).join("; ")])));
    }
    box.append(make("p", data.guidance || ""));
    box.append(make("p", "The receipt action records this state; the package must not be read as an independent review of the alignment.", "ho-ok-text"));
  } else {
    box.append(make("p", (data.agrees_with_carried ? "✓ " : "⚠ ") + data.conclusion,
      data.agrees_with_carried ? "ho-ok-text" : "ho-warn-text"));
    metrics(box, { rms_px: data.rms_px, inliers: data.inliers,
      translation_delta_px: data.translation_delta_px, tolerance_px: data.tolerance_px });
  }
  output.append(box);
}

function renderReceipt(receipt) {
  const output = element("handover-receipt-output");
  output.replaceChildren();
  const box = make("div", undefined, "ho-result-box ho-receipt");
  box.append(make("h4", "收件回执 / Handover receipt " + receipt.receipt_id.slice(0, 8)));
  box.append(hoTable(["Field", "Value"], [
    ["Recorded at", receipt.issued_at],
    ["Package SHA-256", receipt.package_sha256],
    ["Handover sheet", receipt.sheet_id],
    ["Original result", receipt.identity.result_id + " (" + receipt.identity.operation + ")"],
    ["Recipient", receipt.recipient_lab + (receipt.operator ? " / " + receipt.operator : "")],
    ["Members checksumed", receipt.integrity.checked_members],
    ["Single sheet", String(receipt.integrity.single_sheet)],
    ["Pixel audit", receipt.integrity.pixel_audit ? "passed" : "failed"],
    ["Summary consistency", receipt.integrity.consistency_matches ? "matches" : "differ"],
  ]));
  box.append(make("p", receipt.statement, "ho-receipt-statement"));
  box.append(make("p", receipt.next_step));
  output.append(box);
}

on("handover-result", "change", ev => { if (ev.target.value) loadHandoverSuggest(ev.target.value).catch(err); });
click("handover-analyze", async () => {
  const body = collectHandoverBody();
  state.handover.resultId = element("handover-result").value;
  notice("Analyzing authorized scope and edge limits…");
  const data = await fetchJSON("/api/results/" + state.handover.resultId + "/handover/plan", json(body));
  state.handover.sheet = data.sheet;
  renderHandoverPlan(data.sheet);
  notice("Scope analyzed: " + data.sheet.scope.recomputable_pixels +
    " recomputable px · " + data.sheet.scope.blocked_authorization_scope_pixels +
    " authorization-edge · " + data.sheet.scope.blocked_source_not_captured_pixels + " not-captured.");
});
click("handover-build", async () => {
  const body = collectHandoverBody();
  const id = element("handover-result").value;
  notice("Building authorized handover ZIP…");
  const response = await fetch("/api/results/" + id + "/handover/build", json(body));
  if (!response.ok) throw new Error((await response.json()).error || "The handover package could not be built.");
  await saveDownload(response, "snowsection-authorized-handover.zip");
  notice("Authorized handover ZIP downloaded — it contains only the declared authorized pixels.");
});
submit("handover-check-form", async () => {
  const form = element("handover-check-form");
  const file = form.elements.bundle.files[0];
  if (!file) throw new Error("Choose a handover ZIP.");
  state.handover.file = file;
  const data = await fetchJSON("/api/handover/inspect", { method: "POST", body: new FormData(form) });
  state.handover.inspection = data;
  renderHandoverInspection(data);
  element("handover-actions").hidden = false;
  element("handover-preview-img").hidden = true;
  element("handover-recompute-output").replaceChildren();
  element("handover-align-output").replaceChildren();
  element("handover-receipt-output").replaceChildren();
  notice("Handover sheet verified: " + data.sheet.sheet_id.slice(0, 8) + " — review the feasible operations below.");
});
click("handover-adopt", async () => {
  const response = await handoverAction("/api/handover/recompute", { mode: "adopt" });
  renderAdoptResult(await response.json());
  notice("Local colour differences recomputed from the authorized crops.");
});
click("handover-csv", async () => {
  const response = await handoverAction("/api/handover/recompute", { mode: "adopt", format: "csv" });
  await saveDownload(response, "handover-local-colour-readings.csv");
  notice("Readings CSV downloaded with original coordinates.");
});
click("handover-independent", async () => {
  const response = await handoverAction("/api/handover/recompute", { mode: "independent" });
  const data = await response.json();
  renderAlignmentResult(data);
  if (!data.available) notice("Independent alignment unavailable: " + (data.reason_code || "evidence missing"), true);
  else notice(data.agrees_with_carried ? "Independent alignment agrees with the carried matrix." : "Independent alignment disagrees.", !data.agrees_with_carried);
});
click("handover-preview", async () => {
  const response = await handoverAction("/api/handover/preview");
  const blob = await response.blob();
  const image = element("handover-preview-img");
  if (image.dataset.blob) URL.revokeObjectURL(image.dataset.blob);
  image.dataset.blob = URL.createObjectURL(blob);
  image.src = image.dataset.blob;
  image.hidden = false;
});
click("handover-sheet-pdf", async () => {
  const response = await handoverAction("/api/handover/sheet-pdf");
  await saveDownload(response, "handover-sheet.pdf");
});
click("handover-receipt", async () => {
  const lab = element("handover-receipt-lab").value.trim();
  if (!lab) throw new Error("Enter the receiving laboratory name before issuing a receipt.");
  const response = await handoverAction("/api/handover/receipt", {
    recipient_lab: lab, note: element("handover-receipt-note").value,
  });
  renderReceipt(await response.json());
  notice("Receipt issued for this session; download the PDF to keep with the package.");
});
click("handover-receipt-pdf", async () => {
  const lab = element("handover-receipt-lab").value.trim();
  if (!lab) throw new Error("Enter the receiving laboratory name before issuing a receipt.");
  const response = await handoverAction("/api/handover/receipt", {
    recipient_lab: lab, note: element("handover-receipt-note").value, format: "pdf",
  });
  await saveDownload(response, "handover-receipt.pdf");
});

