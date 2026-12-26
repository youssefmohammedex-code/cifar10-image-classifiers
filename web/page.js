// The demo page: takes a photo, lets the visitor move the square, and shows what the network (worker.js) says.

const $ = (id) => document.getElementById(id);
const SAY = { automobile: "car" };
const LARGEST = 1600; // pixels per side handed to the network; larger squares are shrunk by the browser first
const UNSURE = 0.7;   // below this score it was right only about half the time (docs/cnn_errors.json)

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else node.setAttribute(name, value);
  }
  node.append(...children);
  return node;
}

const thing = (name) => SAY[name] ?? name;
const capital = (word) => word[0].toUpperCase() + word.slice(1);
const a = (word) => (word === "deer" ? "a deer" : /^[aeiou]/.test(word) ? `an ${word}` : `a ${word}`);
/** 0.9996 is not 100%, and 0.004 is not 0%. */
const percent = (score) => (score > 0.99 ? ">99%" : score < 0.01 ? "<1%" : `${Math.round(score * 100)}%`);

/** Download a file, with a second try for a connection that drops. */
async function get(file) {
  for (let left = 1; ; left--) {
    try {
      const reply = await fetch(file);
      if (!reply.ok) throw new Error(`${file}: ${reply.status}`);
      return reply;
    } catch (error) {
      if (!left) throw error;
      await new Promise((wait) => setTimeout(wait, 1000));
    }
  }
}

const early = get("model.bin"); // the largest file, so it starts first
early.catch(() => {});       // network.start() deals with it

let info;
let shot = null;    // what is shown: { image, width, height, side, left, top, sample }
let answer = null;  // the network's last reply about it

// ---- the network ------------------------------------------------------------------------------------------------

const network = {
  busy: true, next: false, id: 0, // busy until the model is there
  async start() {
    this.worker = new Worker("worker.js", { type: "module" });
    this.worker.onmessage = ({ data }) => {
      this.busy = false;
      if (data.id === this.id) show(data);
      if (this.next) this.ask();
    };
    this.worker.onerror = broken;
    try {
      const model = await (await early).arrayBuffer();
      this.worker.postMessage({ model, info }, [model]);
      this.busy = false;
      if (this.next) this.ask();
    } catch (error) {
      console.error(error);
      broken();
    }
  },
  /** While it is busy only the newest square waits, so a dragged photo never falls behind. */
  ask() {
    this.id++;
    if (this.busy) { this.next = true; return; }
    this.next = false;
    this.busy = true;
    const side = Math.min(shot.side, LARGEST);
    const square = cut(side).getImageData(0, 0, side, side).data.buffer;
    this.worker.postMessage({ id: this.id, photo: square, side }, [square]);
  },
};

/** The chosen square of the photo on a canvas. Clear parts of a picture become white. */
const scratch = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
function cut(side, context = scratch) {
  if (context === scratch) context.canvas.width = context.canvas.height = side;
  context.imageSmoothingQuality = "high";
  context.fillStyle = "#fff";
  context.fillRect(0, 0, side, side);
  context.drawImage(shot.image, shot.left, shot.top, shot.side, shot.side, 0, 0, side, side);
  return context;
}

function broken() {
  problem("The network could not be loaded. Reload the page to try again.");
  if (!answer) $("meaning").textContent = "";
}
function problem(text) {
  $("problem").textContent = text;
}

// ---- showing an answer ------------------------------------------------------------------------------------------

function show(reply) {
  answer = reply;
  const picture = $("pixels").getContext("2d"), image = picture.createImageData(32, 32);
  for (let i = 0; i < 1024; i++) image.data.set([reply.pixels[i * 3], reply.pixels[i * 3 + 1], reply.pixels[i * 3 + 2], 255], i * 4);
  picture.putImageData(image, 0, 0);
  tint(reply.pixels);
  shade();

  const score = Math.max(...reply.scores), winner = reply.scores.indexOf(score), name = thing(info.classes[winner]);
  const sure = score >= UNSURE;
  $("name").textContent = sure ? `${capital(a(name))}.` : `Maybe ${a(name)}?`;
  $("meaning").textContent = `${verdict(winner)} ${sure ? `It is ${percent(score).replace(">", "over ")} sure.` : `It is only ${percent(score)} sure, and below 70% it’s right about half the time.`}`.trim();
  piles.show(reply, winner);
  if (shot.sample && !shot.sample.said) note(shot.sample, winner, name);
  $("look").dataset.answered = shot.number; // for the tests
  shot.told();
}

/** For our own photos we know the right answer. */
function verdict(winner) {
  if (!shot.sample) return "";
  if (shot.sample.label < 0) return "No answer can be right here: the photo shows none of its ten things.";
  return shot.sample.label === winner ? "That’s right." : `Wrong, it’s ${a(thing(info.classes[shot.sample.label]))}.`;
}

/** Darken the 16 areas that said little for the answer. */
function shade() {
  $("areas").hidden = !$("counted").checked;
  if (!answer) return;
  const most = Math.max(...answer.areas), context = $("areas").getContext("2d");
  context.clearRect(0, 0, 4, 4);
  answer.areas.forEach((part, i) => {
    context.fillStyle = `rgb(0 0 0 / ${0.82 * (1 - Math.max(0, part) / Math.max(most, 1e-6))})`;
    context.fillRect(i % 4, Math.floor(i / 4), 1, 1);
  });
}

/** The photo's pixels in ten piles, as many in each as its share of the score. */
const piles = {
  canvases: [], shares: null, target: null, sets: [], frame: 0,
  show({ pixels, scores }, winner) {
    // Dealt color by color, always to the pile that is furthest behind, so every pile gets the photo's colors in layers
    const colors = Array.from({ length: 1024 }, (_, i) => [pixels[i * 3], pixels[i * 3 + 1], pixels[i * 3 + 2]]);
    const order = new Map(colors.map((color) => [color, layer(color) + light(color)]));
    colors.sort((one, two) => order.get(one) - order.get(two));
    this.sets = scores.map(() => []);
    colors.forEach((color, i) => {
      const behind = scores.map((score, k) => score * (i + 1) - this.sets[k].length);
      this.sets[behind.indexOf(Math.max(...behind))].push(`rgb(${color.join(" ")})`);
    });
    this.target = scores.map((_, k) => this.sets[k].length);
    this.shares ??= scores.map(() => 0);
    [...$("scores").children].forEach((row, k) => {
      row.classList.toggle("top-score", k === winner);
      row.querySelector("dd").textContent = percent(scores[k]);
    });
    cancelAnimationFrame(this.frame);
    this.step();
  },
  /** Each pile grows or shrinks toward its new size. */
  step() {
    if (!this.target) return;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.shares = this.shares.map((now, k) => (still || Math.abs(this.target[k] - now) < 2 ? this.target[k] : now + (this.target[k] - now) * 0.22));
    this.draw();
    if (this.shares.some((now, k) => now !== this.target[k])) this.frame = requestAnimationFrame(() => this.step());
  },
  draw() {
    const ratio = devicePixelRatio || 1;
    this.canvases.forEach((canvas, k) => {
      const wide = Math.round(canvas.clientWidth * ratio), high = Math.round(canvas.clientHeight * ratio), lying = wide > high * 2;
      if (!wide || !high) return;
      if (canvas.width !== wide || canvas.height !== high) Object.assign(canvas, { width: wide, height: high });
      // As square as possible, while all 1,024 exactly fill the space
      const base = lying ? high : wide, tall = lying ? wide : high;
      const across = Math.max(1, Math.round(Math.sqrt(1024 * base / tall))), rows = Math.ceil(1024 / across);
      const side = (n) => Math.round(n * base / across), up = (n) => Math.round(n * tall / rows);
      const gap = base / across >= 7 ? 1 : 0, context = canvas.getContext("2d");
      const count = Math.round(this.shares[k]), set = this.sets[k].length ? this.sets[k] : ["#777"];
      context.clearRect(0, 0, wide, high);
      for (let i = 0; i < count; i++) {
        const x = i % across, y = Math.floor(i / across);
        const w = side(x + 1) - side(x) - gap, h = up(y + 1) - up(y) - gap;
        context.fillStyle = set[Math.floor(i * set.length / count)];
        if (lying) context.fillRect(up(y), side(x), h, w); else context.fillRect(side(x), high - up(y + 1) + gap, w, h);
      }
    });
  },
};

const linear = (rgb) => Array.from(rgb, (v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4));
const light = (rgb) => { const [r, g, b] = linear(rgb); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };

/** Dark, then grays, then the colors around the wheel from red to purple: the layers of a pile. */
function layer([r, g, b]) {
  const most = Math.max(r, g, b), spread = most - Math.min(r, g, b);
  if (most < 50) return 0;
  if (spread < 0.18 * most) return 2;
  const hue = (most === r ? (g - b) / spread + 6 : most === g ? (b - r) / spread + 2 : (r - g) / spread + 4) % 6;
  return 4 + 2 * Math.floor(((hue + 0.25) % 6) * 2);
}

/** Color the page with a light tint of the photo's strongest color, always light enough for black text (OKLab). */
function tint(pixels) {
  let sumA = 0, sumB = 0, all = 0;
  for (let i = 0; i < 1024; i++) {
    const [r, g, b] = linear(pixels.slice(i * 3, i * 3 + 3));
    const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459084 * b);
    const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
    const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
    const across = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, down = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s;
    const strong = Math.hypot(across, down); // strong colors count more
    sumA += across * strong;
    sumB += down * strong;
    all += strong;
  }
  let x = sumA / (all || 1), y = sumB / (all || 1);
  const much = Math.hypot(x, y), keepTo = Math.min(1, 0.085 / (much || 1));
  x *= keepTo;
  y *= keepTo;
  const [l, m, s] = [0.885 + 0.3963377774 * x + 0.2158037573 * y, 0.885 - 0.1055613458 * x - 0.0638541728 * y, 0.885 - 0.0894841775 * x - 1.291485548 * y].map((v) => v ** 3);
  const rgb = [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s]
    .map((v) => Math.round(255 * keep(v <= 0.0031308 ? 12.92 * v : 1.055 * Math.max(0, v) ** (1 / 2.4) - 0.055, 0, 1)));
  const css = `rgb(${rgb.join(" ")})`;
  document.documentElement.style.setProperty("--tint", css);
  document.querySelector('meta[name="theme-color"]').content = css;
}

// ---- the square ---------------------------------------------------------------------------------------------------

const short = () => Math.min(shot.width, shot.height);
const keep = (value, least, most) => Math.min(Math.max(value, least), most);

/** Move and zoom the square, and ask again. Without arguments: the square in the middle, as in Python. */
function place({ zoom = 1, x = null, y = null } = {}) {
  shot.side = Math.max(1, Math.round(short() / zoom));
  const middle = (all) => Math.floor((all - shot.side) / 2);
  shot.left = Math.round(keep(x ?? middle(shot.width), 0, shot.width - shot.side));
  shot.top = Math.round(keep(y ?? middle(shot.height), 0, shot.height - shot.side));
  cut($("photo").width, $("photo").getContext("2d"));
  const across = shot.side < shot.width, down = shot.side < shot.height;
  $("hint").textContent = across || down ? "Drag the photo to move it" : short() > 32 ? "Zoom in to move it" : "";
  // On a phone, a swipe up or down scrolls the page unless the photo itself can move that way
  $("frame").style.touchAction = down ? "none" : "pan-y";
  network.ask();
}

function zoomTo(value) {
  const zoom = keep(value, 1, Number($("zoom").max)), side = Math.round(short() / zoom);
  $("zoom").value = zoom;
  place({ zoom, x: shot.left + (shot.side - side) / 2, y: shot.top + (shot.side - side) / 2 });
}
const move = (dx, dy) => place({ zoom: Number($("zoom").value), x: shot.left + dx, y: shot.top + dy });

function listen() {
  const frame = $("frame");
  let from = null;
  frame.addEventListener("pointerdown", (event) => {
    if (event.button) return;
    from = { x: event.clientX, y: event.clientY, left: shot.left, top: shot.top };
    frame.setPointerCapture(event.pointerId);
  });
  frame.addEventListener("pointermove", (event) => {
    if (!from) return;
    const each = shot.side / frame.clientWidth;
    place({ zoom: Number($("zoom").value), x: from.left - (event.clientX - from.x) * each, y: from.top - (event.clientY - from.y) * each });
  });
  for (const end of ["pointerup", "pointercancel"]) frame.addEventListener(end, () => { from = null; });
  frame.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const step = shot.side / 16, zoom = Number($("zoom").value);
    const act = { ArrowLeft: () => move(-step, 0), ArrowRight: () => move(step, 0), ArrowUp: () => move(0, -step), ArrowDown: () => move(0, step),
      "+": () => zoomTo(zoom + 0.25), "=": () => zoomTo(zoom + 0.25), "-": () => zoomTo(zoom - 0.25) }[event.key];
    if (act) { event.preventDefault(); act(); }
  });
  $("zoom").addEventListener("input", (event) => zoomTo(Number(event.target.value)));
  $("counted").addEventListener("change", shade);
  $("all").addEventListener("click", tryAll);
  new ResizeObserver(() => { if (piles.shares) piles.draw(); }).observe($("scores"));
  $("file").addEventListener("change", ({ target }) => { if (target.files[0]) own(target.files[0]); target.value = ""; });

  let inside = 0;
  const files = (event) => event.dataTransfer?.types.includes("Files");
  addEventListener("dragenter", (event) => { if (files(event)) { inside++; $("drop").hidden = false; } });
  addEventListener("dragleave", (event) => { if (files(event) && --inside <= 0) { inside = 0; $("drop").hidden = true; } });
  addEventListener("dragover", (event) => event.preventDefault());
  addEventListener("drop", (event) => {
    event.preventDefault();
    inside = 0;
    $("drop").hidden = true;
    const file = event.dataTransfer.files[0];
    if (file) own(file); else problem("That wasn’t a photo file. Save the picture first, then drop the file here.");
  });
  addEventListener("paste", (event) => { const file = event.clipboardData?.files[0]; if (file) own(file); });
}

// ---- photos ---------------------------------------------------------------------------------------------------------

let latest = 0;
/** Open a picture and show it, unless a newer one was chosen meanwhile. */
async function open(address, sample) {
  const mine = ++latest, image = new Image();
  image.src = address;
  await image.decode();
  if (mine !== latest) return;
  if (!image.naturalWidth || !image.naturalHeight) throw new Error("no size");
  problem("");
  answer = null;
  let told;
  const heard = new Promise((done) => { told = done; });
  shot?.told(); // whoever waits for the old photo can stop
  shot = { number: mine, heard, told, image, width: image.naturalWidth, height: image.naturalHeight, sample };
  // Zooming past the network's own 32 pixels would only blur
  $("zoom").max = keep(short() / 32, 1, 6);
  $("zoom").value = 1;
  $("zoom").disabled = short() <= 32;
  document.querySelectorAll("#photos button").forEach((button, i) => button.setAttribute("aria-pressed", info.photos[i] === sample));
  $("credit").replaceChildren(...(sample ? ["Photo: ", el("a", { href: sample.link }, sample.title), ` by ${sample.author}, ${sample.license}`] : []));
  place();
}

async function own(file) {
  const address = URL.createObjectURL(file);
  try {
    await open(address, null);
    $("top").scrollIntoView({ block: "start" });
  } catch {
    problem(`Your browser can’t open ${file.name || "this file"} as a photo. Try a JPEG or PNG${/hei[cf]$/i.test(file.name) ? ": iPhone HEIC photos only open in Safari" : ""}.`);
    $("problem").scrollIntoView({ block: "center" });
  } finally {
    URL.revokeObjectURL(address);
  }
}

async function ours(sample) {
  try {
    await open(`photos/${sample.file}`, sample);
    return true;
  } catch {
    problem("The photo could not be loaded. Check your connection and try again.");
    return false;
  }
}

/** Write what it said under one of our photos, and count the mistakes found. */
function note(sample, winner, name) {
  sample.said = sample.label < 0 ? "none" : sample.label === winner ? "right" : "wrong";
  const caption = $("photos").children[info.photos.indexOf(sample)].querySelector("span");
  caption.textContent = capital(name) + { none: ", none fit", right: "", wrong: ", wrong" }[sample.said];
  caption.className = sample.said;
  const { known, right } = info.facts, missed = known - right, found = info.photos.filter((photo) => photo.said === "wrong").length;
  $("found").textContent = found === missed ? `You found all ${missed}.` : `Found ${found} of ${missed}.`;
  $("all").hidden = info.photos.every((photo) => photo.said);
}

/** Go through the photos not tried yet. Choosing another photo stops it. */
async function tryAll() {
  const reply = document.querySelector(".reply");
  reply.setAttribute("aria-live", "off"); // a screen reader would read out every photo
  for (const photo of info.photos.filter((one) => !one.said)) {
    const before = latest;
    if (!await ours(photo) || latest !== before + 1) break;
    await shot.heard;
    if (latest !== before + 1) break;
  }
  reply.setAttribute("aria-live", "polite");
}

// ---- start ------------------------------------------------------------------------------------------------------------

function fill() {
  const { classes, facts, photos } = info;
  piles.canvases = classes.map(() => el("canvas", { "aria-hidden": "true" }));
  $("scores").append(...classes.map((name, k) => el("div", {}, piles.canvases[k], el("dt", {}, capital(thing(name))), el("dd"))));
  const none = photos.filter((photo) => photo.label < 0).length;
  $("game").textContent = `It gets ${facts.known - facts.right} of these wrong. Can you find them?`;
  $("extra").textContent = `The last ${none} don’t count: they show none of its ten things.`;
  $("photos").append(...photos.map((photo) => {
    const name = photo.label < 0 ? "something else" : a(thing(classes[photo.label]));
    return el("li", {}, el("button", { type: "button", "aria-pressed": "false", onclick: async () => {
      await ours(photo);
      $("top").scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    } }, el("img", { src: `photos/small_${photo.file}`, alt: `Photo of ${name}`, width: 240, height: 240, loading: "lazy", fetchpriority: "low" }), el("span")));
  }));
  for (const [id, share, when] of [["sure", facts.sure, "it is at least 70% sure"], ["unsure", facts.unsure, "it is less sure than that"]]) {
    const right = Math.round(share * 100);
    $(id).append(...Array.from({ length: 100 }, (_, i) => el("i", i < right ? { class: "right" } : {})));
    $(`${id}-text`).append(el("strong", {}, `${right} of 100 right`), ` when ${when}`);
  }
  $("tested").textContent = `On 10,000 test pictures it got ${(facts.accuracy * 100).toFixed(1)}% right.`;
  $("samples").hidden = $("trust").hidden = false;
}

try {
  info = await (await get("info.json")).json();
  // The two photos without a right answer go last, as the text says
  info.photos.sort((one, two) => (one.label < 0) - (two.label < 0));
  network.start();
  fill();
  listen();
  if (!latest) await ours(info.photos.find((photo) => photo.file === "frog_02.jpg"));
} catch (error) {
  console.error(error);
  problem("The page could not be loaded completely. Reload it to try again.");
}
