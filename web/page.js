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
  $("meaning").textContent = "";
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
  paint(reply.pixels);
  shade();

  const score = Math.max(...reply.scores), winner = reply.scores.indexOf(score), name = thing(info.classes[winner]);
  const sure = score >= UNSURE;
  $("name").textContent = sure ? capital(name) : `${capital(name)}?`;
  $("meaning").textContent = `${verdict(winner, name)} ${sure ? `It is ${percent(score).replace(">", "over ")} sure.` : `It is only ${percent(score)} sure, and below 70% it’s right about half the time.`}`.trim();
  [...$("scores").querySelectorAll("div")].forEach((row, i) => {
    row.classList.toggle("top", i === winner);
    row.querySelector("dd").textContent = percent(reply.scores[i]);
    row.style.setProperty("--score", reply.scores[i]);
  });
  $("look").setAttribute("aria-busy", "false");
  $("look").dataset.answered = shot.number; // for the tests
}

/** For our own photos we know the right answer. */
function verdict(winner, name) {
  if (!shot.sample) return "";
  if (shot.sample.label < 0) return "There is no right answer here: the photo shows none of its ten things.";
  const real = thing(info.classes[shot.sample.label]);
  return shot.sample.label === winner ? `Right, it’s ${a(name)}.` : `Wrong, it’s ${a(real)}.`;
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

const light = (rgb) => rgb.map((v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4))
  .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);

/** The wall takes the photo's average color, a little stronger, and dark enough for white text (contrast 7.5 to 1). */
function paint(pixels) {
  const mean = [0, 1, 2].map((c) => pixels.reduce((sum, v, i) => (i % 3 === c ? sum + v : sum), 0) / 1024);
  const gray = (mean[0] + mean[1] + mean[2]) / 3;
  let color = mean.map((v) => Math.min(255, Math.max(0, gray + 1.6 * (v - gray))));
  while (light(color) > 0.09) color = color.map((v) => v * 0.96);
  const css = `rgb(${color.map(Math.round).join(" ")})`;
  $("wall").style.backgroundColor = css;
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
  shot = { number: mine, image, width: image.naturalWidth, height: image.naturalHeight, sample };
  // Zooming past the network's own 32 pixels would only blur
  $("zoom").max = keep(short() / 32, 1, 6);
  $("zoom").value = 1;
  $("zoom").disabled = short() <= 32;
  $("look").hidden = false;
  $("look").setAttribute("aria-busy", "true");
  document.querySelectorAll("#photos button").forEach((button, i) => button.setAttribute("aria-pressed", info.photos[i] === sample));
  $("credit").replaceChildren(...(sample ? ["Photo: ", el("a", { href: sample.link }, sample.title), ` by ${sample.author}, ${sample.license}`] : []));
  place();
}

async function own(file) {
  const address = URL.createObjectURL(file);
  try {
    await open(address, null);
    $("wall").scrollIntoView({ block: "start" });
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
  } catch {
    problem("The photo could not be loaded. Check your connection and try again.");
  }
}

// ---- start ------------------------------------------------------------------------------------------------------------

function fill() {
  const { classes, facts, photos } = info;
  $("scores").append(...classes.map((name) => el("div", {}, el("dt", {}, capital(thing(name))), el("dd"))));
  const none = photos.filter((photo) => photo.label < 0).length;
  $("game").textContent = `It gets ${facts.right} of the first ${facts.known} right. Can you find the ${facts.known - facts.right} it misses? The last ${none} show none of its ten things.`;
  $("photos").append(...photos.map((photo) => {
    const name = photo.label < 0 ? "Something else" : capital(thing(classes[photo.label]));
    return el("li", {}, el("button", { type: "button", "aria-pressed": "false", onclick: async () => {
      await ours(photo);
      $("wall").scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    } }, el("img", { src: `photos/small_${photo.file}`, alt: name, width: 240, height: 240, loading: "lazy", fetchpriority: "low" })));
  }));
  const whole = (share) => `${Math.round(share * 100)}%`;
  $("trust").textContent = `On 10,000 test pictures it got ${(facts.accuracy * 100).toFixed(1)}% right. When it gave its answer 70% or more, ${whole(facts.sure)} were right. Below that, only ${whole(facts.unsure)}.`;
  $("samples").hidden = $("about").hidden = false;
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
