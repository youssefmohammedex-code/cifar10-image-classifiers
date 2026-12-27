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
  busy: false, next: false, id: 0, loaded: false,
  async start() {
    this.worker = new Worker("worker.js", { type: "module" });
    this.worker.onmessage = ({ data }) => {
      this.busy = false;
      if (data.id === this.id && data.scores) show(data);
      else if (data.id === this.id && !answer) picture(data.pixels);
      if (this.next) this.ask();
    };
    this.worker.onerror = broken;
    try {
      const model = await (await early).arrayBuffer();
      this.worker.postMessage({ model, info }, [model]);
      this.loaded = true;
      if (shot) this.ask();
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

/** The 32 x 32 pixels, and the page's color with them. */
function picture(pixels) {
  const context = $("pixels").getContext("2d"), image = context.createImageData(32, 32);
  for (let i = 0; i < 1024; i++) image.data.set([pixels[i * 3], pixels[i * 3 + 1], pixels[i * 3 + 2], 255], i * 4);
  context.putImageData(image, 0, 0);
  tint(pixels);
}

function show(reply) {
  answer = reply;
  picture(reply.pixels);
  shade();

  const score = Math.max(...reply.scores), winner = reply.scores.indexOf(score), name = thing(info.classes[winner]);
  const sure = score >= UNSURE;
  $("name").textContent = sure ? `${capital(a(name))}.` : `Maybe ${a(name)}?`;
  const judged = verdict(winner, reply.scores), warning = /^(Wrong|No)/.test(judged) ? "." : ", and below 70% it’s right about half the time.";
  $("meaning").textContent = `${judged} ${sure ? `It is ${percent(score).replace(">", "over ")} sure.` : `It is only ${percent(score)} sure${warning}`}`.trim();
  piles.show(reply, winner, !shot.answered);
  shot.answered = true;
  if (shot.sample && !shot.sample.said) note(shot.sample, winner, reply.scores);
  $("look").dataset.answered = shot.number; // for the tests
  shot.told();
}

/** For our own photos we know the right answer. */
function verdict(winner, scores) {
  if (!shot.sample) return "";
  if (shot.sample.label < 0) return "No answer can be right here: the photo shows none of its ten things.";
  return shot.sample.label === winner ? "That’s right." : `Wrong, it’s ${a(thing(info.classes[shot.sample.label]))}, which got ${percent(scores[shot.sample.label])}.`;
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
  canvases: [], shares: null, target: null, sets: [], frame: 0, waiting: false, timer: 0,
  show({ pixels, scores }, winner, fly) {
    // Dealt color by color, always to the pile that is furthest behind, so every pile gets the photo's colors in layers
    const all = layers(Array.from({ length: 1024 }, (_, i) => ({ from: i, rgb: [pixels[i * 3], pixels[i * 3 + 1], pixels[i * 3 + 2]] })));
    this.sets = scores.map(() => []);
    all.forEach(({ from, rgb }, i) => {
      const behind = scores.map((score, k) => score * (i + 1) - this.sets[k].length);
      this.sets[behind.indexOf(Math.max(...behind))].push({ from, color: `rgb(${rgb.join(" ")})` });
    });
    this.target = this.sets.map((set) => set.length);
    this.shares ??= scores.map(() => 0);
    [...$("scores").children].forEach((row, k) => {
      row.classList.toggle("top-score", k === winner);
      row.querySelector("dd").textContent = percent(scores[k]);
    });
    this.land();
    this.waiting = (this.waiting || fly) && !still();
    if (!this.waiting) { this.step(); return; }
    this.shares = scores.map(() => 0);
    this.draw();
    this.soon();
  },
  /** Fly as soon as the page stands still with the piles in sight. On a phone they may be further down. */
  soon() {
    clearTimeout(this.timer);
    const before = scrollY;
    this.timer = setTimeout(() => {
      const { top, bottom, height } = $("scores").getBoundingClientRect();
      if (!this.waiting) return;
      if (scrollY !== before) this.soon();
      else if (Math.min(bottom, innerHeight) - Math.max(top, 0) >= height / 4) this.fly();
    }, 120);
  },
  /** Each pile grows or shrinks toward its new size. */
  step() {
    this.shares = this.shares.map((now, k) => (still() || Math.abs(this.target[k] - now) < 2 ? this.target[k] : now + (this.target[k] - now) * 0.22));
    this.draw();
    if (this.shares.some((now, k) => now !== this.target[k])) this.frame = requestAnimationFrame(() => this.step());
  },
  /** Stop whatever is moving. */
  land() {
    cancelAnimationFrame(this.frame);
    $("flight").width = 0;
    $("flight").style.visibility = "hidden";
  },
  /** Every pixel leaves its place in the picture and lands in its pile, the bottom rows first. */
  fly() {
    const ratio = Math.min(2, devicePixelRatio || 1), canvas = $("flight"), box = canvas.getBoundingClientRect();
    const start = $("pixels").getBoundingClientRect(), cell = start.width / 32;
    this.waiting = false;
    this.shares = this.target.map(() => 0);
    this.draw();
    canvas.style.visibility = "visible";
    canvas.width = Math.round(box.width * ratio);
    canvas.height = Math.round(box.height * ratio);
    const context = canvas.getContext("2d");
    const moves = this.sets.flatMap((set, k) => {
      const pile = this.canvases[k].getBoundingClientRect(), place = slots(this.canvases[k]), shrunk = pile.width / this.canvases[k].width;
      return set.map(({ from, color }, i) => {
        const [x, y, w, h] = place(i);
        return { color, wait: (31 - Math.floor(from / 32)) * 14 + (from * 37 % 100) * 1.6,
          a: [start.left - box.left + from % 32 * cell, start.top - box.top + Math.floor(from / 32) * cell, cell, cell],
          b: [pile.left - box.left + x * shrunk, pile.top - box.top + y * shrunk, w * shrunk, h * shrunk] };
      });
    });
    let began = 0;
    const pace = $("tour").hidden ? 1 : 1.5; // slower when one photo follows the other
    const move = (now) => {
      began ||= now;
      context.clearRect(0, 0, canvas.width, canvas.height);
      let flying = false;
      for (const { color, wait, a, b } of moves) {
        const t = keep(((now - began) / pace - wait) / 520, 0, 1), eased = t < 0.5 ? 2 * t * t : 1 - 2 * (1 - t) ** 2;
        if (t < 1) flying = true;
        if (!t) continue;
        const [x, y, w, h] = a.map((v, i) => (v + (b[i] - v) * eased) * ratio);
        context.fillStyle = color;
        context.fillRect(x, y, Math.max(1, w), Math.max(1, h));
      }
      if (flying) { this.frame = requestAnimationFrame(move); return; }
      this.shares = [...this.target];
      this.draw();
      this.land();
    };
    this.frame = requestAnimationFrame(move);
  },
  draw() {
    this.canvases.forEach((canvas, k) => {
      const place = slots(canvas), context = canvas.getContext("2d"), set = this.sets[k], count = Math.round(this.shares[k]);
      context.clearRect(0, 0, canvas.width, canvas.height);
      for (let i = 0; i < count; i++) {
        context.fillStyle = set.length ? set[Math.floor(i * set.length / count)].color : "#777";
        context.fillRect(...place(i));
      }
    });
  },
};

const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Where the i-th square of a pile goes. As square as possible, while all 1,024 exactly fill the space. */
function slots(canvas) {
  const ratio = devicePixelRatio || 1;
  const wide = Math.max(1, Math.round(canvas.clientWidth * ratio)), high = Math.max(1, Math.round(canvas.clientHeight * ratio));
  if (canvas.width !== wide || canvas.height !== high) Object.assign(canvas, { width: wide, height: high });
  const lying = wide > high * 2, base = lying ? high : wide, tall = lying ? wide : high;
  const across = Math.max(1, Math.round(Math.sqrt(1024 * base / tall))), rows = Math.ceil(1024 / across), gap = base / across >= 7 ? 1 : 0;
  const side = (n) => Math.round(n * base / across), up = (n) => Math.round(n * tall / rows);
  return (i) => {
    const x = i % across, y = Math.floor(i / across), w = side(x + 1) - side(x) - gap, h = up(y + 1) - up(y) - gap;
    return lying ? [up(y), side(x), h, w] : [side(x), high - up(y + 1) + gap, w, h];
  };
}

/** Sort pixels into the layers of a pile: dark, gray, then the colors around the wheel. Every other layer runs from
    light to dark, so that neighbors meet at a similar brightness. Colors with only a few pixels join the grays. */
function layers(all) {
  const groups = new Map();
  for (const pixel of all) {
    const kind = layer(pixel.rgb);
    if (!groups.has(kind)) groups.set(kind, []);
    groups.get(kind).push(pixel);
  }
  for (const [kind, group] of groups) {
    if (kind > 1 && group.length < 40) {
      groups.delete(kind);
      groups.set(1, [...(groups.get(1) ?? []), ...group]);
    }
  }
  return [...groups].sort((one, two) => one[0] - two[0]).flatMap(([, group], n) =>
    group.sort((one, two) => (light(one.rgb) - light(two.rgb)) * (n % 2 ? -1 : 1)));
}

/** 0 for dark, 1 for gray, 2 and up for a color from red to purple. */
function layer([r, g, b]) {
  const most = Math.max(r, g, b), spread = most - Math.min(r, g, b);
  if (most < 50) return 0;
  if (spread < 0.18 * most) return 1;
  const hue = (most === r ? (g - b) / spread + 6 : most === g ? (b - r) / spread + 2 : (r - g) / spread + 4) % 6;
  return 2 + Math.floor((hue + 0.25) % 6);
}

const linear = (rgb) => Array.from(rgb, (v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4));
const light = (rgb) => { const [r, g, b] = linear(rgb); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };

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
  $("hint").textContent = across || down ? "Drag to move it" : short() > 32 ? "Zoom in to move it" : "";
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
  const look = () => { if (!$("tour").hidden) tour.pause(); }; // whoever takes hold of a photo wants to stay with it
  frame.addEventListener("pointerdown", (event) => {
    if (event.button) return;
    look();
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
    if (act) { event.preventDefault(); look(); act(); }
  });
  $("zoom").addEventListener("input", (event) => { look(); zoomTo(Number(event.target.value)); });
  $("counted").addEventListener("change", () => { look(); shade(); });
  $("all").addEventListener("click", () => tour.start());
  $("pause").addEventListener("click", () => tour.pause(!tour.paused));
  $("next").addEventListener("click", () => { tour.skip = true; });
  $("stop").addEventListener("click", () => { latest++; tour.end(false); }); // a photo still on its way stays away
  new ResizeObserver(() => {
    if (!piles.target) return;
    piles.land();
    piles.waiting = false;
    piles.shares = [...piles.target];
    piles.draw();
  }).observe($("scores"));
  new IntersectionObserver(() => piles.soon(), { threshold: [0.25, 0.3, 0.5, 1] }).observe($("scores"));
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

/** Write what it said under one of our photos, with a bar for the right thing's share, and count the mistakes found. */
function note(sample, winner, scores) {
  sample.said = sample.label < 0 ? "none" : sample.label === winner ? "right" : "wrong";
  const caption = $("photos").children[info.photos.indexOf(sample)].querySelector("span");
  const score = (k) => `${capital(thing(info.classes[k]))} ${percent(scores[k])}`, bar = el("i");
  bar.style.setProperty("--right", `${100 * (scores[sample.label] ?? 0)}%`);
  bar.style.setProperty("--said", `${100 * (scores[sample.label] ?? 0) + (sample.said === "wrong" ? 100 * scores[winner] : 0)}%`);
  caption.replaceChildren(bar, score(winner) + { none: ", none fit", right: "", wrong: ", wrong" }[sample.said]);
  if (sample.said === "wrong") caption.append(el("small", {}, score(sample.label)));
  caption.className = sample.said;
  $("bars").textContent = "The dark part of each bar is how sure it was of the right thing.";
  const { known, right } = info.facts, missed = known - right, found = info.photos.filter((photo) => photo.said === "wrong");
  sample.watched = tour.photo === sample;
  const watched = found.some((photo) => photo.watched), all = found.length === missed; // who only watched has found nothing
  $("found").textContent = !all ? `${watched ? "Seen" : "Found"} ${found.length} of ${missed}.` : watched ? `All ${missed} are marked “wrong”.` : `You found all ${missed}.`;
  if (all && watched) $("game").textContent = `It gets ${missed} of these wrong.`;
  const left = info.photos.filter((photo) => !photo.said).length;
  $("all").hidden = !left;
  $("all").textContent = left > 1 ? `Watch it try the other ${left}` : "Watch it try the last one";
}

/** Go through the photos not tried yet, slowly enough to follow. Choosing another photo ends it. */
const tour = {
  run: 0, paused: false, skip: false, photo: null,
  async start() {
    const run = ++this.run, photos = info.photos.filter((photo) => !photo.said);
    let mine = () => this.run === run;
    this.show(true);
    this.pause(false);
    $("pause").focus({ preventScroll: true });
    for (const [i, photo] of photos.entries()) {
      const number = latest + 1;
      mine = () => this.run === run && latest === number;
      this.skip = false;
      this.photo = photo;
      $("where").replaceChildren(el("span", {}, "Photo "), `${i + 1} of ${photos.length}`);
      if (!await ours(photo) || !mine()) break;
      if (!i) $("top").scrollIntoView({ block: "start", behavior: still() ? "auto" : "smooth" }); // not earlier: a new photo stops the scrolling
      if (photos[i + 1]) new Image().src = `photos/${photos[i + 1].file}`; // so that the next one doesn't keep you waiting
      await shot.heard;
      await this.wait(5000, mine, () => !piles.waiting && !$("flight").width);
      await this.wait(photo.said === "right" ? 1800 : 3500, mine); // a mistake has more to read
      if (!mine()) break;
    }
    if (this.run === run) this.end(mine() && photos.every((photo) => photo.said));
  },
  /** The clock stands still while it is paused or the tab is in the background. */
  async wait(time, mine, done = () => false) {
    while (time > 0 && mine() && !this.skip && !done()) {
      await new Promise((next) => setTimeout(next, 100));
      if (!this.paused && !document.hidden) time -= 100;
    }
  },
  pause(paused = true) {
    this.paused = paused;
    $("pause").textContent = paused ? "Go on" : "Pause";
    // A screen reader would read out every photo
    document.querySelector(".reply").setAttribute("aria-live", paused || $("tour").hidden ? "polite" : "off");
  },
  show(on) {
    $("tour").hidden = !on;
    $("pick").hidden = on;
    $("top").classList.toggle("touring", on);
  },
  end(finished) {
    const focused = $("tour").contains(document.activeElement);
    this.run++;
    this.photo = null;
    this.show(false);
    this.pause(false);
    if (finished) $("samples").scrollIntoView({ block: "start", behavior: still() ? "auto" : "smooth" });
    if (focused) $(finished ? "game" : "file").focus({ preventScroll: true });
  },
};

// ---- start ------------------------------------------------------------------------------------------------------------

function fill() {
  const { classes, facts, photos } = info;
  piles.canvases = classes.map(() => el("canvas", { "aria-hidden": "true" }));
  $("scores").append(...classes.map((name, k) => el("div", {}, piles.canvases[k], el("dt", {}, capital(thing(name))), el("dd"))));
  const none = photos.filter((photo) => photo.label < 0).length;
  $("all").textContent = `Watch it try all ${photos.length}`;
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
