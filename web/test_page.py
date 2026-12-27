"""Use the finished demo page like a visitor, in the engines of Chrome, Firefox and Safari, on a computer and on a phone.

    python web/build.py
    pip install pytest playwright && playwright install firefox webkit      # on Linux also chromium
    python -m pytest web

WebKit is Safari's engine, but not Safari itself: an iPhone can still behave differently.
"""
from __future__ import annotations

import base64
import contextlib
import functools
import io
import json
import re
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import predict  # noqa: E402
from src import preprocess as pp  # noqa: E402
from src.data import CLASSES  # noqa: E402

SITE, PHOTOS = ROOT / "site", sorted((ROOT / "custom_images").glob("*.jpg"))
VISITORS = {"chrome": ("chromium", None), "chrome-phone": ("chromium", "Pixel 7"), "firefox": ("firefox", None),
            "safari": ("webkit", None), "safari-phone": ("webkit", "iPhone SE")}
WAIT = 20_000


class Server(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}  # Windows may differ

    def log_message(self, *args) -> None:
        pass


class Listener(ThreadingHTTPServer):
    request_queue_size = 64  # browsers ask for many files at once


@pytest.fixture(scope="session")
def expected() -> dict[str, np.ndarray]:
    """What the Python code answers for our 24 photos."""
    return dict(zip([p.name for p in PHOTOS], predict.classify(PHOTOS, predict.load_model("cnn")), strict=True))


@pytest.fixture(scope="module")
def address():
    assert (SITE / "model.bin").exists(), "build the page first: python web/build.py"
    server = Listener(("127.0.0.1", 0), functools.partial(Server, directory=str(SITE)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/"
    server.shutdown()


@pytest.fixture(scope="module", params=VISITORS)
def context(request):
    engine, device = VISITORS[request.param]
    with sync_playwright() as p:
        edge = {"channel": "msedge"} if engine == "chromium" and sys.platform == "win32" else {}
        browser = getattr(p, engine).launch(**edge)
        yield browser.new_context(**(p.devices[device] if device else {}))
        browser.close()


@pytest.fixture
def page(context, address):
    page, errors = context.new_page(), []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
    page.goto(address)
    expect(page.locator("#name")).to_have_text("A frog.", timeout=WAIT)
    yield page
    page.close()
    assert not errors


def fits(page: Page) -> bool:
    return page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")


def give(page: Page, image: Image.Image, kind: str = "PNG", **options) -> None:
    """Choose a picture, as with the button, and wait for the answer."""
    data = io.BytesIO()
    image.save(data, kind, **options)
    with answered(page):
        page.set_input_files("#file", {"name": f"mine.{kind.lower()}", "mimeType": f"image/{kind.lower()}", "buffer": data.getvalue()})


@contextlib.contextmanager
def answered(page: Page):
    """Wait until the next photo has its answer."""
    before = page.get_attribute("#look", "data-answered")
    yield
    expect(page.locator("#look")).not_to_have_attribute("data-answered", before, timeout=WAIT)


def seen(page: Page) -> np.ndarray:
    """The 32 x 32 pixels on the page."""
    data = page.evaluate("[...document.getElementById('pixels').getContext('2d').getImageData(0, 0, 32, 32).data]")
    return np.array(data).reshape(32, 32, 4)[:, :, :3]


def test_the_javascript_is_the_same_network(page, expected):
    """Same pixels in: the same 32 x 32 to the last bit, and the same scores but for the 8-bit rounding."""
    for path in PHOTOS:
        with Image.open(path) as image:
            side = min(image.size)
            left, top = (image.width - side) // 2, (image.height - side) // 2
            square = image.convert("RGB").crop((left, top, left + side, top + side)).convert("RGBA")
        small, scores, areas = page.evaluate("""async ([bytes, side]) => {
            const { Network, shrink } = await import("./network.js");
            window.net ??= new Network(await (await fetch("model.bin")).arrayBuffer(), await (await fetch("info.json")).json());
            const small = shrink(Uint8ClampedArray.from(atob(bytes), (c) => c.charCodeAt(0)), side);
            const { scores, areas } = net.run(small);
            return [[...small], scores, areas];
        }""", [base64.b64encode(square.tobytes()).decode(), side])
        assert np.array_equal(np.array(small).reshape(32, 32, 3), pp.load_image(path)), path.name
        assert np.abs(np.array(scores) - expected[path.name]).max() < 0.03, path.name
        assert len(areas) == 16


def test_our_photos_get_the_answers_from_python(page, expected):
    assert fits(page)
    right = wrong = 0
    for path in PHOTOS:
        with answered(page):
            page.locator(f"#photos img[src$='small_{path.name}']").click()
        name = CLASSES[expected[path.name].argmax()].replace("automobile", "car")
        expect(page.locator("#credit a")).to_have_attribute("href", re.compile("^https://commons.wikimedia.org/"))
        expect(page.locator("#name")).to_have_text(re.compile(rf"^(A|Maybe a)n? {name}[.?]$"))
        expect(page.locator("#scores .top-score dt")).to_have_text(name.capitalize())
        meaning = page.inner_text("#meaning")
        right += meaning.startswith("That’s right.")
        wrong += meaning.startswith("Wrong, it’s a dog, which got ")
        assert page.locator("#photos [aria-pressed=true]").count() == 1
    facts = json.loads((SITE / "info.json").read_text(encoding="utf-8"))["facts"]
    assert (right, right + wrong) == (facts["right"], facts["known"]) == (19, 22)
    assert fits(page)


def test_a_visitors_photo(page):
    with answered(page):
        page.set_input_files("#file", str(ROOT / "custom_images" / "truck_01.jpg"))
    expect(page.locator("#credit")).to_be_empty()
    expect(page.locator("#name")).to_have_text("A truck.")
    expect(page.locator("#meaning")).to_have_text(re.compile("^It is (over )?\\d+% sure\\.$"))
    assert page.locator("#photos [aria-pressed=true]").count() == 0


def test_unusual_pictures(page):
    red, blue = (200, 30, 30), (30, 30, 200)
    halves = Image.new("RGB", (400, 400), red)
    halves.paste(blue, (0, 200, 400, 400))  # red above blue

    exif = Image.Exif()
    exif[0x0112] = 6  # a phone's note: turn this a quarter clockwise
    give(page, halves, "JPEG", exif=exif, quality=95)
    assert np.abs(seen(page)[16, 2] - blue).max() < 12 and np.abs(seen(page)[16, 29] - red).max() < 12
    give(page, Image.new("RGBA", (300, 200), (0, 0, 0, 0)))  # clear is white, not black
    assert (seen(page) == 255).all()
    give(page, Image.new("L", (300, 200), 128))
    assert (seen(page) == 128).all()
    give(page, Image.new("CMYK", (300, 200), (0, 0, 0, 0)), "JPEG")
    assert (seen(page) > 240).all()
    give(page, Image.new("RGB", (1, 1), red))
    assert (seen(page) == red).all()
    expect(page.locator("#zoom")).to_be_disabled()
    give(page, Image.new("RGB", (3000, 7), red))
    assert (seen(page) == red).all()
    give(page, halves.convert("P"), "GIF", save_all=True, append_images=[Image.new("P", (400, 400))])
    give(page, halves.resize((7000, 5000)), "JPEG")  # 35 megapixels
    assert np.abs(seen(page)[3, 16] - red).max() < 12 and np.abs(seen(page)[28, 16] - blue).max() < 12
    expect(page.locator("#problem")).to_be_empty()
    assert fits(page)


def test_files_that_are_not_photos(page):
    for name, data in (("notes.txt", b"hello"), ("broken.jpg", PHOTOS[0].read_bytes()[:300]), ("empty.png", b""), ("IMG_1.HEIC", b"\0\0\0\x18ftypheic")):
        page.set_input_files("#file", {"name": name, "mimeType": "image/jpeg", "buffer": data})
        expect(page.locator("#problem")).to_contain_text(name)
        expect(page.locator("#name")).to_have_text("A frog.")  # the last photo stays
    expect(page.locator("#problem")).to_contain_text("only open in Safari")
    page.locator("#photos button").nth(0).click()
    expect(page.locator("#problem")).to_be_empty()
    expect(page.locator("#name")).to_have_text("An airplane.")


def test_the_photo_can_be_moved_and_zoomed(page):
    stripes = Image.new("RGB", (900, 300))
    for i, color in enumerate(((255, 0, 0), (0, 255, 0), (0, 0, 255))):
        stripes.paste(color, (i * 300, 0, i * 300 + 300, 300))
    give(page, stripes)

    def middle(color: str) -> None:
        page.wait_for_function("""(want) => { const d = document.getElementById("pixels").getContext("2d").getImageData(16, 16, 1, 1).data;
            return ["red", "green", "blue"][[...d.slice(0, 3)].indexOf(255)] === want; }""", arg=color, timeout=WAIT)

    middle("green")
    page.locator("#frame").scroll_into_view_if_needed()
    box = page.locator("#frame").bounding_box()
    x, y, wide = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, box["width"]
    page.mouse.move(x - wide * 0.45, y)
    page.mouse.down()
    page.mouse.move(x, y, steps=4)
    page.mouse.move(x + wide * 0.45, y, steps=4)
    page.mouse.up()
    middle("red")
    page.mouse.move(x - wide * 0.4, y)  # let go: it must not follow any more
    middle("red")
    page.locator("#frame").focus()
    for _ in range(40):  # stops at the edge
        page.keyboard.press("ArrowRight")
    middle("blue")
    for _ in range(4):
        page.keyboard.press("+")
    assert float(page.input_value("#zoom")) == 2
    page.locator("#zoom").fill("6")
    middle("blue")
    page.locator("#photos button").nth(0).click()
    expect(page.locator("#zoom")).to_have_value("1")


def test_the_parts_that_counted_can_be_shown(page):
    expect(page.locator("#areas")).to_be_hidden()
    page.locator("#counted").check()
    expect(page.locator("#areas")).to_be_visible()
    dark = page.evaluate("[...document.getElementById('areas').getContext('2d').getImageData(0, 0, 4, 4).data].filter((_, i) => i % 4 === 3)")
    assert min(dark) == 0 and max(dark) > 100


def test_text_can_be_read_on_every_tint(page):
    def light(rgb) -> float:
        part = [v / 255 / 12.92 if v <= 10 else ((v / 255 + 0.055) / 1.055) ** 2.4 for v in rgb]
        return 0.2126 * part[0] + 0.7152 * part[1] + 0.0722 * part[2]

    for color in ((255, 255, 255), (255, 255, 0), (0, 255, 255), (0, 0, 0), (255, 0, 255), (240, 200, 180), (255, 0, 0), (0, 0, 255)):
        give(page, Image.new("RGB", (64, 64), color))
        tint = [int(v) for v in re.findall(r"\d+", page.evaluate("document.documentElement.style.getPropertyValue('--tint')"))]
        assert (light(tint) + 0.05) / (light((16, 20, 16)) + 0.05) >= 10, (color, tint)
        assert (light(tint) + 0.05) / (light((155, 15, 31)) + 0.05) >= 4.5, (color, tint)  # "wrong", in red


def test_the_piles_are_as_tall_as_the_scores(page):
    for name in ("frog_02", "dog_02", "horse_01_painting"):
        with answered(page):
            page.locator(f"#photos img[src$='small_{name}.jpg']").click()
        page.wait_for_timeout(800)  # the page scrolls up by itself
        page.locator("#scores").scroll_into_view_if_needed()
        page.wait_for_timeout(500)
        page.wait_for_function("document.getElementById('flight').width === 0", timeout=WAIT)  # they have landed
        page.wait_for_timeout(300)
        said = page.locator("#scores dd").all_inner_texts()
        filled = page.evaluate("""[...document.querySelectorAll("#scores canvas")].map((c) => {
            const { width: w, height: h } = c, d = c.getContext("2d").getImageData(0, 0, w, h).data, lying = w > h * 2;
            let far = 0;
            for (let i = 0; i < w * h; i++) if (d[i * 4 + 3]) far = Math.max(far, lying ? i % w + 1 : h - Math.floor(i / w));
            return far / (lying ? w : h); })""")
        for text, share in zip(said, filled, strict=True):
            score = {"<1%": 0.005, ">99%": 1.0}.get(text) or int(text[:-1]) / 100
            assert abs(share - score) < 0.06, (name, said, filled)
        assert fits(page)


def test_the_pixels_fly_from_the_picture_to_the_piles(page):
    page.evaluate("document.querySelector('#scores').scrollIntoView({ block: 'end' })")
    page.wait_for_timeout(600)
    page.wait_for_function("document.getElementById('flight').width === 0", timeout=WAIT)
    page.evaluate("""() => { window.flights = 0;
        new MutationObserver(() => { if (document.getElementById("flight").width) window.flights++; })
            .observe(document.getElementById("flight"), { attributes: true, attributeFilter: ["width"] }); }""")
    give(page, Image.new("RGB", (64, 64), (200, 30, 30)))
    page.wait_for_timeout(300)
    page.evaluate("document.querySelector('#scores').scrollIntoView({ block: 'end' })")  # on a phone they wait for this
    page.wait_for_function("window.flights > 0 && document.getElementById('flight').width === 0", timeout=WAIT)
    page.locator("#zoom").fill("2")  # moving the same photo doesn't start it again
    page.wait_for_timeout(500)
    assert page.evaluate("window.flights") == 1


def test_the_pixels_wait_until_the_page_stands_still(page):
    page.evaluate("document.querySelector('#scores').scrollIntoView({ block: 'end' })")
    page.wait_for_timeout(600)
    page.wait_for_function("document.getElementById('flight').width === 0", timeout=WAIT)
    page.evaluate("""() => { window.moved = 0;
        const canvas = document.getElementById("flight");
        let before = scrollY, flying = false;
        const look = () => {
            if (canvas.width && !flying && scrollY !== before) window.moved++;
            flying = canvas.width > 0;
            before = scrollY;
            requestAnimationFrame(look);
        };
        look(); }""")
    page.locator("#photos button").nth(3).click()  # the page scrolls up to the photo by itself
    page.wait_for_timeout(1500)
    page.evaluate("document.querySelector('#scores').scrollIntoView({ block: 'end' })")
    page.wait_for_function("document.getElementById('flight').width > 0 || [...document.querySelectorAll('#scores canvas')].some((c) => c.getContext('2d').getImageData(c.width > 2 * c.height ? 4 : c.width >> 1, c.width > 2 * c.height ? c.height >> 1 : c.height - 4, 1, 1).data[3])", timeout=WAIT)
    assert page.evaluate("window.moved") == 0


def test_one_photo_fits_on_one_screen(context, address):
    page = context.new_page()
    for width, height in ((1366, 768), (1440, 900), (1920, 1080), (1280, 720)):
        page.set_viewport_size({"width": width, "height": height})
        page.goto(address)
        expect(page.locator("#name")).to_have_text("A frog.", timeout=WAIT)
        for photo in ("dog_02", "cat_03_cartoon"):  # the longest answer, and a doubtful one
            with answered(page):
                page.evaluate("(name) => document.querySelector(`img[src$='small_${name}.jpg']`).click()", photo)
            assert page.evaluate("document.getElementById('scores').getBoundingClientRect().bottom + scrollY") <= height, (width, height, photo)
        assert fits(page)
    page.close()


def test_the_names_under_the_piles_never_touch(context, address):
    page = context.new_page()
    page.goto(address)
    expect(page.locator("#name")).to_have_text("A frog.", timeout=WAIT)
    page.evaluate("document.querySelectorAll('#scores div').forEach((row) => row.classList.add('top-score'))")  # bold is the widest
    for width, height in ((320, 568), (761, 1000), (820, 1180), (1000, 700), (1001, 700), (1200, 630), (1366, 600), (1366, 768), (2560, 1300)):
        page.set_viewport_size({"width": width, "height": height})
        gaps = page.evaluate("""[...document.querySelectorAll("#scores dt")].map((name) => {
            const range = document.createRange();
            range.selectNodeContents(name);
            return name.getBoundingClientRect().right - range.getBoundingClientRect().right;
        })""")
        assert min(gaps) >= 2, (width, height, gaps)
    page.close()


def test_nothing_flies_for_visitors_who_want_less_motion(context, address):
    page = context.new_page()
    page.emulate_media(reduced_motion="reduce")
    page.goto(address)
    expect(page.locator("#name")).to_have_text("A frog.", timeout=WAIT)
    assert page.evaluate("document.getElementById('flight').width") == 0
    page.close()


def resting(page: Page, number: int) -> None:
    """Wait until the tour shows this photo and its pixels have landed."""
    expect(page.locator("#where")).to_have_text(f"Photo {number} of 23", timeout=WAIT)
    page.wait_for_function("""(number) => document.querySelectorAll("#photos i").length > number
        && !document.getElementById("flight").width
        && [...document.querySelectorAll("#scores canvas")].some((c) => c.getContext("2d").getImageData(0, 0, c.width, c.height).data.some((v) => v))""",
                           arg=number, timeout=WAIT)


def test_the_tour_goes_through_all_photos(page):
    expect(page.locator("#found")).to_have_text("Found 0 of 3.")
    expect(page.locator("#all")).to_have_text("Watch it try the other 23")  # the frog is there from the start
    page.locator("#all").click()
    expect(page.locator("#pause")).to_be_focused()
    height = page.evaluate("innerHeight")
    for number in range(1, 24):
        if number == 2:
            resting(page, 2)  # by itself
        expect(page.locator("#where")).to_have_text(f"Photo {number} of 23", timeout=WAIT)
        page.wait_for_function("(number) => document.querySelectorAll('#photos i').length > number", arg=number, timeout=WAIT)
        if number > 1:  # the page has arrived at the top: answer, buttons, photo and piles are in sight together
            assert page.evaluate("document.getElementById('name').getBoundingClientRect().top") >= 0
            low = page.evaluate("document.getElementById('scores').getBoundingClientRect().bottom")
            assert low <= height + 12, (number, low, page.inner_text("#meaning"))
            assert fits(page)
            page.click("#next")
    expect(page.locator("#found")).to_have_text("All 3 are marked “wrong”.", timeout=WAIT)  # who only watched has found nothing
    expect(page.locator("#game")).to_have_text("It gets 3 of these wrong.")
    expect(page.locator("#tour")).to_be_hidden(timeout=WAIT)
    expect(page.locator("#pick")).to_be_visible()
    expect(page.locator("#all")).to_be_hidden()
    expect(page.locator("#game")).to_be_in_viewport()  # it ends at the photos with their scores
    said = page.locator("#photos span").all_inner_texts()
    assert len(said) == 24 and all(re.match(r"[A-Z][a-z]+ (<1|>99|\d+)%", text) for text in said)
    assert [" ".join(text.split()) for text in said if "wrong" in text] == ["Frog 51%, wrong Dog 42%", "Airplane 58%, wrong Dog 13%", "Frog 47%, wrong Dog 2%"]
    assert all(text.endswith("none fit") for text in said[-2:])
    assert fits(page)


def test_finding_the_mistakes_yourself(page):
    dogs = page.locator("#photos button:has(img[alt='Photo of a dog'])")
    expect(dogs).to_have_count(3)
    for number, line in enumerate(("Found 1 of 3.", "Found 2 of 3.", "You found all 3.")):
        with answered(page):
            dogs.nth(number).click()
        expect(page.locator("#found")).to_have_text(line)
    expect(page.locator("#game")).to_have_text("It gets 3 of these wrong. Can you find them?")
    page.locator("#all").click()  # watching the rest afterwards takes nothing away
    expect(page.locator("#where")).to_have_text("Photo 2 of 20", timeout=WAIT)
    expect(page.locator("#found")).to_have_text("You found all 3.")

def test_every_photo_of_the_tour_stays_long_enough(page):
    page.locator("#all").click()
    for number in (1, 2):
        resting(page, number)
        page.wait_for_timeout(1200)
        expect(page.locator("#where")).to_have_text(f"Photo {number} of 23", timeout=1)
    expect(page.locator("#where")).to_have_text("Photo 3 of 23", timeout=WAIT)


def test_the_tour_can_be_paused_and_stopped(page):
    page.locator("#all").click()
    resting(page, 1)
    page.click("#pause")
    expect(page.locator("#pause")).to_have_text("Go on")
    page.wait_for_timeout(3000)
    expect(page.locator("#where")).to_have_text("Photo 1 of 23")
    page.click("#next")  # one at a time, still paused
    resting(page, 2)
    page.wait_for_timeout(2500)
    expect(page.locator("#where")).to_have_text("Photo 2 of 23")
    page.click("#pause")
    expect(page.locator("#where")).to_have_text("Photo 3 of 23", timeout=WAIT)
    page.locator("#frame").focus()
    page.keyboard.press("+")  # looking closer pauses it too
    expect(page.locator("#pause")).to_have_text("Go on")
    page.click("#stop")
    expect(page.locator("#tour")).to_be_hidden()
    chosen = page.locator("#photos button[aria-pressed=true] img")
    photo = chosen.get_attribute("src")
    page.wait_for_timeout(3000)
    assert chosen.get_attribute("src") == photo  # no other photo comes after it
    page.locator("#all").click()  # and on with the rest
    expect(page.locator("#where")).to_have_text(re.compile("^Photo 1 of 2[01]$"))
    page.click("#stop")
    page.locator("#all").click()  # stopped and started at once: only one tour runs
    page.wait_for_timeout(1500)
    expect(page.locator("#where")).to_have_text(re.compile("^Photo 1 of"))


def test_choosing_a_photo_ends_the_tour(page):
    page.locator("#all").click()
    resting(page, 1)
    give(page, Image.new("RGB", (64, 64), (200, 30, 30)))
    expect(page.locator("#tour")).to_be_hidden()
    page.wait_for_timeout(2500)
    assert (seen(page) == (200, 30, 30)).all()  # still the visitor's own photo
    expect(page.locator("#all")).to_be_visible()


def test_a_photo_can_be_dropped(page):
    drop = """([bytes, name, type]) => {
        const data = new DataTransfer();
        if (bytes) data.items.add(new File([Uint8Array.from(atob(bytes), (c) => c.charCodeAt(0))], name, { type }));
        else data.setData("text/plain", "https://example.com/cat.jpg");
        for (const kind of ["dragenter", "dragover", "drop"]) document.body.dispatchEvent(new DragEvent(kind, { dataTransfer: data, bubbles: true, cancelable: true }));
    }"""
    page.evaluate(drop, [None, "", ""])
    expect(page.locator("#problem")).to_contain_text("wasn’t a photo file")
    with answered(page):
        page.evaluate(drop, [base64.b64encode((ROOT / "custom_images" / "ship_02.jpg").read_bytes()).decode(), "boat.jpg", "image/jpeg"])
    expect(page.locator("#name")).to_have_text("A ship.")
    expect(page.locator("#drop")).to_be_hidden()


def test_failed_downloads_are_explained(context, address):
    for file, said in (("model.bin", "network could not be loaded"), ("info.json", "Reload"), ("photos/frog_02.jpg", "photo could not be loaded")):
        page = context.new_page()
        page.route(f"**/{file}", lambda route: route.abort())
        page.goto(address)
        expect(page.locator("#problem")).to_contain_text(said, timeout=WAIT)
        page.close()


def test_the_model_is_downloaded_once_and_tried_twice(context, address):
    page, asked = context.new_page(), []

    def drop_the_first(route):
        asked.append(route.request.url)
        route.abort() if len(asked) == 1 else route.continue_()

    page.route("**/model.bin", drop_the_first)
    page.goto(address)
    expect(page.locator("#name")).to_have_text("A frog.", timeout=WAIT)
    assert len(asked) == 2
    page.unroute("**/model.bin")
    page.close()


def test_the_page_says_that_it_is_loading(context, address):
    page, held = context.new_page(), []
    page.route("**/model.bin", held.append)
    page.goto(address)
    expect(page.locator("#meaning")).to_contain_text("Loading the network", timeout=WAIT)
    page.wait_for_function("document.getElementById('pixels').getContext('2d').getImageData(16, 16, 1, 1).data[3] === 255", timeout=WAIT)  # the picture is there already
    page.locator("#zoom").fill("2")
    page.locator("#zoom").fill("1")
    for route in held:
        route.continue_()
    page.unroute("**/model.bin")
    expect(page.locator("#name")).to_have_text("A frog.", timeout=WAIT)
    page.close()


def test_no_photo_leaves_the_device(page):
    sent = []
    page.on("request", lambda request: sent.append((request.method, request.url)))
    give(page, Image.new("RGB", (200, 200), (10, 120, 40)))
    assert all(method == "GET" and url.startswith(("blob:", "data:")) for method, url in sent), sent
