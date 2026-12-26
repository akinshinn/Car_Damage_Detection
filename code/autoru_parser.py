"""Download public Auto.ru listings and save the largest variant of each photo as JPEG.

On resume, superseded files from earlier versions are moved from images/
to checkpoints/legacy_images/. Only ordinary public HTTP requests are used.
Login pages, CAPTCHAs and rate limits stop the run. Requires Python 3.10+ and Pillow.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import os
import re
import sys
import time
import warnings
from datetime import datetime, timezone
from html.parser import HTMLParser
from http.cookiejar import LoadError, MozillaCookieJar
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import HTTPCookieProcessor, HTTPRedirectHandler, Request, build_opener

from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
LISTING_RE = re.compile(r"https?://(?:www\.)?auto\.ru/cars/(?:used|new)/sale/[^\s\"'<>?#]+", re.I)
ID_RE = re.compile(r"/(\d{6,}(?:-[a-zA-Z0-9]+)?)/?$")
PHOTO_SIZE_RE = re.compile(r"(\d+)x(\d+)(n)?", re.I)


class AccessBlocked(RuntimeError):
    pass


class CollectionInterrupted(Exception):
    """The operator stopped the client while a listing was pending."""


def now():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    return re.sub(r"\s+", " ", html.unescape(str(value))).strip() if value is not None else None


def number(value):
    if isinstance(value, dict):
        value = value.get("value")
    if value is None or isinstance(value, bool):
        return None
    match = re.search(r"-?\d+(?:[.,]\d+)?", str(value).replace("\u00a0", "").replace(" ", ""))
    if not match:
        return None
    result = float(match[0].replace(",", "."))
    return int(result) if result.is_integer() else result


def first(*values):
    return next((value for value in values if value is not None and value != "" and value != []), None)


def dig(obj, *path):
    for key in path:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def walk(obj):
    if isinstance(obj, dict):
        yield obj
        for value in obj.values():
            yield from walk(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from walk(value)


def canonical_url(value, base="https://auto.ru/"):
    value = html.unescape(str(value)).replace("\\/", "/")
    parsed = urlsplit(urljoin(base, value))
    if parsed.scheme not in ("http", "https") or parsed.hostname not in ("auto.ru", "www.auto.ru"):
        return None
    if not re.fullmatch(r"/cars/(?:used|new)/sale/[^?#]+", parsed.path):
        return None
    return urlunsplit(("https", "auto.ru", parsed.path.rstrip("/") + "/", "", ""))


def listing_id(url):
    match = ID_RE.search(urlsplit(url).path)
    if not match:
        raise ValueError(f"Cannot extract listing ID from {url}")
    return match[1]


class Page(HTMLParser):
    """Extract JSON scripts, metadata, links and public specification labels."""
    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.scripts, self.meta, self.links = [], {}, []
        self.gallery_images, self.gallery_thumbs = [], []
        self.attributes, self.specs, self._spec = {}, [], None
        self.description_parts = []
        self._description_depth = 0
        self._depth = 0
        self._script = None
        self._title = False
        self.title = ""
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "script":
            self._script = [attrs, []]
        if tag == "meta":
            key = attrs.get("property") or attrs.get("name")
            if key:
                self.meta[key] = attrs.get("content", "")
        if tag == "a" and attrs.get("href"):
            self.links.append(attrs["href"])
        if tag == "img":
            # Auto.ru also renders the inactive slides with an extra *_hidden class.
            # Match only the listing gallery, never seller avatars or recommendations.
            classes = (attrs.get("class") or "").split()
            if "ImageGalleryDesktop__image" in classes:
                if src := gallery_image(attrs):
                    self.gallery_images.append(src)
            elif "ImageGalleryDesktop__thumb" in classes:
                if src := gallery_image(attrs):
                    self.gallery_thumbs.append(src)
        if tag == "title":
            self._title = True
        if tag in ("div", "span", "li", "p"):
            self._depth += 1
            classes = attrs.get("class", "")
            if "CardInfoRow__cell" in classes:
                self._spec = [self._depth, []]
            if "CardDescriptionHTML" in classes and not self._description_depth:
                self._description_depth = self._depth
        if tag == "br" and self._description_depth:
            self.description_parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "script" and self._script:
            self.scripts.append((self._script[0], "".join(self._script[1])))
            self._script = None
        if tag == "title":
            self._title = False
        if tag in ("div", "span", "li", "p"):
            if self._spec and self._spec[0] == self._depth:
                self.specs.append(clean(" ".join(self._spec[1])))
                self._spec = None
            if self._description_depth == self._depth:
                self._description_depth = 0
            self._depth -= 1

    def handle_data(self, data):
        if self._script is not None:
            self._script[1].append(data)
        elif self._title:
            self.title += data
        if self._spec:
            self._spec[1].append(data)
        if self._description_depth:
            self.description_parts.append(data)

    def documents(self):
        decoder = json.JSONDecoder()
        for attrs, text in self.scripts:
            if not text.strip():
                continue
            if attrs.get("type") in ("application/json", "application/ld+json") or attrs.get("id") in ("initial-state", "__NEXT_DATA__"):
                try:
                    yield json.loads(text)
                except ValueError:
                    try:
                        yield json.loads(html.unescape(text))
                    except ValueError:
                        pass
            else:
                for match in re.finditer(r"(?:window\.)?__(?:initialState|INITIAL_STATE|PRELOADED_STATE)__\s*=\s*", text):
                    try:
                        yield decoder.raw_decode(text[match.end():].lstrip())[0]
                    except ValueError:
                        pass

    def specifications(self):
        # Auto.ru renders adjacent label/value cells in each CardInfoRow.
        return {self.specs[i]: self.specs[i + 1] for i in range(0, len(self.specs) - 1, 2)}


def discover(text, base):
    page = Page(text)
    values = list(page.links) + LISTING_RE.findall(html.unescape(text).replace("\\/", "/"))
    for doc in page.documents():
        for node in walk(doc):
            for key in ("url", "link", "sale_url"):
                if isinstance(node.get(key), str):
                    values.append(node[key])
    # Links to a model or a section of the catalogue have no listing ID.
    return list(dict.fromkeys(url for value in values
                              if (url := canonical_url(value, base)) and ID_RE.search(urlsplit(url).path)))


def size_rank(size):
    """Prefer the original, then the largest area, then plain WxH over WxHn."""
    if size.lower() in ("orig", "original"):
        return float("inf"), True
    match = PHOTO_SIZE_RE.fullmatch(size)
    if match:
        return int(match[1]) * int(match[2]), not match[3]
    return {"large": 2, "wizard": 1}.get(size.lower(), 0), False


def gallery_image(attrs):
    """Pick one full-size URL per slide, independent of the current viewport."""
    candidates = []
    for key in ("srcset", "data-srcset", "src", "data-src"):
        for item in (attrs.get(key) or "").split(","):
            parts = item.split()
            if not parts:
                continue
            url = parts[0]
            if url.startswith("//"):
                url = "https:" + url
            parsed = urlsplit(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                continue
            size = parsed.path.rstrip("/").rsplit("/", 1)[-1]
            area, plain = size_rank(size.split(".")[0])
            descriptor = parts[1] if len(parts) > 1 else ""
            if descriptor.endswith("w") and descriptor[:-1].isdigit() and not area:
                area = int(descriptor[:-1]) ** 2
            density = float(descriptor[:-1]) if re.fullmatch(r"\d+(?:\.\d+)?x", descriptor) else 1
            candidates.append(((area, plain, density), url))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def best_photo_urls(urls):
    """Auto.ru JSON-LD lists /<photo ID>/320x240, /456x342, /1200x900 separately."""
    best = {}
    for url in urls:
        parsed = urlsplit(url)
        base, _, size = parsed.path.rstrip("/").rpartition("/")
        size = re.sub(r"\.(?:jpe?g|webp|png|avif)$", "", size, flags=re.I)
        rank = size_rank(size)
        if base and rank[0]:
            key = (parsed.netloc, base)
        else:
            # Unknown URL layouts may identify distinct photos even on the same host.
            key = url
        if key not in best or rank > best[key][0]:
            best[key] = rank, url
    return [url for _, url in best.values()]


def photo_urls(offer, car, page):
    photos = first(dig(offer, "media", "photos"), offer.get("photos"), []) or []
    urls = []
    for photo in photos:
        if isinstance(photo, str):
            urls.append(photo)
            continue
        if not isinstance(photo, dict):
            continue
        sizes = photo.get("sizes")
        variants = {k: v for k, v in sizes.items() if v} if isinstance(sizes, dict) else {}
        if photo.get("original"):
            variants.setdefault("original", photo["original"])
        urls.append(variants[max(variants, key=size_rank)] if variants else photo)
    if not urls:
        images = car.get("image") or car.get("photo") or []
        urls.extend(images if isinstance(images, list) else [images])
    if not urls:
        urls.extend(page.gallery_images or page.gallery_thumbs)
    if not urls and page.meta.get("og:image"):
        urls.append(page.meta["og:image"])
    result = []
    for value in urls:
        if isinstance(value, dict):
            value = first(value.get("url"), value.get("contentUrl"))
        if not isinstance(value, str):
            continue
        value = html.unescape(value).replace("\\/", "/")
        if value.startswith("//"):
            value = "https:" + value
        if urlsplit(value).scheme in ("http", "https"):
            result.append(value)
    return best_photo_urls(result)


def is_vehicle_node(node):
    types = node.get("@type")
    if not isinstance(types, list):
        types = [types]
    return any(kind in types for kind in ("Car", "Vehicle", "Product"))


def parse_listing(text, url):
    page = Page(text)
    nodes = [node for doc in page.documents() for node in walk(doc)]
    ident = listing_id(url)
    candidates = [n for n in nodes if "vehicle_info" in n or ("media" in n and "sale_info" in n)]
    matching = [n for n in candidates if str(n.get("id", "")).split("-")[0] == ident.split("-")[0]]
    offer = max(matching, key=lambda n: len(json.dumps(n)), default={})
    cars = [n for n in nodes if is_vehicle_node(n)]
    matching_cars = [n for n in cars if canonical_url(n.get("url", "")) == url or str(first(n.get("sku"), n.get("productID"), "")).split("-")[0] == ident.split("-")[0]]
    # Do not attribute a recommended vehicle's metadata to this listing.
    car = next(iter(matching_cars), cars[0] if len(cars) == 1 and not cars[0].get("url") else {})
    specs = page.specifications()
    info, state = offer.get("vehicle_info") or {}, offer.get("state") or {}
    tech = info.get("tech_param") or {}
    docs = offer.get("documents") or {}
    sale = offer.get("sale_info") or {}
    seller = offer.get("seller") or {}
    engine = car.get("vehicleEngine") or {}
    if not isinstance(engine, dict):
        engine = {"name": engine}
    pricing = car.get("offers") or {}
    if isinstance(pricing, list):
        pricing = next(iter(pricing), {})
    price_info = offer.get("price_info") or {}
    price = first(price_info.get("RUR"), price_info.get("price"), pricing.get("price"), page.meta.get("product:price:amount"))
    if isinstance(price, dict):
        price = first(price.get("price"), price.get("value"))
    brand = car.get("brand")
    if isinstance(brand, dict):
        brand = brand.get("name")
    description = first(offer.get("description"), car.get("description"), "".join(page.description_parts).strip())
    if description is not None and not isinstance(description, str):
        description = json.dumps(description, ensure_ascii=False)
    if description:
        description = html.unescape(re.sub(r"<[^>]+>", " ", description)).strip()
    title = clean(first(car.get("name"), page.meta.get("og:title"), page.title))
    images = photo_urls(offer, car, page)
    if not offer and not car:
        declared_url = canonical_url(page.meta.get("og:url", ""))
        if declared_url and declared_url != canonical_url(url):
            raise ValueError("Gallery belongs to a different listing.")
        if not (page.gallery_images or page.gallery_thumbs):
            raise ValueError("No structured listing or Auto.ru photo gallery found.")
    location = first(seller.get("location"), sale.get("location"), offer.get("location"), pricing.get("availableAtOrFrom"))
    displacement = number(tech.get("displacement"))
    if displacement is not None and displacement > 20:
        displacement = displacement / 1000  # Auto.ru tech_param uses cubic centimetres.
    result = {
        "schema_version": 1, "source": "auto.ru", "listing_id": ident,
        "source_url": url, "scraped_at": now(), "title": title,
        "description": description,
        "price": {"amount": number(price), "currency": first(pricing.get("priceCurrency"), price_info.get("currency"), "RUB" if price_info.get("RUR") is not None else None)},
        "vehicle": {
            "brand": first(dig(info, "mark_info", "name"), brand),
            "model": first(dig(info, "model_info", "name"), car.get("model")),
            "generation": dig(info, "super_gen", "name"),
            "configuration": dig(info, "configuration", "name"),
            "year": number(first(docs.get("year"), state.get("year"), car.get("vehicleModelDate"), car.get("productionDate"), specs.get("Год выпуска"))),
            "mileage_km": number(first(state.get("mileage"), car.get("mileageFromOdometer"), specs.get("Пробег"))),
            "body_type": first(dig(info, "configuration", "body_type"), car.get("bodyType"), specs.get("Кузов")),
            "color": first(offer.get("color_hex"), car.get("color"), specs.get("Цвет")),
            "doors": number(first(dig(info, "configuration", "doors_count"), car.get("numberOfDoors"))),
            "engine": {
                "fuel_type": first(tech.get("engine_type"), car.get("fuelType"), engine.get("fuelType")),
                "displacement_l": displacement,
                "displacement_original": engine.get("engineDisplacement"),
                "power_hp": number(tech.get("power")),
                "power_original": engine.get("enginePower"),
            },
            "transmission": first(tech.get("transmission"), car.get("vehicleTransmission"), specs.get("Коробка")),
            "drive": first(tech.get("gear_type"), car.get("driveWheelConfiguration"), specs.get("Привод")),
            "steering_wheel": first(offer.get("steering_wheel"), specs.get("Руль")),
            "condition": first(state.get("condition"), car.get("itemCondition"), specs.get("Состояние")),
            "owners": first(docs.get("owners_number"), specs.get("Владельцы")),
            "pts": first(docs.get("pts"), specs.get("ПТС")),
            "vin": first(docs.get("vin"), car.get("vehicleIdentificationNumber")),
            "state_not_beaten": state.get("state_not_beaten"),
        },
        "location": location,
        "seller": {"name": first(seller.get("name"), seller.get("company_name")), "type": first(seller.get("type"), seller.get("seller_type"))},
        "published_at": first(dig(offer, "additional_info", "creation_date"), offer.get("creation_date"), car.get("datePosted")),
        "features": first(offer.get("equipment"), offer.get("extras"), car.get("vehicleConfiguration")),
        "attributes": specs, "photo_urls": images, "photos": [], "download_complete": False,
        "raw_data": {"offer": offer, "json_ld": car},
    }
    return result


def check_access_url(url):
    parsed = urlsplit(url)
    if parsed.hostname in ("auth.auto.ru", "passport.yandex.ru"):
        raise AccessBlocked("Auto.ru requires sign-in.")
    if any(part in ("showcaptcha", "captcha", "smartcaptcha") for part in parsed.path.lower().split("/")):
        raise AccessBlocked("Auto.ru requires a CAPTCHA.")


class CheckRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            check_access_url(newurl)
        except AccessBlocked:
            fp.close()
            raise
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def assert_access(text, url):
    check_access_url(url)
    lower = text.lower()
    if any(token in lower for token in ("showcaptcha", "smartcaptcha", "подтвердите, что вы не робот", "войдите, чтобы продолжить")):
        # A normal page can preload a captcha widget without displaying a challenge.
        page = Page(text)
        if not (page.gallery_images or page.gallery_thumbs or discover(text, url)) and not any(
                "vehicle_info" in node or is_vehicle_node(node) for doc in page.documents() for node in walk(doc)):
            raise AccessBlocked("Auto.ru returned a login page or CAPTCHA; collection stopped.")


def load_saved_listing(path, expected_url):
    """Use a browser-saved listing only if it matches the head of the crawl queue."""
    text = path.read_text(encoding="utf-8-sig")
    assert_access(text, expected_url)
    url = canonical_url(Page(text).meta.get("og:url", ""))
    if not url:
        source = re.search(r"<!-- saved from url=\(\d+\)(https?://[^\s]+)\s*-->", text[:4096])
        url = canonical_url(source[1]) if source else None
    if not url or listing_id(url) != listing_id(expected_url):
        raise ValueError(f"Saved HTML does not match the pending listing: {expected_url}")
    record = parse_listing(text, expected_url)
    if not record["photo_urls"]:
        raise ValueError("No listing photos in the saved HTML. Save the fully loaded listing page.")
    return record


def load_cookies(path):
    jar = MozillaCookieJar(str(path))
    # A malformed Netscape line can contain a secret in the stdlib warning or exception.
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module=r"http\.cookiejar")
            jar.load(ignore_discard=True, ignore_expires=True)
    except (LoadError, UnicodeError):
        raise ValueError("Invalid cookie file. Export cookies for auto.ru in Netscape format.") from None
    # Browser exporters use 0 for session cookies. Python expects None and
    # would otherwise discard these as having expired on 1 January 1970.
    for cookie in jar:
        if cookie.expires == 0:
            cookie.expires = None
            cookie.discard = True
    jar.clear_expired_cookies()
    return jar


class Client:
    def __init__(self, timeout, delay, cookies=None):
        handlers = [CheckRedirects()]
        self.cookie_count = 0
        if cookies:
            jar = load_cookies(cookies)
            self.cookie_count = len(jar)
            handlers.append(HTTPCookieProcessor(jar))
        self.opener = build_opener(*handlers)
        self.timeout, self.delay, self.last_page = timeout, delay, 0.0

    def get(self, url, *, image=False):
        if not image:
            time.sleep(max(0, self.delay - (time.monotonic() - self.last_page)))
            self.last_page = time.monotonic()
        headers = {"User-Agent": "CarDamageDataset/1.0 (public listing research)", "Accept-Language": "ru-RU,ru;q=0.9"}
        if image:
            headers["Accept"] = "image/jpeg, image/*;q=0.8"
        req = Request(url, headers=headers)
        try:
            with self.opener.open(req, timeout=self.timeout) as response:
                content_type = response.headers.get("Content-Type", "")
                max_bytes = 40 * 1024 * 1024 if image else 25 * 1024 * 1024
                data = response.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise ValueError("Response exceeds download size limit")
                final_url = response.url
                if image:
                    if not content_type.startswith("image/"):
                        raise ValueError(f"Expected an image, got {content_type}")
                    return data, content_type
                text = data.decode(response.headers.get_content_charset() or "utf-8", errors="replace")
                assert_access(text, final_url)
                return text, final_url
        except HTTPError as exc:
            if exc.code in (401, 403, 429):
                raise AccessBlocked(f"HTTP {exc.code} from {urlsplit(url).hostname}; no retries or challenge bypass.") from exc
            raise


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def append_json(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_records(path):
    records = {}
    if path.exists():
        with path.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    # A killed process may leave a partial final JSONL record.
                    # Corruption elsewhere must still be reported, not discarded.
                    if not line.endswith(b"\n") and stream.read(1) == b"":
                        break
                    raise
                records[record["listing_id"]] = record
    return records


def save_record(output, record):
    atomic_json(output / "checkpoints" / "listings" / f"{record['listing_id']}.json", record)


def load_records(output):
    records = read_records(output / "listings.jsonl")
    # These atomic snapshots are newer than the last JSONL export after a crash.
    for path in sorted((output / "checkpoints" / "listings").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        records[record["listing_id"]] = record
    return records


def saved_photo_exists(output, photo):
    path = output / photo["path"]
    return path.is_file() and path.stat().st_size == photo["bytes"]


def jpeg_data(data):
    with Image.open(io.BytesIO(data)) as image:
        if image.format == "JPEG":
            image.load()
            return data, image.size
        if image.format not in ("PNG", "WEBP", "AVIF"):
            raise ValueError(f"Unsupported image format: {image.format}")
        oriented = ImageOps.exif_transpose(image)
        if "A" in oriented.getbands() or "transparency" in oriented.info:
            rgba = oriented.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, "white")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
        else:
            rgb = oriented.convert("RGB")
        stream = io.BytesIO()
        rgb.save(stream, "JPEG", quality=95)
        return stream.getvalue(), rgb.size


def write_photo(data, url, output, ident, index):
    data, (width, height) = jpeg_data(data)
    relative = Path("images") / ident / f"{index:03d}.jpg"
    target = output / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".part")
    with temp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    photo = {"path": relative.as_posix(), "url": url, "sha256": hashlib.sha256(data).hexdigest(), "width": width, "height": height, "bytes": len(data), "format": "JPEG"}
    # Save the identity/hash before exposing the finished image. Both windows
    # around this rename can then be recovered without another HTTP download.
    atomic_json(output / "checkpoints" / "photos" / ident / f"{index:03d}.json", photo)
    temp.replace(target)
    return photo


def migrate_photo(output, ident, photo, *, keep):
    """Convert a legacy file if selected, keeping the old bytes outside the gallery."""
    path = output / photo["path"]
    if keep and photo["format"] == "JPEG" and path.suffix == ".jpg":
        return photo
    if (path.parent != output / "images" / ident or not path.stem.isdecimal()
            or path.resolve().parent != output.resolve() / "images" / ident):
        raise ValueError(f"Unexpected saved photo path: {path}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != photo["sha256"]:
        raise ValueError(f"Saved photo has changed: {path}")
    archive = output / "checkpoints" / "legacy_images" / ident / path.name
    if archive.exists():
        raise FileExistsError(archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    if keep:
        index = int(path.stem)
        target = path.parent / f"{index:03d}.jpg"
        if target.exists():
            # A previous conversion may have stopped just before the archive move.
            converted = recover_photo(output, ident, index, photo["url"])
            if not converted or output / converted["path"] != target or converted["format"] != "JPEG":
                raise FileExistsError(target)
            photo = converted
        else:
            photo = write_photo(data, photo["url"], output, ident, index)
    path.rename(archive)
    return photo if keep else None


def recover_photo(output, ident, index, url):
    checkpoint = output / "checkpoints" / "photos" / ident / f"{index:03d}.json"
    if checkpoint.exists():
        photo = json.loads(checkpoint.read_text(encoding="utf-8"))
        if photo["url"] == url:
            target = output / photo["path"]
            # Recover an image even if the process died before updating its
            # listing snapshot, or immediately before the final file rename.
            for candidate in (target, target.with_suffix(target.suffix + ".part")):
                if candidate.is_file():
                    data = candidate.read_bytes()
                    if hashlib.sha256(data).hexdigest() == photo["sha256"]:
                        if candidate != target:
                            candidate.replace(target)
                        return photo
    return None


def save_photo(client, url, output, ident, index):
    photo = recover_photo(output, ident, index, url)
    if photo:
        return migrate_photo(output, ident, photo, keep=True)
    data, _ = client.get(url, image=True)
    return write_photo(data, url, output, ident, index)


def prepare_record(output, record, max_photos):
    """Apply the same variant selection to existing datasets as to new listings."""
    original = record["photo_urls"]
    urls = best_photo_urls(original)
    ident = record["listing_id"]
    candidates = {photo["url"]: photo for photo in record["photos"] if saved_photo_exists(output, photo)}
    if urls != original:
        # Preserve sparse file numbers so repairing a missing photo cannot
        # overwrite another selected photo or its recovery checkpoint.
        positions = {url: index for index, url in enumerate(original, 1)}
        record["photo_indices"] = [positions[url] for url in urls]
        record["photo_urls"] = urls
        # A crash can leave the last file only in the per-photo checkpoint.
        for url, index in positions.items():
            if url not in candidates:
                photo = recover_photo(output, ident, index, url)
                if photo:
                    candidates[url] = photo
    saved = {}
    for url, photo in candidates.items():
        if url in urls:
            saved[url] = migrate_photo(output, ident, photo, keep=True)
        elif url in original:
            migrate_photo(output, ident, photo, keep=False)
    photos = [saved[url] for url in urls if url in saved]
    expected = urls[:max_photos] if max_photos else urls
    complete = bool(expected) and all(url in saved for url in expected)
    if urls != original or photos != record["photos"] or complete != record.get("download_complete"):
        record.update(photos=photos, download_complete=complete)
        save_record(output, record)


def export(records, output):
    temp = output / "listings.jsonl.tmp"
    with temp.open("w", encoding="utf-8") as stream:
        for record in records.values():
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(output / "listings.jsonl")
    temp = output / "image_manifest.jsonl.tmp"
    with temp.open("w", encoding="utf-8") as stream:
        for record in records.values():
            for photo in record["photos"]:
                row = {"image_path": photo["path"], "listing_id": record["listing_id"], "source_url": record["source_url"], "description": record["description"], "vehicle": record["vehicle"], "price": record["price"], "photo": photo}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(output / "image_manifest.jsonl")


def run(args, *, client=None):
    if client is None:
        try:
            client = Client(args.timeout, args.delay, args.cookies)
        except (OSError, ValueError) as exc:
            print(f"Cannot initialize HTTP client: {exc}", file=sys.stderr)
            return 2
    if args.cookies:
        print(f"Loaded {client.cookie_count} non-expired cookies.", flush=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "images").mkdir(exist_ok=True)
    records = load_records(output)
    if records:
        print(f"Checking {len(records)} saved listings. Legacy copies go to checkpoints/legacy_images/.", flush=True)
    for count, record in enumerate(records.values(), 1):
        prepare_record(output, record, args.max_photos)
        if count % 100 == 0:
            print(f"Checked {count}/{len(records)} saved listings", flush=True)
    summary = {"started_at": now(), "target_listings": args.limit, "start_url": args.start_url, "status": "running", "errors_this_run": 0}
    summary["cookies_loaded"] = client.cookie_count if args.cookies else None
    input_urls = []
    if args.urls_file:
        for line in args.urls_file.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                url = canonical_url(line.strip())
                if not url:
                    raise ValueError(f"Invalid Auto.ru listing URL: {line}")
                input_urls.append(url)
    local = {}
    if args.html_dir:
        for path in sorted(args.html_dir.glob("*.html")):
            text = path.read_text(encoding="utf-8")
            page = Page(text)
            url = canonical_url(page.meta.get("og:url", ""))
            if url:
                local[url] = text
                input_urls.append(url)
            else:
                input_urls.extend(discover(text, args.start_url))
    source = {
        "start_url": args.start_url, "start_page": args.start_page,
        "urls_file": str(args.urls_file.resolve()) if args.urls_file else None,
        "html_dir": str(args.html_dir.resolve()) if args.html_dir else None,
    }
    checkpoint_path = output / "checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8")) if checkpoint_path.exists() else {}
    resumed = checkpoint.get("source") == source
    saved_page = getattr(args, "saved_page", None)
    if saved_page and (not resumed or not checkpoint.get("pending_urls")):
        print("No matching pending listing for --saved-page. Use the same crawl options as before. "
              "The checkpoint is unchanged.", file=sys.stderr)
        return 2
    if not resumed:
        checkpoint = {}
    page_number = checkpoint.get("next_page", args.start_page)
    seen = set(checkpoint.get("seen_urls", []))
    unfinished = [record["source_url"] for record in records.values() if not record["download_complete"]]
    queued = list(dict.fromkeys(checkpoint.get("pending_urls", []) + checkpoint.get("retry_urls", []) + unfinished + [url for url in input_urls if url not in seen]))
    seen.update(queued)
    retry_urls = []
    exhausted = False

    def persist_crawl():
        atomic_json(checkpoint_path, {
            "schema_version": 1, "updated_at": now(), "source": source,
            "next_page": page_number, "pending_urls": queued,
            "retry_urls": retry_urls, "seen_urls": sorted(seen),
        })

    def usable():
        return sum(bool(record["photos"]) and record.get("download_complete", False) for record in records.values())

    def log_error(url, exc):
        summary["errors_this_run"] += 1
        append_json(output / "errors.jsonl", {"at": now(), "url": url, "error_type": type(exc).__name__, "message": str(exc)})

    atomic_json(output / "run_summary.json", summary)
    persist_crawl()
    # Rebuild public mappings from durable snapshots, including a listing whose
    # last photo was saved without reaching the previous run's finally block.
    export(records, output)
    summary["resumed"] = resumed
    if resumed:
        print(f"Resuming: next search page {page_number}, {len(queued)} pending listings", flush=True)
    processed = 0
    duplicate_pages = 0
    try:
        # Unlike --html-dir, a saved copy of the pending page is not a new crawl source.
        saved_listing = None
        if saved_page:
            url = queued[0]
            saved_listing = load_saved_listing(saved_page, url)
        while usable() < args.limit:
            if not queued:
                if args.urls_file or args.html_dir or page_number >= args.start_page + args.max_pages:
                    exhausted = True
                    break
                parsed = urlsplit(args.start_url)
                query = dict(parse_qsl(parsed.query, keep_blank_values=True))
                query["page"] = str(page_number)
                url = urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(query), ""))
                print(f"Поиск новых объявлений, страница {page_number}", flush=True)
                text, actual_url = client.get(url)
                links = discover(text, actual_url)
                if not links:
                    raise ValueError("На странице поиска не найдены ссылки на объявления.")
                actual_page = dict(parse_qsl(urlsplit(actual_url).query)).get("page", "")
                if actual_page.isdecimal() and actual_page != str(page_number):
                    print(f"Auto.ru открыл страницу {actual_page} вместо {page_number}.", flush=True)
                queued = [link for link in links if link not in seen]
                print(f"Найдено ссылок: {len(links)}, новых: {len(queued)}", flush=True)
                seen.update(queued)
                # Advance the requested page even when the site rewrites the address.
                page_number += 1
                persist_crawl()
                if not queued:
                    duplicate_pages += 1
                    if duplicate_pages >= 3:
                        summary["reason"] = "Три страницы поиска подряд без новых объявлений."
                        break
                    continue
                duplicate_pages = 0
            # Keep the current URL in the durable queue until it is processed.
            url = queued[0]
            ident = listing_id(url)
            previous = records.get(ident)
            if previous and previous.get("download_complete") and previous["photos"]:
                queued.pop(0)
                persist_crawl()
                continue
            started = time.perf_counter()
            complete = False
            failure = None
            record, saved = None, {}
            try:
                if previous:
                    record = previous
                elif saved_listing and saved_listing["listing_id"] == ident:
                    record = saved_listing
                else:
                    text = local.get(url)
                    if text is None:
                        text, _ = client.get(url)
                    assert_access(text, url)
                    record = parse_listing(text, url)
                urls = record["photo_urls"][:args.max_photos] if args.max_photos else record["photo_urls"]
                saved = {photo["url"]: photo for photo in record["photos"] if saved_photo_exists(output, photo)}
                records[ident] = record
                save_record(output, record)
                indices = record.get("photo_indices", range(1, len(urls) + 1))
                for index, image_url in zip(indices, urls):
                    if image_url not in saved:
                        try:
                            saved[image_url] = save_photo(client, image_url, output, ident, index)
                            record["photos"] = list(saved.values())
                            save_record(output, record)
                        except AccessBlocked:
                            raise
                        except (OSError, ValueError, URLError, UnidentifiedImageError) as exc:
                            log_error(image_url, exc)
                            failure = str(exc)
                record["photos"] = [saved[image_url] for image_url in record["photo_urls"] if image_url in saved]
                record["download_complete"] = bool(urls) and all(image_url in saved for image_url in urls)
                records[ident] = record
                save_record(output, record)
                append_json(output / "listings.jsonl", record)
                complete = record["download_complete"]
            except AccessBlocked:
                # Preserve photos downloaded before a challenge interrupted this listing.
                if record is not None:
                    record["photos"] = list(saved.values())
                    record["download_complete"] = False
                    records[ident] = record
                    save_record(output, record)
                    append_json(output / "listings.jsonl", record)
                raise
            except (OSError, ValueError, URLError) as exc:
                log_error(url, exc)
                failure = str(exc)
            if not complete:
                retry_urls.append(url)
            queued.pop(0)
            persist_crawl()
            processed += 1
            elapsed = time.perf_counter() - started
            print(f"Объявление №{processed} обработано за {elapsed:.2f} сек", flush=True)
            if not complete:
                print(f"Загрузка не завершена. {failure or 'Нет ссылок на фото.'} "
                      f"Объявление {ident} оставлено для повторной попытки.", flush=True)
        summary["status"] = "completed" if usable() >= args.limit else "partial"
        if exhausted:
            summary["reason"] = "Input URLs or page budget exhausted before reaching the target."
    except AccessBlocked as exc:
        summary.update(status="access_blocked", reason=str(exc))
        print(f"Collection paused. {exc}", flush=True)
        if queued and url == queued[0] and listing_id(url) not in records:
            print(f"Open {url} in your browser, save the listing as HTML and resume with --saved-page FILE.", flush=True)
        log_error(url if "url" in locals() else args.start_url, exc)
    except (OSError, ValueError, URLError) as exc:
        summary.update(status="failed", reason=str(exc))
        log_error(url if "url" in locals() else args.start_url, exc)
    except (KeyboardInterrupt, CollectionInterrupted):
        summary.update(status="interrupted", reason="Stopped by the operator; rerun the same command to resume.")
    finally:
        persist_crawl()
        export(records, output)
        summary.update(finished_at=now(), listings_with_photos=sum(bool(r["photos"]) for r in records.values()), complete_listings=usable(), total_records=len(records), total_photos=sum(len(r["photos"]) for r in records.values()), next_page=page_number)
        atomic_json(output / "run_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)
    return 0 if summary["status"] == "completed" else 2


def build_parser(description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--limit", type=int, default=1000, help="Target number of complete listings with photos, including earlier runs")
    parser.add_argument("--output", type=Path, default=ROOT / "datasets" / "autoru")
    parser.add_argument("--start-url", default="https://auto.ru/cars/used/")
    parser.add_argument("--start-page", type=int, default=1)
    parser.add_argument("--max-pages", type=int, default=100)
    parser.add_argument("--max-photos", type=int, default=0, help="Maximum unique photos per listing, 0 = all")
    parser.add_argument("--timeout", type=float, default=25)
    parser.add_argument("--delay", type=float, default=2, help="Minimum seconds between HTML requests")
    parser.set_defaults(cookies=None)
    parser.add_argument("--urls-file", type=Path, help="UTF-8 file with one public Auto.ru listing URL per line")
    parser.add_argument("--html-dir", type=Path, help="Parse locally saved public HTML files; photo downloads still require network")
    parser.add_argument("--saved-page", type=Path, help="Use a browser-saved HTML file for the first pending listing and resume the same queue")
    return parser


def parse_args(parser, argv=None):
    args = parser.parse_args(argv)
    if args.limit < 1 or args.max_pages < 1 or args.start_page < 1 or args.max_photos < 0 or args.delay < 0 or args.timeout <= 0:
        parser.error("Invalid negative or zero limit, page, delay or timeout")
    start = urlsplit(args.start_url)
    if start.scheme != "https" or start.hostname not in ("auto.ru", "www.auto.ru"):
        parser.error("--start-url must be an https://auto.ru/ search URL")
    return args


def main():
    parser = build_parser()
    parser.add_argument("--cookies", type=Path, help="Optional existing authorized session, Netscape cookies.txt; never copied into dataset")
    return run(parse_args(parser))


if __name__ == "__main__":
    sys.exit(main())
