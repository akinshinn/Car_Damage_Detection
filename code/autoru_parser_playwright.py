r"""Сбор объявлений Auto.ru в видимом браузере с ручным входом и проверкой CAPTCHA.

Запуск из code: .\.venv\Scripts\python.exe .\autoru_parser_playwright.py
При проверке работайте в открытой вкладке. Парсер продолжит сам, когда
вернётся нужная страница. Для остановки закройте окно или нажмите Ctrl+C.
"""
from __future__ import annotations

import os
import sys
import time
from contextlib import suppress
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import autoru_parser as core

try:
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


def same_catalog(requested, current):
    target, actual = urlsplit(requested), urlsplit(current)
    return (actual.hostname in ("auto.ru", "www.auto.ru")
            and not core.canonical_url(requested) and not core.canonical_url(current)
            and actual.path.rstrip("/").endswith(target.path.rstrip("/")))


def matches_page(requested, current):
    """Keep the identity of an individual listing strict, even after verification."""
    if core.canonical_url(requested):
        return core.canonical_url(current) == core.canonical_url(requested)
    page = parse_qs(urlsplit(requested).query).get("page", ["1"])
    return same_catalog(requested, current) and parse_qs(urlsplit(current).query).get("page", ["1"]) == page


def ready(text, url):
    if not core.canonical_url(url):
        return bool(core.discover(text, url))
    try:
        return bool(core.parse_listing(text, url)["photo_urls"])
    except ValueError:
        # The site may insert the structured listing after DOMContentLoaded.
        return False


class BrowserClient:
    """Keep the listing visible while a second tab retrieves the full-size photos."""

    def __init__(self, context, timeout, delay, manual_timeout=0):
        self.context = context
        self.timeout = timeout
        self.delay = delay
        self.manual_timeout = manual_timeout
        self.last_page = 0.0
        self.page = context.pages[0] if context.pages else context.new_page()
        self.photos = context.new_page()
        self.page.bring_to_front()

    def get(self, url, *, image=False):
        tab = self.photos if image else self.page
        if tab.is_closed() or self.page.is_closed():
            raise core.CollectionInterrupted()
        try:
            if not image:
                time.sleep(max(0, self.delay - (time.monotonic() - self.last_page)))
                self.last_page = time.monotonic()
            return self._navigate(tab, url, image)
        except PlaywrightError as exc:
            if tab.is_closed() or self.page.is_closed():
                raise core.CollectionInterrupted() from None
            if isinstance(exc, PlaywrightTimeout):
                raise TimeoutError("Browser navigation timed out") from None
            # Playwright error details can include private redirect URLs.
            raise OSError("Browser navigation failed") from None

    def _navigate(self, tab, url, image):
        # A manual verification can navigate multiple times. Track the latest
        # top-level response, including the one after the user finishes.
        document = None

        def on_response(response):
            nonlocal document
            if response.request.is_navigation_request() and response.frame == tab.main_frame:
                document = response

        paused = None
        search = not image and not core.canonical_url(url)
        previous_links = None
        tab.on("response", on_response)
        try:
            try:
                # A deferred script may delay DOMContentLoaded long after the results appear.
                tab.goto(url, wait_until="commit" if search else "domcontentloaded", timeout=self.timeout * 1000)
            except PlaywrightTimeout:
                if document is None:
                    raise
            deadline = time.monotonic() + self.timeout
            waiting_for = "браузер не вернул HTML страницы"
            while True:
                if tab.is_closed() or self.page.is_closed():
                    raise core.CollectionInterrupted()
                response = document
                current = tab.url
                status = response.status if response else 0
                if status == 429:
                    raise core.AccessBlocked("HTTP 429. Auto.ru ограничил частоту запросов.")
                try:
                    core.check_access_url(current)
                    content_type = response.headers.get("content-type", "") if response else ""
                    if image and response and response.ok and content_type.startswith("image/"):
                        if paused is not None and current != url:
                            raise core.AccessBlocked("Ожидается исходная фотография.")
                        data = response.body()
                        if len(data) > 40 * 1024 * 1024:
                            raise ValueError("Image exceeds download size limit")
                        return data, content_type
                    try:
                        text = tab.content()
                    except PlaywrightError:
                        # During a document replacement content() may be unavailable.
                        text = ""
                    core.assert_access(text, current)
                except core.AccessBlocked:
                    if paused is None:
                        paused = time.monotonic()
                        tab.bring_to_front()
                        print("Пауза. Пройдите проверку или войдите в аккаунт в открытой вкладке.\n"
                              f"Если браузер не вернулся автоматически, откройте в ней {url}", flush=True)
                else:
                    if status in (401, 403):
                        raise core.AccessBlocked(f"HTTP {status}. Доступ запрещён.")
                    if status >= 400:
                        raise OSError(f"HTTP {status} from {urlsplit(url).hostname}")
                    if text and response == document and current == tab.url:
                        if image and paused is None:
                            raise ValueError("Expected an image from the photo server")
                        if search and same_catalog(url, current):
                            # Wait for a stable set of cards, not every script on the page.
                            links = set(core.discover(text, current))
                            if links and links == previous_links:
                                if paused is not None:
                                    print("Проверка пройдена. Продолжаю поиск.", flush=True)
                                return text, current
                            previous_links = links
                            waiting_for = "не найдены ссылки на объявления" if not links else "список объявлений менялся"
                        elif not matches_page(url, current):
                            if (not image and not search and paused is None
                                    and same_catalog(url.partition("/sale/")[0], current)
                                    and core.discover(text, current)):
                                raise ValueError("Вместо карточки объявления Auto.ru вернул каталог.")
                            waiting_for = "открытая страница не соответствует ожидаемому адресу"
                        elif not image and not search:
                            if ready(text, url):
                                if paused is not None:
                                    print("Проверка пройдена. Продолжаю сбор.", flush=True)
                                return text, current
                            waiting_for = "не найдены фотографии объявления"
                now = time.monotonic()
                if paused is not None:
                    if self.manual_timeout and now - paused >= self.manual_timeout:
                        raise core.AccessBlocked("Время ручной проверки истекло. Запустите парсер снова.")
                elif now >= deadline:
                    raise TimeoutError(f"За {self.timeout:g} с {waiting_for} (HTTP {status}).")
                # Only inspect the open document. Never reload or submit a challenge.
                tab.wait_for_timeout(750)
        finally:
            tab.remove_listener("response", on_response)
            if image and paused is not None and not self.page.is_closed():
                with suppress(PlaywrightError):
                    self.page.bring_to_front()


def main(argv=None):
    parser = core.build_parser(__doc__)
    parser.add_argument("--browser", choices=("chrome", "msedge", "chromium"), default="chrome",
                        help="Chrome по умолчанию. Для Chromium нужен playwright install chromium.")
    parser.add_argument("--profile-dir", type=Path, help="Отдельный каталог профиля парсера")
    parser.add_argument("--manual-timeout", type=float, default=0,
                        help="Время на ручную проверку в секундах. 0 — ждать без ограничения")
    args = core.parse_args(parser, argv)
    if args.manual_timeout < 0:
        parser.error("--manual-timeout must be non-negative")
    if sync_playwright is None:
        print("Установите зависимости: python -m pip install -r requirements-autoru-browser.txt", file=sys.stderr)
        return 2
    local = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share"))
    profile = args.profile_dir or local / "CarDamageDetection" / "autoru" / args.browser
    print(f"Профиль браузера: {profile.resolve()}", flush=True)
    try:
        with sync_playwright() as playwright:
            context = playwright.chromium.launch_persistent_context(
                profile.resolve(), channel=None if args.browser == "chromium" else args.browser,
                headless=False, no_viewport=True, accept_downloads=False,
            )
            try:
                client = BrowserClient(context, args.timeout, args.delay, args.manual_timeout)
                return core.run(args, client=client)
            finally:
                with suppress(PlaywrightError):
                    context.close()
    except PlaywrightError as exc:
        print(f"Ошибка браузера: {str(exc).splitlines()[0]}\n"
              "Проверьте, что браузер установлен и профиль не занят другим запуском.", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
