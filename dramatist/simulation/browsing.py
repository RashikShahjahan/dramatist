"""A text-only, read-only BrowserGym adapter with explicit navigation capabilities."""

import ipaddress
import re
import socket
from html import escape
from typing import Annotated, Literal
from urllib.parse import parse_qs, unquote, urldefrag, urlencode, urljoin, urlsplit

from pydantic import Field

from .episodic import Record

SEARCH_URL = "https://search.invalid/"


class Search(Record):
    op: Literal["search"]
    query: str = Field(pattern=r"\S", max_length=512)


class Visit(Record):
    op: Literal["visit"]
    id: int = Field(strict=True, ge=1)


Action = Annotated[Search | Visit, Field(discriminator="op")]


# Only v1 archive replay uses the original navigation vocabulary.
class Open(Record):
    op: Literal["open"]
    link: int = Field(strict=True, ge=1)


class Revisit(Record):
    op: Literal["revisit"]
    url: str


class Back(Record):
    op: Literal["back"]


LegacyAction = Annotated[Open | Revisit | Back, Field(discriminator="op")]


class Link(Record):
    label: str
    url: str


class Page(Record):
    url: str
    text: str
    links: tuple[Link, ...] = ()


class Failure(Record):
    url: str
    error: str


class SearchUnavailable(RuntimeError):
    """A provider-level outage must not become a new fact in the graph."""


def check_duckduckgo(data, status):
    if re.search(
        rb"""<form\b[^>]*\bid=["']challenge-form["']|class=["']anomaly-modal""",
        data,
        re.IGNORECASE,
    ):
        raise SearchUnavailable(f"DuckDuckGo requires human verification (HTTP {status})")
    if status != 200:
        raise SearchUnavailable(f"DuckDuckGo search unavailable (HTTP {status})")


def check_url(url):
    """Allow standard HTTPS URLs only. Resolve and pin the address at fetch time."""
    parts = urlsplit(url)
    if (
        len(url) > 4096
        or re.search(r"[\x00-\x20\x7f\\]", url)
        or parts.scheme != "https"
        or not re.fullmatch(r"[a-zA-Z0-9.-]+(?::443)?", parts.netloc)
        or "." not in parts.hostname
        or parts.hostname.strip(".").replace(".", "").isdigit()
        or parts.hostname.rstrip(".").endswith((".localhost", ".local", ".internal"))
    ):
        raise ValueError("Unsupported web address")
    return url


def destination(action, search_url, destinations):
    match action:
        case Search(query=query):
            url = search_url + "?" + urlencode({"q": query})
        case Visit(id=i) if 1 <= i <= len(destinations):
            url = destinations[i - 1]["url"]
        case _:
            raise ValueError("Navigation unavailable in this state")
    return check_url(url)


def legacy_destination(action, search_url, current, available, previous):
    """Resolve against the same projection supplied to the decision maker."""
    match action:
        case Search(query=query):
            url = search_url + "?" + urlencode({"q": query})
        case Open(link=i) if current and 1 <= i <= len(current.links):
            url = current.links[i - 1].url
        case Revisit(url=url) if url in available:
            pass
        case Back() if previous:
            url = previous.url
        case _:
            raise ValueError("Navigation unavailable in this state")
    return check_url(url)


def public_address(host):
    answers = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    addresses = [ipaddress.ip_address(answer[4][0]) for answer in answers]
    if not addresses or any(
        not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_loopback for ip in addresses
    ):
        raise ValueError("Non-public destination")
    return str(addresses[0])


def fetch(url):
    """GET without browser credentials, environment proxies or automatic redirects."""
    import urllib3

    limit = 2_000_000
    for _ in range(6):
        parts = urlsplit(check_url(url))
        host = parts.hostname
        address = public_address(host)
        with urllib3.HTTPSConnectionPool(
            address,
            443,
            server_hostname=host,
            assert_hostname=host,
            cert_reqs="CERT_REQUIRED",
            timeout=urllib3.Timeout(connect=5, read=10),
        ) as pool:
            path = parts.path or "/"
            if parts.query:
                path += "?" + parts.query
            with pool.urlopen(
                "GET",
                path,
                headers={
                    "Host": host,
                    "Accept-Encoding": "identity",
                    "Accept": "text/html,text/plain",
                    "User-Agent": "Dramatist/1.0",
                },
                redirect=False,
                retries=False,
                preload_content=False,
                decode_content=False,
            ) as response:
                if response.status in {301, 302, 303, 307, 308} and response.headers.get(
                    "Location"
                ):
                    url = urljoin(url, response.headers["Location"])
                    continue
                search_host = host in {"lite.duckduckgo.com", "html.duckduckgo.com"}
                if response.status != 200:
                    if search_host:
                        check_duckduckgo(response.read(65536), response.status)
                    raise ValueError(f"HTTP {response.status}")
                kind = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
                if kind not in {"text/html", "text/plain", "application/xhtml+xml"}:
                    raise ValueError("Unsupported content type")
                if response.headers.get("Content-Encoding", "identity") != "identity":
                    raise ValueError("Unsupported content encoding")
                data = response.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("Page too large")
                if search_host:
                    check_duckduckgo(data, response.status)
                if kind == "text/plain":
                    data = escape(data.decode("utf-8", errors="replace"))
                return url, data
    raise ValueError("Too many redirects")


def reader_html(url, data):
    """Build an inert reading view. No remote markup or resource loads reach Chromium."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(data, "html.parser")
    for tag in soup.select(
        "script, style, template, iframe, object, svg, [hidden], input, button, select, "
        "picture, img, audio, video, canvas, embed, nav, aside, footer, [role=navigation]"
    ):
        tag.decompose()
    soup = soup.find("main") or soup.find("article") or soup
    # Move the reading window to the linked section before truncating it.
    fragment = unquote(urlsplit(url).fragment)
    if fragment:
        target = soup.find(id=fragment) or soup.find("a", attrs={"name": fragment})
        if target:
            for element in [target, *target.parents]:
                if element is soup:
                    break
                for sibling in list(element.previous_siblings):
                    sibling.extract()
    links = []
    seen = set()
    for anchor in soup.select("a[href]"):
        label = anchor.get_text(" ", strip=True)
        if not label:
            continue
        try:
            target = urljoin(url, anchor["href"])
            parts = urlsplit(target)
            if parts.hostname == "duckduckgo.com" and parts.path == "/l/":
                target = parse_qs(parts.query).get("uddg", [target])[0]
            check_url(target)
        except ValueError:
            continue
        if target in seen or target.startswith(SEARCH_URL):
            continue
        seen.add(target)
        links.append(f'<a href="{escape(target)}">{escape(label[:200])}</a>')
        if len(links) == 30:
            break
    text = soup.get_text("\n", strip=True)[:4000]
    return f"<main><pre>{escape(text)}</pre></main><nav>" + "<br>".join(links) + "</nav>"


class BrowserGym:
    """The browser is offline. Only the validated fetcher can access the network."""

    def __init__(self):
        import browsergym.core
        import gymnasium

        self.env = gymnasium.make(
            "browsergym/openended",
            task_kwargs={"start_url": "about:blank", "goal": None},
            headless=True,
            wait_for_user_message=False,
            use_raw_page_output=True,
            pw_context_kwargs={
                "service_workers": "block",
                "accept_downloads": False,
                "offline": True,
                "java_script_enabled": False,
            },
            pre_observation_delay=0,
            action_mapping=self._navigation,
            disable_env_checker=True,
        )
        self.pending = None
        # BrowserGym keeps sync Playwright alive across env.close(). Its event loop
        # would prevent subsequent asyncio.run calls in the same process.
        self.owns_playwright = browsergym.core._PLAYWRIGHT is None
        try:
            self.env.reset()
            self.env.unwrapped.context.route("**/*", self._route)
        except BaseException:
            self.close()
            raise

    def _navigation(self, action):
        if action != "navigate" or not self.pending:
            raise ValueError("Only a prepared navigation is allowed")
        return f"page.goto({self.pending[0]!r})"

    def _route(self, route):
        request = route.request
        if not (
            self.pending
            and request.method == "GET"
            and request.is_navigation_request()
            and request.frame == self.env.unwrapped.page.main_frame
        ):
            return route.abort()
        _, body = self.pending
        self.pending = None
        route.fulfill(
            content_type="text/html; charset=utf-8",
            body=body,
            headers={"Content-Security-Policy": "default-src 'none'; form-action 'none'"},
        )

    def visit(self, url):
        from urllib3.exceptions import HTTPError

        try:
            final, data = fetch(check_url(url))
            # A fragment-only goto never reaches the route handler. Render the
            # section as a fresh document and keep its full URL for recall.
            self.pending = (urldefrag(check_url(final)).url, reader_html(final, data))
        except (OSError, HTTPError, ValueError) as exc:
            return Failure(url=url, error=str(exc) if type(exc) is ValueError else "Network error")
        try:
            observation, *_ = self.env.step("navigate")
            if observation["last_action_error"] or self.pending:
                return Failure(url=url, error="Navigation failed")
            page = observation["page"]
            text = page.locator("main").inner_text()
            links = page.locator("nav a").evaluate_all(
                "links => links.map(a => ({label: a.innerText, url: a.href}))"
            )
            if not text.strip():
                return Failure(url=final, error="No readable text")
            return Page(url=final, text=text, links=links)
        finally:
            self.pending = None

    def close(self):
        from browsergym import core

        try:
            self.env.close()
        finally:
            if self.owns_playwright and core._PLAYWRIGHT is not None:
                self.owns_playwright = False
                core._PLAYWRIGHT.stop()
                core._set_global_playwright(None)
