"""A text-only, read-only BrowserGym adapter with explicit navigation capabilities."""

import ipaddress
import re
import socket
from html import escape
from typing import Annotated, Literal
from urllib.parse import parse_qs, quote, urldefrag, urlencode, urljoin, urlsplit

from pydantic import Field

from dramatist.training.reference import one_tokenizer

from .episodic import Record
from .reading import Document, Failure, Link, Page, passage_ranges

SEARCH_URL = "https://search.invalid/"


class Search(Record):
    op: Literal["search"]
    query: str = Field(pattern=r"\S", max_length=512)


class Visit(Record):
    op: Literal["visit"]
    id: int = Field(strict=True, ge=1)


class Scroll(Record):
    op: Literal["scroll"]
    direction: Literal["up", "down"]


class Find(Record):
    op: Literal["find"]
    text: str = Field(pattern=r"\S", max_length=256)


Action = Annotated[Search | Visit | Scroll | Find, Field(discriminator="op")]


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


def read_page(url, data, tokenizer) -> Page | Failure:
    """Index readable text, hyperlinks and headings before choosing a viewport."""
    from bs4 import BeautifulSoup, NavigableString, Tag

    soup = BeautifulSoup(data, "html.parser")
    for tag in soup.select(
        "script, style, template, iframe, object, svg, [hidden], input, button, select, "
        "picture, img, audio, video, canvas, embed, nav, aside, footer, [role=navigation]"
    ):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup
    base = urldefrag(url).url
    blocks, links, headings = [], [], []
    anchors = {}
    position = 0
    for node in root.descendants:
        if type(node) is NavigableString:
            text = re.sub(r"[^\S\n]+", " ", str(node)).strip()
            text = re.sub(r"\n{3,}", "\n\n", text)
            if text:
                blocks.append(text)
                position += len(text) + 1
            continue
        if not isinstance(node, Tag):
            continue
        name = node.get("id") or (node.get("name") if node.name == "a" else None)
        if name:
            anchors.setdefault(name, position)
        if node.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            label = node.get_text(" ", strip=True)
            if label:
                name = name or f"one-section-{position}"
                anchors.setdefault(name, position)
                target = base + "#" + quote(name)
                if len(target) <= 4096:
                    headings.append(Link(label=label[:200], url=target))
        if node.name != "a" or not node.has_attr("href"):
            continue
        label = node.get_text(" ", strip=True)
        if not label:
            continue
        try:
            target = urljoin(url, node["href"])
            parts = urlsplit(target)
            if parts.hostname == "duckduckgo.com" and parts.path == "/l/":
                target = parse_qs(parts.query).get("uddg", [target])[0]
            check_url(target)
        except ValueError:
            continue
        if not target.startswith(SEARCH_URL):
            links.append((position, Link(label=label[:200], url=target)))

    text = "\n".join(blocks)
    if not text:
        return Failure(url=url, error="No readable text")
    doc = Document(
        text=text,
        ranges=tuple(passage_ranges(text, tokenizer)),
        links=links,
        headings=headings,
        anchors={k: v for k, v in anchors.items() if v < len(text)},
    )
    return doc.open(url)


def render_page(page):
    """Only inert text and validated links from the selected passage reach Chromium."""
    links = [f'<a href="{escape(link.url)}">{escape(link.label)}</a>' for link in page.links]
    return f"<main><pre>{escape(page.text)}</pre></main><nav>" + "<br>".join(links) + "</nav>"


class BrowserGym:
    """The browser is offline. Only the validated fetcher can access the network."""

    def __init__(self, tokenizer=None):
        import browsergym.core
        import gymnasium

        self.tokenizer = tokenizer or one_tokenizer()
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
            view = read_page(check_url(final), data, self.tokenizer)
            if isinstance(view, Failure):
                return view
            self.pending = (urldefrag(final).url, render_page(view))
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
            return view.model_copy(update={"text": text, "links": tuple(Link(**l) for l in links)})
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
