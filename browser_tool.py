import sys
import asyncio
import logging
from typing import List, Dict, Any, Optional
from urllib.parse import urlparse, parse_qs
from bs4 import BeautifulSoup
import chz
from aiohttp import ClientSession

# Import gpt-oss tools
from gpt_oss.tools.simple_browser.simple_browser_tool import SimpleBrowserTool
from gpt_oss.tools.simple_browser.backend import Backend, BackendError
from gpt_oss.tools.simple_browser.page_contents import PageContents, process_html
import config
import requests

logger = logging.getLogger("BrowserAgent.BrowserTool")

@chz.chz(typecheck=True)
class FreeDuckDuckGoBackend(Backend):
    """
    A free scraper backend for SimpleBrowserTool that uses DuckDuckGo HTML search
    and generic requests/aiohttp, avoiding the need for You.com or Exa API keys.
    """
    source: str = chz.field(
        doc="Description of the backend source",
        default="Free DuckDuckGo Scraper"
    )

    def _extract_actual_url(self, url: str) -> str:
        if url.startswith("//"):
            url = "https:" + url
        if "/l/?" in url or "uddg=" in url:
            try:
                parsed = urlparse(url)
                queries = parse_qs(parsed.query)
                if "uddg" in queries:
                    return queries["uddg"][0]
            except Exception as e:
                logger.warning(f"Failed to parse redirect URL '{url}': {e}")
        return url

    def _get_headers_for_url(self, url: str) -> dict[str, str]:
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
        except Exception:
            domain = ""

        # Wikipedia requires a descriptive User-Agent complying with their API guidelines
        if "wikipedia.org" in domain:
            return {
                "User-Agent": "Mozilla/5.0 (compatible; GPT-OSS-Agent/1.0; +mailto:contact@example.com)",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            }

        # Full set of browser headers for other sites to bypass Cloudflare
        return {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
        }

    async def search(
        self, query: str, topn: int, session: ClientSession
    ) -> PageContents:
        logger.info(f"Performing free search via DuckDuckGo Lite for: '{query}'")
        search_url = "https://lite.duckduckgo.com/lite/"
        headers = self._get_headers_for_url(search_url)
        params = {"q": query}
        try:
            async with session.get(search_url, headers=headers, params=params, timeout=15) as resp:
                resp.raise_for_status()
                html_text = await resp.text()

            soup = BeautifulSoup(html_text, "html.parser")
            titles_and_urls = []

            tables = soup.find_all("table")
            results_table = None
            for table in tables:
                if table.find("a", class_="result-link"):
                    results_table = table
                    break

            if results_table:
                trs = results_table.find_all("tr")
                for idx in range(0, len(trs), 4):
                    if idx >= len(trs):
                        break
                    tr_title = trs[idx]
                    a_tag = tr_title.find("a", class_="result-link")
                    if not a_tag:
                        continue
                    title = a_tag.get_text(strip=True)
                    raw_href = a_tag.get("href", "")
                    url = self._extract_actual_url(raw_href)

                    snippet = ""
                    if idx + 1 < len(trs):
                        tr_snippet = trs[idx + 1]
                        td_snippet = tr_snippet.find("td", class_="result-snippet")
                        if td_snippet:
                            snippet = td_snippet.get_text(strip=True)

                    titles_and_urls.append((title, url, snippet))
            else:
                # Fallback parser if layout changes slightly
                for a_tag in soup.find_all("a", class_="result-link"):
                    title = a_tag.get_text(strip=True)
                    raw_href = a_tag.get("href", "")
                    url = self._extract_actual_url(raw_href)
                    snippet = ""
                    parent_tr = a_tag.find_parent("tr")
                    if parent_tr:
                        next_tr = parent_tr.find_next_sibling("tr")
                        if next_tr:
                            snippet = next_tr.get_text(strip=True)
                    titles_and_urls.append((title, url, snippet))

            html_page = f"""
<html><body>
<h1>Search Results</h1>
<ul>
{"".join([f"<li><a href='{url}'>{title}</a> {summary}</li>" for title, url, summary in titles_and_urls[:topn]])}
</ul>
</body></html>
"""
            return process_html(
                html=html_page,
                url="",
                title=query,
                display_urls=True,
                session=session,
            )
        except (requests.exceptions.RequestException, BackendError) as e:
            logger.warning(f"Search failed for query '{query}': {e}")
            raise BackendError(f"Search failed for query '{query}': {str(e)}") from e
        except Exception as e:
            logger.error(f"Unexpected error during search for '{query}': {e}", exc_info=True)
            raise BackendError(f"Search failed for query '{query}': {str(e)}") from e

    async def fetch(self, url: str, session: ClientSession) -> PageContents:
        logger.info(f"Performing free fetch for: '{url}'")
        is_view_source = url.startswith("view-source:")
        fetch_url = url[len("view-source:"):] if is_view_source else url
        headers = self._get_headers_for_url(fetch_url)

        try:
            parsed = urlparse(fetch_url)
            domain = parsed.netloc.lower()
            
            # Skip known mobile app store links and deep links
            app_domains = ["app.link", "play.google.com", "apps.apple.com", "itunes.apple.com"]
            if any(app_dom in domain for app_dom in app_domains):
                raise BackendError("URL is a mobile app link or app store page, not a standard webpage.")

            def _sync_fetch():
                return requests.get(fetch_url, headers=headers, timeout=15)

            resp = await asyncio.to_thread(_sync_fetch)
            resp.raise_for_status()
            html_text = resp.text

            return process_html(
                html=html_text,
                url=fetch_url,
                title=None,
                display_urls=True,
                session=session,
            )
        except (requests.exceptions.RequestException, BackendError) as e:
            logger.warning(f"Fetch failed for URL '{url}': {e}")
            raise BackendError(f"Fetch failed for URL '{url}': {str(e)}") from e
        except Exception as e:
            logger.error(f"Unexpected error during fetch of '{url}': {e}", exc_info=True)
            raise BackendError(f"Fetch failed for URL '{url}': {str(e)}") from e

class BrowserTool:
    """
    A wrapper class exposing the browser capabilities required by the user,
    utilizing gpt_oss.tools.SimpleBrowserTool with a custom free backend under the hood.
    """
    def __init__(self, timeout: int = config.TIMEOUT):
        self.timeout = timeout
        self.backend = FreeDuckDuckGoBackend()
        self.simple_browser = SimpleBrowserTool(backend=self.backend)
        self.last_opened_text = ""

    def _run_sync(self, generator) -> str:
        """Helper to run async generators, extract the first message text, and close the generator."""
        async def _async_consume():
            try:
                text_content = ""
                async for message in generator:
                    # Extract text contents from message
                    text_parts = [c.text for c in message.content if hasattr(c, 'text')]
                    text_content = "".join(text_parts)
                    break
                return text_content
            finally:
                try:
                    await generator.aclose()
                except Exception:
                    pass

        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        if loop.is_running():
            try:
                import nest_asyncio
                nest_asyncio.apply()
            except ImportError:
                pass
            return loop.run_until_complete(_async_consume())
        else:
            return loop.run_until_complete(_async_consume())

    def search(self, query: str, max_results: int = 5) -> str:
        """Search the web using SimpleBrowserTool."""
        logger.info(f"BrowserTool search query: '{query}'")
        self.simple_browser.max_search_results = max_results
        generator = self.simple_browser.search(query=query)
        return self._run_sync(generator)

    def open(self, id_or_url: Any) -> str:
        """Fetch and extract webpage content using SimpleBrowserTool, supporting link IDs or URLs."""
        logger.info(f"BrowserTool open target: '{id_or_url}'")
        
        target_id = id_or_url
        if isinstance(id_or_url, str) and id_or_url.strip().isdigit():
            target_id = int(id_or_url.strip())
            
        generator = self.simple_browser.open(id=target_id)
        res = self._run_sync(generator)
        self.last_opened_text = res
        return res

    def find(self, text: str, keyword: str) -> str:
        """Find matching sections in page content using keyword."""
        logger.info(f"BrowserTool find keyword: '{keyword}'")
        
        is_last_opened = False
        if text and hasattr(self, "last_opened_text") and self.last_opened_text:
            clean_text = text.split("\n\n[TRUNCATED")[0]
            if self.last_opened_text.startswith(clean_text[:500]):
                is_last_opened = True

        if not text or is_last_opened:
            # Use SimpleBrowserTool's native find which runs on the state page
            generator = self.simple_browser.find(pattern=keyword)
            return self._run_sync(generator)
        else:
            # Fallback to local keyword filtering if raw text is provided
            keyword_lower = keyword.lower()
            paragraphs = text.split("\n")
            matches = [p.strip() for p in paragraphs if p.strip() and keyword_lower in p.lower()]
            return "\n".join(matches)

