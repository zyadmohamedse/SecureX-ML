"""Lexical feature extraction for URL classification.

Features are computed from the URL string alone — no network calls, no WHOIS,
no page content — so extraction is cheap and reproducible offline.
"""

from urllib.parse import urlsplit
import ipaddress

import tldextract


SUSPICIOUS_WORDS = [
    "login",
    "signin",
    "verify",
    "verification",
    "account",
    "secure",
    "security",
    "update",
    "password",
    "bank",
    "payment",
    "confirm",
]


# Public Suffix List lookup, pinned to the snapshot bundled with tldextract:
# no network fetch and no cache writes, so results never drift between runs.
#
# Private suffixes are included on purpose. They make github.io, vercel.app,
# pages.dev, blogspot.com etc. act as suffixes, so evil.github.io is its own
# registrable domain rather than a subdomain of GitHub. On free hosting, each
# subdomain is a separate site with a separate owner — which is exactly how
# phishing kits get deployed.
#
# The PSL doesn't list every hosting platform. Missing ones show up as domain-level
# label conflicts: attacker.weebly.com collapses onto weebly.com and collides with
# the benign platform itself. Add a platform here only when a quarantined conflict
# shows it — attacker-owned wildcard domains (x.bugcutter.com) must NOT be added,
# since collapsing those onto one domain is correct.
HOSTING_PLATFORM_SUFFIXES = [
    "gitbook.io",
    "godaddysites.com",
    "weebly.com",
]

_TLD_EXTRACT = tldextract.TLDExtract(
    cache_dir=None,
    suffix_list_urls=(),
    include_psl_private_domains=True,
    extra_suffixes=HOSTING_PLATFORM_SUFFIXES,
)


def has_ip_address(hostname: str) -> int:
    """
    Return 1 if the hostname is a literal IPv4/IPv6 address.
    Otherwise return 0.
    """

    if not hostname:
        return 0

    try:
        ipaddress.ip_address(hostname)
        return 1
    except ValueError:
        return 0


def registrable_domain(hostname: str) -> str:
    """
    Return the registrable domain for a hostname: www.roblox.com.hr -> roblox.com.hr,
    a.evil.github.io -> evil.github.io.

    IP literals and hosts with no known public suffix are returned unchanged.
    """

    if not hostname or has_ip_address(hostname):
        return hostname

    return _TLD_EXTRACT(hostname).top_domain_under_public_suffix or hostname


def count_subdomains(hostname: str) -> int:
    """
    Count labels to the left of the registrable domain, using the Public Suffix List.
    www.roblox.com.hr -> 1 (not 2: com.hr is one suffix). IP literals -> 0.
    """

    if not hostname or has_ip_address(hostname):
        return 0

    subdomain = _TLD_EXTRACT(hostname).subdomain
    return len(subdomain.split(".")) if subdomain else 0


def count_digits(text: str) -> int:
    # ASCII only: str.isdigit() also accepts superscripts and other Unicode digits.
    return sum(character in "0123456789" for character in text)


def count_suspicious_words(text: str) -> int:
    lowercase_text = text.lower()
    return sum(1 for word in SUSPICIOUS_WORDS if word in lowercase_text)


def extract_url_features(url: str) -> dict:
    """
    Convert one URL into a dictionary of numerical features.
    """

    if not isinstance(url, str):
        raise TypeError(
            f"extract_url_features expects a str, got {type(url).__name__}: {url!r}. "
            "Filter nulls before extracting features."
        )

    url = url.strip()

    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname or ""
        path = parsed.path or ""
        query = parsed.query or ""
        scheme = parsed.scheme or ""
    except ValueError:
        # Malformed input (e.g. an unclosed IPv6 bracket). Host-derived features
        # collapse to zero; the whole-string counts below still describe the URL.
        hostname = ""
        path = ""
        query = ""
        scheme = ""

    return {
        "url_length": len(url),

        "hostname_length": len(hostname),

        "path_length": len(path),

        "query_length": len(query),

        "dot_count": url.count("."),

        "hyphen_count": url.count("-"),

        "underscore_count": url.count("_"),

        "slash_count": url.count("/"),

        "question_mark_count": url.count("?"),

        "equal_count": url.count("="),

        "ampersand_count": url.count("&"),

        "percent_count": url.count("%"),

        "digit_count": count_digits(url),

        "has_at_symbol": int("@" in url),

        "has_ip_address": has_ip_address(hostname),

        "has_punycode": int("xn--" in hostname),

        "uses_https": int(scheme == "https"),

        "subdomain_count": count_subdomains(hostname),

        "suspicious_word_count": count_suspicious_words(url),
    }


def extract_domain_features(domain: str) -> dict:
    """
    Convert one registrable domain into a dictionary of numerical features.

    Used when both classes can only be compared at domain granularity — e.g. when
    the benign source is a domain ranking like Tranco, which carries no scheme,
    path, or query. Only features that are actually observed for a bare domain
    are produced, so nothing here can be filled in by a URL template.
    """

    if not isinstance(domain, str):
        raise TypeError(
            f"extract_domain_features expects a str, got {type(domain).__name__}: {domain!r}. "
            "Filter nulls before extracting features."
        )

    domain = domain.strip().lower()

    return {
        "domain_length": len(domain),

        "dot_count": domain.count("."),

        "hyphen_count": domain.count("-"),

        "digit_count": count_digits(domain),

        "has_ip_address": has_ip_address(domain),

        "has_punycode": int("xn--" in domain),

        "suspicious_word_count": count_suspicious_words(domain),
    }
