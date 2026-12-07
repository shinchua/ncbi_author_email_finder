import csv
import io
import re
import threading
import time
import urllib.error
import xml.etree.ElementTree as ET
from Bio import Entrez
import streamlit as st

st.set_page_config(
    page_title="PubMed & PMC Author Email Finder",
    page_icon="🔬",
    layout="wide",
)

EMAIL_REGEX = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"


class RateLimiter:
    """Thread-safe global rate limiter shared across all Streamlit sessions."""

    def __init__(self, min_interval: float = 0.4):
        self._lock = threading.Lock()
        self._last_call = 0.0
        self.min_interval = min_interval

    def wait(self, min_interval: float | None = None):
        interval = self.min_interval if min_interval is None else min_interval
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < interval:
                time.sleep(interval - elapsed)
            self._last_call = time.monotonic()


@st.cache_resource
def get_rate_limiter() -> RateLimiter:
    return RateLimiter(min_interval=0.4)


def configure_entrez() -> tuple[str, bool]:
    """Loads NCBI credentials from st.secrets."""
    try:
        ncbi_email = st.secrets.get("NCBI_EMAIL", "").strip()
        ncbi_api_key = st.secrets.get("NCBI_API_KEY", "").strip()
    except Exception:
        ncbi_email = ""
        ncbi_api_key = ""

    if not ncbi_email:
        st.error(
            "Missing `NCBI_EMAIL` in Streamlit Secrets. "
            "Add `NCBI_EMAIL = \"you@example.com\"` to `.streamlit/secrets.toml` "
            "(locally) or App Settings -> Secrets (on Streamlit Community Cloud)."
        )
        st.stop()

    Entrez.email = ncbi_email
    if ncbi_api_key:
        Entrez.api_key = ncbi_api_key
        return ncbi_email, True

    Entrez.api_key = None
    return ncbi_email, False


def throttled_entrez_call(func, has_api_key: bool, max_retries: int = 3, **kwargs):
    """Executes an NCBI Entrez request with global rate limiting and exponential backoff."""
    limiter = get_rate_limiter()
    # NCBI allows 3 req/s without an API key, 10 req/s with an API key
    min_interval = 0.12 if has_api_key else 0.40

    for attempt in range(max_retries):
        limiter.wait(min_interval=min_interval)
        try:
            handle = func(**kwargs)
            return handle
        except urllib.error.HTTPError as err:
            if err.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(1.5 * (2 ** attempt))
                continue
            raise
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(1.0 * (2 ** attempt))
                continue
            raise


def clean_itertext(elem) -> str:
    """Joins XML text nodes with spaces so adjacent tags don't merge."""
    return " ".join(t.strip() for t in elem.itertext() if t.strip())


def tokenize_name(name_str: str) -> list[str]:
    """Splits names on spaces, commas, and hyphens into lowercase tokens."""
    return [
        part
        for part in re.split(r"[\s,-]+", name_str.lower().strip())
        if part
    ]


def build_ncbi_queries(author_name: str, affiliation: str | None = None) -> list[tuple[str, str]]:
    """
    Builds ordered search queries prioritizing full given name + surname
    before falling back to initial-only matching (which can drown common surnames).
    """
    tokens = [part for part in re.split(r"[\s,-]+", author_name.strip()) if part]
    aff_suffix = f" AND {affiliation.strip()}[Affiliation]" if affiliation else ""
    queries: list[tuple[str, str]] = []

    if len(tokens) >= 2:
        first_token = tokens[0]
        surname_token = tokens[-1]
        full_given = " ".join(tokens[:-1])

        # Tier 1: Exact full name / full given + surname in [Author]
        q_full = (
            f'("{full_given} {surname_token}"[Author] OR '
            f'"{surname_token}, {full_given}"[Author] OR '
            f"({first_token}[Author] AND {surname_token}[Author])){aff_suffix}"
        )
        queries.append(("Full Name [Author]", q_full))

        # Tier 2: Surname + First Initial in [Author] (for older records indexing initials only)
        first_initial = first_token[0]
        q_init = (
            f"({surname_token} {first_initial}[Author] OR "
            f"{surname_token}-{first_initial}[Author]){aff_suffix}"
        )
        queries.append(("Initial [Author]", q_init))

        # Tier 3: Broad text fallback
        q_broad = (
            "(" + " AND ".join(f'"{token}"' for token in tokens) + ")" + aff_suffix
        )
        queries.append(("Broad Text", q_broad))
    else:
        q_single = f"{author_name.strip()}[Author]{aff_suffix}"
        queries.append(("Single Token [Author]", q_single))

    return queries


def is_name_match(target_name: str, given_names: str, surname: str) -> bool:
    """Strictly matches target_name against XML given_names and surname."""
    if not surname:
        return False

    target_parts = tokenize_name(target_name)
    surname_parts = tokenize_name(surname)
    given_parts = tokenize_name(given_names)

    matched_surname_tokens = [p for p in surname_parts if p in target_parts]
    if not matched_surname_tokens:
        return False

    other_parts = [p for p in target_parts if p not in matched_surname_tokens]
    if not other_parts:
        return True

    if not given_parts:
        return False

    for t_part in other_parts:
        if len(t_part) > 1:
            if not any(g == t_part for g in given_parts):
                return False
        else:
            if not any(g.startswith(t_part[0]) for g in given_parts):
                return False

    return True


def build_author_initials_set(given_names: str, surname: str) -> set[str]:
    """Builds possible initial strings for an author, e.g. {'rt', 'ryt'} for Ryo Tasaka."""
    given_parts = tokenize_name(given_names)
    surname_parts = tokenize_name(surname)
    if not given_parts or not surname_parts:
        return set()

    initials_set = set()
    full_init = "".join(p[0] for p in given_parts + surname_parts)
    if len(full_init) >= 2:
        initials_set.add(full_init)

    short_init = given_parts[0][0] + surname_parts[-1][0]
    if len(short_init) >= 2:
        initials_set.add(short_init)

    return initials_set


def extract_email_from_shared_aff(
    aff_text: str, given_names: str, surname: str, all_authors_in_aff: list[tuple[str, str]]
) -> list[str]:
    """
    Handles MDPI-style shared <aff> blocks where emails are tagged with initials in parentheses:
    'Department of Urology...; tasakary@hiroshima-u.ac.jp (R.T.); kiwane@hiroshima-u.ac.jp (K.I.)'
    """
    target_initials = build_author_initials_set(given_names, surname)
    if not target_initials:
        return []

    coauthor_initials = set()
    for other_given, other_surname in all_authors_in_aff:
        if (
            other_given.lower() == given_names.lower()
            and other_surname.lower() == surname.lower()
        ):
            continue
        coauthor_initials.update(build_author_initials_set(other_given, other_surname))

    unique_target_initials = target_initials - coauthor_initials
    if not unique_target_initials:
        return []

    pattern = r"([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})\s*\(([A-Za-z.\s-]+)\)"
    matched = []
    for email_match, raw_init in re.findall(pattern, aff_text):
        norm_init = re.sub(r"[^a-z]", "", raw_init.lower())
        if norm_init in unique_target_initials:
            matched.append(email_match.rstrip("."))

    return matched


def extract_author_email_from_note(
    note_text: str,
    given_names: str,
    surname: str,
    all_authors: list[tuple[str, str]] | None = None,
) -> list[str]:
    """
    Extracts the email directly associated with this author in a correspondence note,
    supporting both short inline notes and long postal address blocks (up to 500 chars).
    """
    note_lower = note_text.lower()
    given_parts = tokenize_name(given_names)
    surname_parts = tokenize_name(surname)

    if not given_parts or not surname_parts:
        return []

    first_initial = given_parts[0][0]
    author_patterns = []
    full_given = r"\s+".join(re.escape(p) for p in given_parts)
    full_surname = r"[-\s]+".join(re.escape(p) for p in surname_parts)
    author_patterns.append(rf"\b{full_given}\s+{full_surname}\b")
    author_patterns.append(rf"\b{full_surname}[,\s]+{full_given}\b")

    for s_part in surname_parts:
        author_patterns.append(
            rf"\b{re.escape(first_initial)}\.?\s+{re.escape(s_part)}\b"
        )

    # Check if this note mentions the target author at all
    author_matched = any(re.search(pat, note_lower) for pat in author_patterns)
    if not author_matched:
        return []

    all_emails_in_note = [e.rstrip(".") for e in re.findall(EMAIL_REGEX, note_text)]
    if not all_emails_in_note:
        return []

    # If the note only has ONE email address and explicitly names this author, return it directly
    if len(set(all_emails_in_note)) == 1:
        return list(set(all_emails_in_note))

    # Build patterns for OTHER co-authors to avoid bleeding across multiple corresponding authors
    other_author_patterns = []
    if all_authors:
        for o_given, o_surname in all_authors:
            if (
                o_given.lower() == given_names.lower()
                and o_surname.lower() == surname.lower()
            ):
                continue
            og = tokenize_name(o_given)
            os_parts = tokenize_name(o_surname)
            if og and os_parts:
                other_author_patterns.append(
                    rf"\b{re.escape(og[0])}\s+{re.escape(os_parts[-1])}\b"
                )
                other_author_patterns.append(
                    rf"\b{re.escape(os_parts[-1])}[,\s]+{re.escape(og[0])}\b"
                )

    matched_emails = []
    for pat in author_patterns:
        for m in re.finditer(pat, note_lower):
            snippet = note_text[m.end() : m.end() + 500]
            snippet = snippet.split(";")[0]

            if other_author_patterns:
                earliest_cut = len(snippet)
                snippet_lower = snippet.lower()
                for op in other_author_patterns:
                    om = re.search(op, snippet_lower)
                    if om and om.start() < earliest_cut:
                        earliest_cut = om.start()
                snippet = snippet[:earliest_cut]

            emails = re.findall(EMAIL_REGEX, snippet)
            if emails:
                matched_emails.extend(e.rstrip(".") for e in emails)

    return matched_emails


def extract_pmc_pub_date(article) -> str:
    """Extracts publication date from PMC <pub-date>."""
    pub_date = (
        article.find(".//front/article-meta/pub-date[@pub-type='epub']")
        or article.find(".//front/article-meta/pub-date[@date-type='pub']")
        or article.find(".//front/article-meta/pub-date")
        or article.find(".//pub-date")
    )
    if pub_date is None:
        return "Unknown Date"

    year = pub_date.findtext("year", "").strip()
    month = pub_date.findtext("month", "").strip()
    day = pub_date.findtext("day", "").strip()

    if month.isdigit():
        month = month.zfill(2)
    if day.isdigit():
        day = day.zfill(2)

    parts = [p for p in (year, month, day) if p]
    return "-".join(parts) if parts else "Unknown Date"


def extract_pmc_identifiers(article) -> tuple[str, str, str]:
    """Reads canonical identifiers strictly from <front><article-meta>."""
    article_meta = article.find(".//front/article-meta")
    if article_meta is None:
        return "Unknown", "Unavailable", ""

    pmc_num = ""
    for pub_type in ("pmcid", "pmc", "pmc-uid"):
        el = article_meta.find(f"./article-id[@pub-id-type='{pub_type}']")
        if el is not None and el.text:
            pmc_num = el.text.replace("PMC", "").strip()
            break

    pmid_el = article_meta.find("./article-id[@pub-id-type='pmid']")
    pmid = pmid_el.text.strip() if (pmid_el is not None and pmid_el.text) else ""

    doi_el = article_meta.find("./article-id[@pub-id-type='doi']")
    doi = doi_el.text.strip().lower() if (doi_el is not None and doi_el.text) else ""

    if pmc_num:
        pmc_id = f"PMC{pmc_num}"
        pub_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc_id}/"
        canonical_key = f"pmid:{pmid}" if pmid else (f"doi:{doi}" if doi else f"pmc:{pmc_id}")
        return pmc_id, pub_url, canonical_key

    if pmid:
        return f"PMID:{pmid}", f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", f"pmid:{pmid}"

    if doi:
        return f"DOI:{doi}", f"https://doi.org/{doi}", f"doi:{doi}"

    return "Unknown", "Unavailable", ""


def extract_pubmed_pub_date(pubmed_article) -> str:
    """Extracts publication date from PubMed <ArticleDate> or <JournalIssue><PubDate>."""
    month_map = {
        "jan": "01", "feb": "02", "mar": "03", "apr": "04",
        "may": "05", "jun": "06", "jul": "07", "aug": "08",
        "sep": "09", "oct": "10", "nov": "11", "dec": "12",
    }

    art_date = pubmed_article.find(".//Article/ArticleDate")
    if art_date is not None:
        y = art_date.findtext("Year", "").strip()
        m = art_date.findtext("Month", "").strip().zfill(2)
        d = art_date.findtext("Day", "").strip().zfill(2)
        parts = [p for p in (y, m, d) if p]
        if parts:
            return "-".join(parts)

    pub_date = pubmed_article.find(".//Journal/JournalIssue/PubDate")
    if pub_date is not None:
        y = pub_date.findtext("Year", "").strip()
        m_raw = pub_date.findtext("Month", "").strip()
        d = pub_date.findtext("Day", "").strip()
        if m_raw.isdigit():
            m = m_raw.zfill(2)
        else:
            m = month_map.get(m_raw[:3].lower(), m_raw)
        if d.isdigit():
            d = d.zfill(2)
        parts = [p for p in (y, m, d) if p]
        if parts:
            return "-".join(parts)

    return "Unknown Date"


def fetch_ids_tiered(db: str, author_name: str, affiliation: str | None, max_papers: int, has_api_key: bool) -> list[str]:
    """
    Runs tiered esearch queries (Full Name -> Initial -> Broad) and merges IDs
    so exact full-name hits are never crowded out by common-surname initial hits.
    """
    queries = build_ncbi_queries(author_name, affiliation)
    collected_ids: list[str] = []
    seen_ids: set[str] = set()

    for idx, (_label, query_str) in enumerate(queries):
        # Skip Broad Text fallback if we already found author-field hits
        if idx == len(queries) - 1 and len(queries) > 1 and collected_ids:
            break

        h = throttled_entrez_call(
            Entrez.esearch, has_api_key=has_api_key, db=db, term=query_str, retmax=max_papers
        )
        res = Entrez.read(h)
        h.close()

        for doc_id in res.get("IdList", []):
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                collected_ids.append(doc_id)

        if len(collected_ids) >= max_papers:
            break

    return collected_ids[:max_papers]


def search_pmc(
    author_name: str, affiliation: str | None, max_papers: int, has_api_key: bool
) -> list[dict]:
    """Searches PubMed Central (db='pmc') and extracts author-specific emails and affiliations."""
    pmc_ids = fetch_ids_tiered("pmc", author_name, affiliation, max_papers, has_api_key)
    if not pmc_ids:
        return []

    records = []
    batch_size = 50
    for start in range(0, len(pmc_ids), batch_size):
        batch_ids = pmc_ids[start : start + batch_size]
        fetch_handle = throttled_entrez_call(
            Entrez.efetch, has_api_key=has_api_key, db="pmc", id=batch_ids, retmode="xml"
        )
        xml_data = fetch_handle.read()
        fetch_handle.close()

        root = ET.fromstring(xml_data)

        for article in root.findall(".//article"):
            record_id, pub_url, canonical_key = extract_pmc_identifiers(article)
            pub_date = extract_pmc_pub_date(article)
            title_el = article.find(".//front/article-meta/title-group/article-title")
            if title_el is None:
                title_el = article.find(".//article-title")
            title = clean_itertext(title_el) if title_el is not None else "Unknown Title"

            id_elem_map = {}
            aff_authors_map = {}
            claimed_corresp_ids = set()

            for elem in article.findall(".//*[@id]"):
                id_elem_map[elem.attrib["id"]] = elem

            all_contribs = article.findall(".//contrib[@contrib-type='author']")
            all_authors_list: list[tuple[str, str]] = []
            for c in all_contribs:
                s_el = c.find(".//surname")
                g_el = c.find(".//given-names")
                s_txt = s_el.text.strip() if (s_el is not None and s_el.text) else ""
                g_txt = g_el.text.strip() if (g_el is not None and g_el.text) else ""
                all_authors_list.append((g_txt, s_txt))
                for xref in c.findall(".//xref"):
                    rid_attr = xref.attrib.get("rid", "")
                    ref_type = xref.attrib.get("ref-type", "")
                    for single_rid in rid_attr.split():
                        if ref_type == "aff" or (
                            single_rid in id_elem_map and id_elem_map[single_rid].tag == "aff"
                        ):
                            aff_authors_map.setdefault(single_rid, []).append((g_txt, s_txt))
                        if ref_type == "corresp" or (
                            single_rid in id_elem_map
                            and id_elem_map[single_rid].tag in ("corresp", "fn")
                        ):
                            claimed_corresp_ids.add(single_rid)

            all_corresp_notes = (
                article.findall(".//corresp")
                + article.findall(".//author-notes//fn")
                + article.findall(".//fn[@fn-type='corresp']")
            )
            unclaimed_notes = [
                n for n in all_corresp_notes if n.attrib.get("id") not in claimed_corresp_ids
            ]

            for contrib in all_contribs:
                surname_el = contrib.find(".//surname")
                given_el = contrib.find(".//given-names")
                surname = (
                    surname_el.text.strip()
                    if (surname_el is not None and surname_el.text)
                    else ""
                )
                given_names = (
                    given_el.text.strip()
                    if (given_el is not None and given_el.text)
                    else ""
                )

                if not is_name_match(author_name, given_names, surname):
                    continue

                aff_elements = []
                corresp_elements = [contrib]

                for xref in contrib.findall(".//xref"):
                    rid = xref.attrib.get("rid", "")
                    for single_rid in rid.split():
                        target_el = id_elem_map.get(single_rid)
                        if target_el is None:
                            continue
                        if target_el.tag == "aff":
                            aff_elements.append((single_rid, target_el))
                        else:
                            corresp_elements.append(target_el)

                # Extract clean author affiliation text
                aff_texts = [clean_itertext(e) for _, e in aff_elements if clean_itertext(e)]
                for inline_aff in contrib.findall(".//aff"):
                    t = clean_itertext(inline_aff)
                    if t and t not in aff_texts:
                        aff_texts.append(t)
                author_affiliation = "; ".join(aff_texts) if aff_texts else "Not listed"

                all_linked_text = " ".join(
                    clean_itertext(el)
                    for el in ([contrib] + [e for _, e in aff_elements] + corresp_elements)
                )
                if affiliation and affiliation.lower() not in all_linked_text.lower():
                    continue

                author_emails = set()

                for el in corresp_elements:
                    for email_tag in el.findall(".//email"):
                        if email_tag.text:
                            author_emails.add(email_tag.text.strip().rstrip("."))

                if not author_emails:
                    corresp_text = " ".join(clean_itertext(el) for el in corresp_elements)
                    for match in re.findall(EMAIL_REGEX, corresp_text):
                        author_emails.add(match.rstrip("."))

                if not author_emails:
                    for aff_rid, aff_el in aff_elements:
                        aff_text = clean_itertext(aff_el)
                        coauthors_in_aff = aff_authors_map.get(aff_rid, [])
                        for e in extract_email_from_shared_aff(
                            aff_text, given_names, surname, coauthors_in_aff
                        ):
                            author_emails.add(e)

                if not author_emails:
                    for note in unclaimed_notes:
                        note_text = clean_itertext(note)
                        for e in extract_author_email_from_note(
                            note_text, given_names, surname, all_authors_list
                        ):
                            author_emails.add(e)

                for clean_email in author_emails:
                    records.append(
                        {
                            "source": "PMC",
                            "author": f"{given_names} {surname}".strip(),
                            "affiliation": author_affiliation,
                            "email": clean_email.lower(),
                            "date": pub_date,
                            "record_id": record_id,
                            "title": title,
                            "url": pub_url,
                            "canonical_key": canonical_key or f"title:{title.lower()}",
                        }
                    )

    return records


def search_pubmed(
    author_name: str, affiliation: str | None, max_papers: int, has_api_key: bool
) -> list[dict]:
    """Searches PubMed (db='pubmed') and extracts emails and affiliations from <AffiliationInfo>."""
    pmids = fetch_ids_tiered("pubmed", author_name, affiliation, max_papers, has_api_key)
    if not pmids:
        return []

    records = []
    batch_size = 50
    for start in range(0, len(pmids), batch_size):
        batch_ids = pmids[start : start + batch_size]
        fetch_handle = throttled_entrez_call(
            Entrez.efetch, has_api_key=has_api_key, db="pubmed", id=batch_ids, retmode="xml"
        )
        xml_data = fetch_handle.read()
        fetch_handle.close()

        root = ET.fromstring(xml_data)

        for pubmed_article in root.findall(".//PubmedArticle"):
            pmid_el = pubmed_article.find(".//MedlineCitation/PMID")
            pmid = pmid_el.text.strip() if (pmid_el is not None and pmid_el.text) else ""
            record_id = f"PMID:{pmid}" if pmid else "Unknown"
            pub_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "Unavailable"

            doi = ""
            for aid in pubmed_article.findall(".//PubmedData/ArticleIdList/ArticleId"):
                if aid.attrib.get("IdType") == "doi" and aid.text:
                    doi = aid.text.strip().lower()
                    break

            canonical_key = f"pmid:{pmid}" if pmid else (f"doi:{doi}" if doi else "")
            pub_date = extract_pubmed_pub_date(pubmed_article)

            title_el = pubmed_article.find(".//Article/ArticleTitle")
            title = clean_itertext(title_el) if title_el is not None else "Unknown Title"

            for author_el in pubmed_article.findall(".//Article/AuthorList/Author"):
                last_name = author_el.findtext("LastName", "").strip()
                fore_name = author_el.findtext("ForeName", "").strip()

                if not is_name_match(author_name, fore_name, last_name):
                    continue

                aff_texts = [
                    clean_itertext(aff_el)
                    for aff_el in author_el.findall(".//AffiliationInfo/Affiliation")
                    if clean_itertext(aff_el)
                ]
                combined_aff = " ".join(aff_texts)
                author_affiliation = "; ".join(aff_texts) if aff_texts else "Not listed"

                if affiliation and affiliation.lower() not in combined_aff.lower():
                    continue

                author_emails = {
                    m.rstrip(".") for m in re.findall(EMAIL_REGEX, combined_aff)
                }

                for clean_email in author_emails:
                    records.append(
                        {
                            "source": "PubMed",
                            "author": f"{fore_name} {last_name}".strip(),
                            "affiliation": author_affiliation,
                            "email": clean_email.lower(),
                            "date": pub_date,
                            "record_id": record_id,
                            "title": title,
                            "url": pub_url,
                            "canonical_key": canonical_key or f"title:{title.lower()}",
                        }
                    )

    return records


@st.cache_data(ttl=3600, show_spinner=False)
def run_combined_search(
    author_name: str, affiliation: str | None, max_papers: int, has_api_key: bool
) -> list[dict]:
    """Queries both PMC and PubMed and deduplicates results by (article, email)."""
    pmc_records = search_pmc(author_name, affiliation, max_papers, has_api_key)
    pubmed_records = search_pubmed(author_name, affiliation, max_papers, has_api_key)

    merged: dict[tuple[str, str], dict] = {}
    for rec in pmc_records + pubmed_records:
        key = (rec["canonical_key"], rec["email"])
        if key not in merged:
            merged[key] = rec
        else:
            existing = merged[key]
            if existing["source"] == "PubMed" and rec["source"] == "PMC":
                merged[key] = rec
            if (
                existing.get("affiliation", "Not listed") == "Not listed"
                and rec.get("affiliation", "Not listed") != "Not listed"
            ):
                merged[key]["affiliation"] = rec["affiliation"]

    results = list(merged.values())
    results.sort(key=lambda r: r["date"], reverse=True)
    return results


def records_to_csv_bytes(records: list[dict]) -> bytes:
    """Serializes matched records to UTF-8 CSV without external dependencies."""
    output = io.StringIO()
    fieldnames = ["author", "email", "affiliation", "date", "source", "record_id", "title", "url"]
    writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(records)
    return output.getvalue().encode("utf-8")


# --- UI Layout ---
ncbi_email, has_api_key = configure_entrez()

st.title("🔬 PubMed & PMC Author Email Finder")
st.caption(
    "Searches both PubMed and PubMed Central (PMC) for verified contributor email addresses."
)

with st.form("search_form"):
    col1, col2 = st.columns([2, 2])
    with col1:
        author_input = st.text_input(
            "Author Name *",
            placeholder="e.g., Hirofumi Hashimoto or Tomomi Shijo",
        )
    with col2:
        affiliation_input = st.text_input(
            "Affiliation / Institution (Optional)",
            placeholder="e.g., Tohoku University or Osaka Metropolitan",
        )

    max_papers_input = st.slider(
        "Max articles per database (PubMed & PMC)",
        min_value=10,
        max_value=200,
        value=100,
        step=10,
    )

    submitted = st.form_submit_button("Search", type="primary", use_container_width=True)

if submitted:
    clean_author = author_input.strip()
    clean_aff = affiliation_input.strip() or None

    if not clean_author:
        st.warning("Please enter an author name before searching.")
    else:
        with st.spinner(f"Searching PubMed & PMC for **{clean_author}**..."):
            try:
                results = run_combined_search(
                    clean_author, clean_aff, max_papers_input, has_api_key
                )
            except Exception as exc:
                st.error(f"NCBI API request failed: {exc}")
                results = []

        if not results:
            st.info(
                f"No email addresses linked specifically to **{clean_author}** were found."
            )
        else:
            unique_emails = sorted({r["email"] for r in results})

            m1, m2 = st.columns(2)
            m1.metric("Unique Emails Found", len(unique_emails))
            m2.metric("Matching Publications", len(results))

            st.subheader("Unique Email Addresses")
            st.code("\n".join(unique_emails), language="text")

            st.subheader("Publication Details")
            display_rows = [
                {
                    "Author": r["author"],
                    "Email": r["email"],
                    "Affiliation": r["affiliation"],
                    "Date": r["date"],
                    "Source": r["source"],
                    "ID": r["record_id"],
                    "Paper": r["title"],
                    "URL": r["url"],
                }
                for r in results
            ]

            st.dataframe(
                display_rows,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "URL": st.column_config.LinkColumn("Article Link", display_text="Open"),
                },
            )

            csv_bytes = records_to_csv_bytes(results)
            safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", clean_author.lower()).strip("_")
            st.download_button(
                label="Download Results as CSV",
                data=csv_bytes,
                file_name=f"{safe_slug}_emails.csv",
                mime="text/csv",
            )
