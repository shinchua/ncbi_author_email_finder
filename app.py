import csv
import io
import os
import re
import threading
import time
import urllib.error
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import streamlit as st
from Bio import Entrez

# ---------------------------------------------------------------------------
# Configuration & Thread-Safe Rate Limiter for NCBI E-utilities
# ---------------------------------------------------------------------------
DEFAULT_EMAIL = "shinasuka.net@gmail.com"
BATCH_SIZE = 50
MAX_RETRIES = 3

_rate_lock = threading.Lock()
_last_request_ts = 0.0


def configure_entrez() -> Tuple[str, bool]:
    """Configures Entrez.email and optional Entrez.api_key from Streamlit secrets or env."""
    email = DEFAULT_EMAIL
    api_key = ""

    try:
        if "NCBI_EMAIL" in st.secrets and str(st.secrets["NCBI_EMAIL"]).strip():
            email = str(st.secrets["NCBI_EMAIL"]).strip()
        if "NCBI_API_KEY" in st.secrets and str(st.secrets["NCBI_API_KEY"]).strip():
            api_key = str(st.secrets["NCBI_API_KEY"]).strip()
    except Exception:
        pass

    email = os.getenv("NCBI_EMAIL", email).strip()
    api_key = os.getenv("NCBI_API_KEY", api_key).strip()

    Entrez.email = email
    if api_key:
        Entrez.api_key = api_key
        return email, True
    return email, False


def throttled_entrez_call(func, *args, **kwargs):
    """
    Executes an Entrez call with global rate-limiting and exponential backoff.
    NCBI limits: 3 req/sec without API key, 10 req/sec with API key.
    """
    _, has_api_key = configure_entrez()
    min_interval = (1.0 / 8.5) if has_api_key else (1.0 / 2.5)

    for attempt in range(MAX_RETRIES):
        with _rate_lock:
            global _last_request_ts
            now = time.monotonic()
            wait_time = min_interval - (now - _last_request_ts)
            if wait_time > 0:
                time.sleep(wait_time)
            _last_request_ts = time.monotonic()

        try:
            return func(*args, **kwargs)
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES - 1:
                time.sleep(1.5 * (2 ** attempt))
                continue
            raise
        except Exception:
            if attempt < MAX_RETRIES - 1:
                time.sleep(1.0 * (2 ** attempt))
                continue
            raise


# ---------------------------------------------------------------------------
# Text & Name Normalization Helpers
# ---------------------------------------------------------------------------
EMAIL_REGEX = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"


def clean_itertext(elem: Optional[ET.Element]) -> str:
    """Joins XML text nodes with spaces so adjacent tags do not merge."""
    if elem is None:
        return ""
    return " ".join(t.strip() for t in elem.itertext() if t.strip())


def tokenize_name(name_str: str) -> List[str]:
    """Splits names on spaces, commas, and hyphens into lowercase tokens."""
    return [
        part
        for part in re.split(r"[\s,-]+", name_str.lower().strip())
        if part
    ]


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


def build_author_initials_set(given_names: str, surname: str) -> set:
    """Builds possible initial strings for an author, e.g. {'rt', 'ryt'}."""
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


def normalize_email(raw_email: str) -> str:
    """Cleans trailing punctuation from extracted email addresses."""
    return raw_email.strip().rstrip(".,;:)")


# ---------------------------------------------------------------------------
# Tiered Query Builders (Full Name Priority -> Initials Fallback)
# ---------------------------------------------------------------------------
def build_tiered_queries(author_name: str, affiliation: Optional[str] = None) -> List[str]:
    """
    Returns ordered search queries prioritizing full given name + surname first
    so common surnames with shared initials do not crowd out exact matches.
    """
    tokens = [part for part in re.split(r"[\s,-]+", author_name.strip()) if part]
    aff_clause = f" AND {affiliation.strip()}[Affiliation]" if affiliation else ""

    if len(tokens) < 2:
        return [f"{author_name.strip()}[Author]{aff_clause}"]

    first_token = tokens[0]
    surname_token = tokens[-1]
    first_initial = first_token[0]

    tier_1_full = (
        f'("{first_token} {surname_token}"[Author] OR '
        f'({first_token}[Author] AND {surname_token}[Author])){aff_clause}'
    )
    tier_2_initials = (
        f"({surname_token} {first_initial}[Author] OR "
        f'"{surname_token} {first_initial}"[Author]){aff_clause}'
    )
    tier_3_broad = (
        "(" + " AND ".join(f'"{tok}"' for tok in tokens) + f"){aff_clause}"
    )

    queries = []
    for q in (tier_1_full, tier_2_initials, tier_3_broad):
        if q not in queries:
            queries.append(q)
    return queries


def fetch_ids_tiered(db: str, author_name: str, affiliation: Optional[str], max_papers: int) -> List[str]:
    """Runs Tier 1 (full name) first; falls back to Tier 2/3 if fewer hits are found."""
    queries = build_tiered_queries(author_name, affiliation)
    collected_ids: List[str] = []
    seen_ids = set()

    for idx, query in enumerate(queries):
        handle = throttled_entrez_call(
            Entrez.esearch, db=db, term=query, retmax=max_papers, sort="relevance"
        )
        res = Entrez.read(handle)
        handle.close()

        for rec_id in res.get("IdList", []):
            if rec_id not in seen_ids:
                seen_ids.add(rec_id)
                collected_ids.append(rec_id)

        # If Tier 1 (full name) already returned a strong set of articles, stop here
        if idx == 0 and len(collected_ids) >= min(max_papers, 25):
            break
        if len(collected_ids) >= max_papers:
            break

    return collected_ids[:max_papers]


# ---------------------------------------------------------------------------
# PMC Parsing Helpers
# ---------------------------------------------------------------------------
def extract_pmc_pub_date(article: ET.Element) -> str:
    pub_date = (
        article.find(".//pub-date[@pub-type='epub']")
        or article.find(".//pub-date[@date-type='pub']")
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


def extract_pmc_identifiers(article: ET.Element) -> Tuple[str, str, str]:
    """Extracts canonical ID, primary URL, and dedup key directly from <article-meta>."""
    article_meta = article.find(".//front/article-meta")
    if article_meta is None:
        return "Unknown", "Unavailable", ""

    pmc_val = ""
    for pub_type in ("pmcid", "pmc", "pmc-uid"):
        el = article_meta.find(f"./article-id[@pub-id-type='{pub_type}']")
        if el is not None and el.text and el.text.strip():
            pmc_val = el.text.replace("PMC", "").strip()
            break

    pmid_el = article_meta.find("./article-id[@pub-id-type='pmid']")
    pmid_val = pmid_el.text.strip() if (pmid_el is not None and pmid_el.text) else ""

    doi_el = article_meta.find("./article-id[@pub-id-type='doi']")
    doi_val = doi_el.text.strip().lower() if (doi_el is not None and doi_el.text) else ""

    if pmc_val:
        pmc_id = f"PMC{pmc_val}"
        url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc_id}/"
    elif pmid_val:
        pmc_id = f"PMID:{pmid_val}"
        url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid_val}/"
    elif doi_val:
        pmc_id = f"DOI:{doi_val}"
        url = f"https://doi.org/{doi_val}"
    else:
        pmc_id = "Unknown"
        url = "Unavailable"

    dedup_key = f"pmid:{pmid_val}" if pmid_val else (f"doi:{doi_val}" if doi_val else f"pmc:{pmc_val}")
    return pmc_id, url, dedup_key


def extract_email_from_shared_aff(
    aff_text: str, given_names: str, surname: str, all_authors_in_aff: List[Tuple[str, str]]
) -> List[str]:
    target_initials = build_author_initials_set(given_names, surname)
    if not target_initials:
        return []

    coauthor_initials = set()
    for other_given, other_surname in all_authors_in_aff:
        if other_given.lower() == given_names.lower() and other_surname.lower() == surname.lower():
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
            matched.append(normalize_email(email_match))
    return matched


def extract_author_email_from_note(
    note_text: str, given_names: str, surname: str, all_coauthors: List[Tuple[str, str]]
) -> List[str]:
    """
    Extracts emails associated with the target author in an unclaimed correspondence note,
    supporting single-author notes as well as long postal-address blocks (up to 500 chars).
    """
    note_lower = note_text.lower()
    given_parts = tokenize_name(given_names)
    surname_parts = tokenize_name(surname)
    if not given_parts or not surname_parts:
        return []

    first_initial = given_parts[0][0]
    full_given = r"\s+".join(re.escape(p) for p in given_parts)
    full_surname = r"[-\s]+".join(re.escape(p) for p in surname_parts)

    author_patterns = [
        rf"\b{full_given}\s+{full_surname}\b",
        rf"\b{full_surname}[,\s]+{full_given}\b",
    ]
    for s_part in surname_parts:
        author_patterns.append(rf"\b{re.escape(first_initial)}\.?\s+{re.escape(s_part)}\b")

    name_matches = []
    for pat in author_patterns:
        for m in re.finditer(pat, note_lower):
            name_matches.append(m)

    if not name_matches:
        return []

    all_emails_in_note = [normalize_email(e) for e in re.findall(EMAIL_REGEX, note_text)]
    if len(all_emails_in_note) == 1:
        return all_emails_in_note

    # Build patterns for other coauthors to avoid bleeding across entries
    other_author_regexes = []
    for o_given, o_surname in all_coauthors:
        if o_given.lower() == given_names.lower() and o_surname.lower() == surname.lower():
            continue
        og = tokenize_name(o_given)
        os_ = tokenize_name(o_surname)
        if og and os_:
            other_author_regexes.append(
                rf"\b{re.escape(og[0])}[a-z]*\s+{re.escape(os_[-1])}\b"
            )

    matched_emails = []
    for m in name_matches:
        snippet = note_text[m.end() : m.end() + 500]
        snippet = snippet.split(";")[0]
        for o_pat in other_author_regexes:
            o_match = re.search(o_pat, snippet.lower())
            if o_match:
                snippet = snippet[: o_match.start()]
        for e in re.findall(EMAIL_REGEX, snippet):
            matched_emails.append(normalize_email(e))

    return matched_emails


def search_pmc(author_name: str, affiliation: Optional[str], max_papers: int) -> List[Dict[str, str]]:
    pmc_ids = fetch_ids_tiered("pmc", author_name, affiliation, max_papers)
    if not pmc_ids:
        return []

    results: List[Dict[str, str]] = []
    for i in range(0, len(pmc_ids), BATCH_SIZE):
        batch = pmc_ids[i : i + BATCH_SIZE]
        fetch_handle = throttled_entrez_call(Entrez.efetch, db="pmc", id=batch, retmode="xml")
        xml_data = fetch_handle.read()
        fetch_handle.close()

        root = ET.fromstring(xml_data)
        for article in root.findall(".//article"):
            record_id, pub_url, dedup_key = extract_pmc_identifiers(article)
            pub_date = extract_pmc_pub_date(article)
            title_el = article.find(".//article-title")
            title = clean_itertext(title_el) or "Unknown Title"

            id_elem_map: Dict[str, ET.Element] = {}
            aff_authors_map: Dict[str, List[Tuple[str, str]]] = {}
            claimed_corresp_ids = set()

            for elem in article.findall(".//*[@id]"):
                id_elem_map[elem.attrib["id"]] = elem

            all_contribs = article.findall(".//contrib[@contrib-type='author']")
            all_coauthors: List[Tuple[str, str]] = []
            for c in all_contribs:
                s_el = c.find(".//surname")
                g_el = c.find(".//given-names")
                s_txt = s_el.text.strip() if (s_el is not None and s_el.text) else ""
                g_txt = g_el.text.strip() if (g_el is not None and g_el.text) else ""
                all_coauthors.append((g_txt, s_txt))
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
                surname = surname_el.text.strip() if (surname_el is not None and surname_el.text) else ""
                given_names = given_el.text.strip() if (given_el is not None and given_el.text) else ""

                if not is_name_match(author_name, given_names, surname):
                    continue

                aff_elements: List[Tuple[str, ET.Element]] = []
                corresp_elements: List[ET.Element] = [contrib]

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

                # Extract author affiliations
                aff_texts = [clean_itertext(el) for _, el in aff_elements if clean_itertext(el)]
                if not aff_texts:
                    for inline_aff in contrib.findall(".//aff"):
                        txt = clean_itertext(inline_aff)
                        if txt:
                            aff_texts.append(txt)
                author_affiliation = "; ".join(dict.fromkeys(aff_texts)) if aff_texts else "Not listed"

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
                            author_emails.add(normalize_email(email_tag.text))

                if not author_emails:
                    corresp_text = " ".join(clean_itertext(el) for el in corresp_elements)
                    for match in re.findall(EMAIL_REGEX, corresp_text):
                        author_emails.add(normalize_email(match))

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
                            note_text, given_names, surname, all_coauthors
                        ):
                            author_emails.add(e)

                for clean_email in sorted(author_emails):
                    results.append(
                        {
                            "Author": f"{given_names} {surname}".strip(),
                            "Email": clean_email,
                            "Affiliation": author_affiliation,
                            "Date": pub_date,
                            "Source": "PMC",
                            "Record ID": record_id,
                            "Paper": title,
                            "URL": pub_url,
                            "_dedup": f"{dedup_key}|{clean_email.lower()}",
                        }
                    )

    return results


# ---------------------------------------------------------------------------
# PubMed Parsing Helpers (Captures Elsevier/Subscription Articles)
# ---------------------------------------------------------------------------
def extract_pubmed_pub_date(article: ET.Element) -> str:
    pub_date = (
        article.find(".//ArticleDate[@DateType='Electronic']")
        or article.find(".//Journal/JournalIssue/PubDate")
    )
    if pub_date is None:
        return "Unknown Date"

    year = pub_date.findtext("Year", "").strip()
    month = pub_date.findtext("Month", "").strip()
    day = pub_date.findtext("Day", "").strip()

    month_map = {
        "jan": "01", "feb": "02", "mar": "03", "apr": "04",
        "may": "05", "jun": "06", "jul": "07", "aug": "08",
        "sep": "09", "oct": "10", "nov": "11", "dec": "12",
    }
    if month.lower()[:3] in month_map:
        month = month_map[month.lower()[:3]]
    elif month.isdigit():
        month = month.zfill(2)

    if day.isdigit():
        day = day.zfill(2)

    parts = [p for p in (year, month, day) if p]
    return "-".join(parts) if parts else "Unknown Date"


def search_pubmed(author_name: str, affiliation: Optional[str], max_papers: int) -> List[Dict[str, str]]:
    pmids = fetch_ids_tiered("pubmed", author_name, affiliation, max_papers)
    if not pmids:
        return []

    results: List[Dict[str, str]] = []
    for i in range(0, len(pmids), BATCH_SIZE):
        batch = pmids[i : i + BATCH_SIZE]
        fetch_handle = throttled_entrez_call(Entrez.efetch, db="pubmed", id=batch, retmode="xml")
        xml_data = fetch_handle.read()
        fetch_handle.close()

        root = ET.fromstring(xml_data)
        for pubmed_article in root.findall(".//PubmedArticle"):
            pmid_el = pubmed_article.find(".//MedlineCitation/PMID")
            pmid_val = pmid_el.text.strip() if (pmid_el is not None and pmid_el.text) else ""

            pmc_val = ""
            doi_val = ""
            for aid in pubmed_article.findall(".//PubmedData/ArticleIdList/ArticleId"):
                id_type = aid.attrib.get("IdType", "")
                if id_type == "pmc" and aid.text:
                    pmc_val = aid.text.replace("PMC", "").strip()
                elif id_type == "doi" and aid.text:
                    doi_val = aid.text.strip().lower()

            if pmid_val:
                record_id = f"PMID:{pmid_val}"
                pub_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid_val}/"
            elif pmc_val:
                record_id = f"PMC{pmc_val}"
                pub_url = f"https://pmc.ncbi.nlm.nih.gov/articles/PMC{pmc_val}/"
            elif doi_val:
                record_id = f"DOI:{doi_val}"
                pub_url = f"https://doi.org/{doi_val}"
            else:
                record_id = "Unknown"
                pub_url = "Unavailable"

            dedup_key = f"pmid:{pmid_val}" if pmid_val else (f"doi:{doi_val}" if doi_val else f"pmc:{pmc_val}")
            pub_date = extract_pubmed_pub_date(pubmed_article)
            title_el = pubmed_article.find(".//ArticleTitle")
            title = clean_itertext(title_el) or "Unknown Title"

            for author_el in pubmed_article.findall(".//AuthorList/Author"):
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
                if affiliation and affiliation.lower() not in combined_aff.lower():
                    continue

                author_affiliation = "; ".join(dict.fromkeys(aff_texts)) if aff_texts else "Not listed"

                author_emails = set()
                for aff_text in aff_texts:
                    for match in re.findall(EMAIL_REGEX, aff_text):
                        author_emails.add(normalize_email(match))

                for clean_email in sorted(author_emails):
                    results.append(
                        {
                            "Author": f"{fore_name} {last_name}".strip(),
                            "Email": clean_email,
                            "Affiliation": author_affiliation,
                            "Date": pub_date,
                            "Source": "PubMed",
                            "Record ID": record_id,
                            "Paper": title,
                            "URL": pub_url,
                            "_dedup": f"{dedup_key}|{clean_email.lower()}",
                        }
                    )

    return results


# ---------------------------------------------------------------------------
# Cached Combined Search Orchestrator
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def run_combined_search(
    author_name: str, affiliation: str, max_papers: int
) -> List[Dict[str, str]]:
    aff_arg = affiliation.strip() if affiliation.strip() else None
    pmc_hits = search_pmc(author_name.strip(), aff_arg, max_papers)
    pubmed_hits = search_pubmed(author_name.strip(), aff_arg, max_papers)

    merged: List[Dict[str, str]] = []
    seen = set()

    for row in pmc_hits + pubmed_hits:
        key = row.pop("_dedup", "")
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        merged.append(row)

    merged.sort(key=lambda r: r.get("Date", ""), reverse=True)
    return merged


# ---------------------------------------------------------------------------
# Streamlit Web UI
# ---------------------------------------------------------------------------
def clear_inputs() -> None:
    """Callback to reset all user input fields."""
    st.session_state["author_input"] = ""
    st.session_state["affiliation_input"] = ""
    st.session_state["max_papers_input"] = 100


def main() -> None:
    st.set_page_config(
        page_title="NCBI Author Email Finder",
        page_icon="🔬",
        layout="wide",
    )

    st.title("🔬 NCBI Author Email Finder")
    st.caption(
        "Searches both **PubMed** and **PubMed Central (PMC)** using full-name priority matching "
        "to locate verified corresponding author emails and affiliations."
    )

    if "author_input" not in st.session_state:
        st.session_state["author_input"] = ""
    if "affiliation_input" not in st.session_state:
        st.session_state["affiliation_input"] = ""
    if "max_papers_input" not in st.session_state:
        st.session_state["max_papers_input"] = 100

    with st.form("search_form"):
        col1, col2 = st.columns([2, 2])
        with col1:
            author_name = st.text_input(
                "Author Name *",
                key="author_input",
                placeholder="e.g., Hirofumi Hashimoto or Tomomi Shijo",
            )
        with col2:
            affiliation = st.text_input(
                "Affiliation / Institution (Optional)",
                key="affiliation_input",
                placeholder="e.g., Tohoku University or Aichi Cancer Center",
            )

        max_papers = st.slider(
            "Max articles per database (PubMed & PMC)",
            min_value=20,
            max_value=250,
            step=10,
            key="max_papers_input",
        )

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            submitted = st.form_submit_button(
                "Search", type="primary", use_container_width=True
            )
        with btn_col2:
            cleared = st.form_submit_button(
                "Clear",
                type="secondary",
                use_container_width=True,
                on_click=clear_inputs,
            )

    if cleared:
        st.rerun()

    if submitted:
        if not author_name.strip():
            st.warning("Please enter an author name before searching.")
            return

        with st.spinner(f"Searching PubMed & PMC for '{author_name.strip()}'..."):
            try:
                rows = run_combined_search(author_name, affiliation, max_papers)
            except Exception as exc:
                st.error(f"NCBI API request failed: {exc}")
                return

        if not rows:
            st.info(
                f"No email addresses linked specifically to **{author_name.strip()}** were found."
            )
            return

        unique_emails = sorted({r["Email"] for r in rows})

        m1, m2 = st.columns(2)
        m1.metric("Unique Email(s) Found", len(unique_emails))
        m2.metric("Matching Publications", len(rows))

        st.subheader("Unique Emails")
        st.code("\n".join(unique_emails), language="text")

        st.subheader("Publication Matches")
        st.dataframe(
            rows,
            use_container_width=True,
            hide_index=True,
            column_config={
                "URL": st.column_config.LinkColumn("Article URL", display_text="Open Article"),
            },
        )

        csv_buffer = io.StringIO()
        fieldnames = ["Author", "Email", "Affiliation", "Date", "Source", "Record ID", "Paper", "URL"]
        writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

        safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", author_name.strip()).strip("_") or "author"
        st.download_button(
            label="Download Results as CSV",
            data=csv_buffer.getvalue(),
            file_name=f"{safe_slug}_emails.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
