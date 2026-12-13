import csv
import io
import re
import threading
import time
import urllib.error
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple
from urllib.parse import quote_plus

import streamlit as st
from Bio import Entrez

# =====================================================================
# Page & App Configuration
# =====================================================================
st.set_page_config(
    page_title="NCBI Author Email Finder",
    page_icon="🔬",
    layout="wide",
)

EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
SEARCH_COOLDOWN_SECONDS = 1.0


# =====================================================================
# Thread-Safe Global Rate Limiter for Concurrent Streamlit Users
# =====================================================================
class GlobalRateLimiter:
    """Enforces NCBI E-utilities rate limits safely across user sessions."""

    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self.lock = threading.Lock()
        self.last_call = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            elapsed = now - self.last_call
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self.last_call = time.monotonic()


@st.cache_resource
def get_rate_limiter(has_api_key: bool) -> GlobalRateLimiter:
    # NCBI limits: 3 req/sec without API key (use 2.5/s), 10 req/sec with key (use 8.5/s)
    interval = (1.0 / 8.5) if has_api_key else (1.0 / 2.5)
    return GlobalRateLimiter(min_interval=interval)


def configure_entrez() -> Tuple[bool, str]:
    """Load NCBI credentials from st.secrets."""
    email = ""
    api_key = ""
    try:
        email = st.secrets.get("NCBI_EMAIL", "").strip()
        api_key = st.secrets.get("NCBI_API_KEY", "").strip()
    except Exception:
        pass

    if not email:
        return False, ""

    Entrez.email = email
    if api_key:
        Entrez.api_key = api_key
    return True, api_key


def throttled_entrez_call(func, has_api_key: bool, max_retries: int = 3, **kwargs):
    """Execute an Entrez call with global rate limiting and exponential backoff."""
    limiter = get_rate_limiter(has_api_key)
    for attempt in range(max_retries):
        limiter.wait()
        try:
            handle = func(**kwargs)
            data = handle.read()
            handle.close()
            return data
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


# =====================================================================
# Text Normalization & Name Matching Helpers
# =====================================================================
def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def tokenize_name(name: str) -> List[str]:
    clean = re.sub(r"[^\w\s-]", " ", name.lower())
    return [t for t in re.split(r"[\s,-]+", clean) if t]


def is_name_match(query_name: str, surname: str, given_names: str) -> bool:
    """Verify whether a candidate XML author matches the requested author name."""
    q_tokens = tokenize_name(query_name)
    if not q_tokens:
        return False

    s_tokens = tokenize_name(surname)
    g_tokens = tokenize_name(given_names)
    all_author_tokens = s_tokens + g_tokens

    if not all_author_tokens:
        return False

    # Single-token search
    if len(q_tokens) == 1:
        q = q_tokens[0]
        return any(tok == q or (len(q) >= 3 and tok.startswith(q)) for tok in all_author_tokens)

    # Multi-token search: check both "Given ... Surname" and "Surname Given ..." orderings
    q_surname = q_tokens[-1]
    q_given = q_tokens[:-1]

    surname_ok = any(
        tok == q_surname or (len(q_surname) >= 3 and tok.startswith(q_surname))
        for tok in s_tokens
    )
    if not surname_ok and len(q_tokens) == 2:
        # Handle inverted input like "Hashimoto Hirofumi"
        alt_surname = q_tokens[0]
        if any(tok == alt_surname or (len(alt_surname) >= 3 and tok.startswith(alt_surname)) for tok in s_tokens):
            q_surname = alt_surname
            q_given = [q_tokens[1]]
            surname_ok = True

    if not surname_ok:
        return False

    for qg in q_given:
        if len(qg) == 1:
            if not any(gt.startswith(qg) for gt in g_tokens):
                return False
        else:
            if not any(gt == qg or gt.startswith(qg) for gt in g_tokens):
                return False

    return True


def is_affiliation_match(query_aff: str, author_affs: List[str]) -> bool:
    if not query_aff.strip():
        return True
    combined = " ".join(author_affs).lower()
    keywords = [w for w in re.split(r"[^\w]+", query_aff.lower()) if len(w) > 1]
    return all(kw in combined for kw in keywords)


def clean_affiliation_text(raw_aff: str) -> str:
    """Remove leading footnote markers and inline emails from affiliation text."""
    text = normalize_text(raw_aff)
    text = re.sub(r"^[\d*†‡§¶a-zA-Z]?[\s.)]+(?=[A-Z])", "", text)
    text = EMAIL_REGEX.sub("", text)
    text = re.sub(r"(?i)\b(electronic address|e-mail|email)\s*:?\s*[.;,]?", "", text)
    text = re.sub(r"\s*[;,]+\s*$", "", text).strip()
    return normalize_text(text)


# =====================================================================
# Tiered NCBI E-Utilities Query Builders & Fetchers
# =====================================================================
def build_query(db: str, author_name: str, affiliation: str, tier: int) -> str:
    """
    Build tiered search queries:
      Tier 1: Full given name + surname (inverted [fau] for PubMed, exact/prefix for PMC)
      Tier 2: Surname + first initial [Author] (with prefix wildcard for compound surnames)
      Tier 3: Broad text fallback
    """
    tokens = tokenize_name(author_name)
    raw_clean = normalize_text(author_name)

    if tier == 1 and len(tokens) >= 2:
        first_token = tokens[0]
        surname_token = tokens[-1]
        if db == "pubmed":
            author_query = (
                f'("{surname_token}, {first_token}"[fau] OR '
                f'({surname_token}*[fau] AND {first_token}[fau]))'
            )
        else:
            author_query = (
                f'("{first_token} {surname_token}"[Author] OR '
                f'({first_token}[Author] AND {surname_token}*[Author]))'
            )
    elif tier == 2 and len(tokens) >= 2:
        first_initial = tokens[0][0]
        surname_token = tokens[-1]
        author_query = (
            f'({surname_token} {first_initial}[Author] OR '
            f'"{surname_token} {first_initial}"*[Author])'
        )
    elif tier in (1, 2):
        author_query = f"{raw_clean}*[Author]"
    else:
        author_query = " AND ".join(f'"{t}"' for t in tokens) if tokens else f'"{raw_clean}"'

    aff_clean = normalize_text(affiliation)
    if aff_clean:
        return f"({author_query}) AND ({aff_clean}[Affiliation])"
    return author_query


def fetch_ids_tiered(
    db: str,
    author_name: str,
    affiliation: str,
    max_papers: int,
    has_api_key: bool,
) -> List[str]:
    """Run Tier 1 (full name) first, topping up with Tier 2 (initials) and Tier 3 if needed."""
    collected: List[str] = []
    seen = set()

    for tier in (1, 2, 3):
        if len(collected) >= max_papers:
            break
        remaining = max_papers - len(collected)
        term = build_query(db, author_name, affiliation, tier=tier)
        xml_bytes = throttled_entrez_call(
            Entrez.esearch,
            has_api_key=has_api_key,
            db=db,
            term=term,
            retmax=remaining,
            sort="relevance",
        )
        root = ET.fromstring(xml_bytes)
        for id_el in root.findall(".//IdList/Id"):
            if id_el.text and id_el.text not in seen:
                seen.add(id_el.text)
                collected.append(id_el.text)

        # If Tier 1 already returned substantial matches, avoid flooding with noisy initial matches
        if tier == 1 and len(collected) >= min(max_papers, 15):
            break

    return collected[:max_papers]


def fetch_xml_batches(db: str, ids: List[str], has_api_key: bool, batch_size: int = 50) -> List[ET.Element]:
    roots: List[ET.Element] = []
    for i in range(0, len(ids), batch_size):
        chunk = ids[i : i + batch_size]
        xml_bytes = throttled_entrez_call(
            Entrez.efetch,
            has_api_key=has_api_key,
            db=db,
            id=",".join(chunk),
            retmode="xml",
        )
        roots.append(ET.fromstring(xml_bytes))
    return roots


# =====================================================================
# XML Parsers for PubMed and PubMed Central (PMC)
# =====================================================================
def extract_author_email_from_note(
    note_text: str,
    target_surname: str,
    target_given: str,
    coauthors: List[Tuple[str, str]],
) -> List[str]:
    """Extract email(s) belonging specifically to the target author from a correspondence or contributor note."""
    all_emails = EMAIL_REGEX.findall(note_text)
    if not all_emails:
        return []

    full_display = normalize_text(f"{target_given} {target_surname}")
    surname_tokens = tokenize_name(target_surname)
    given_tokens = tokenize_name(target_given)

    author_mentioned = False
    search_patterns: List[str] = []

    if full_display:
        search_patterns.append(re.escape(full_display))
    if surname_tokens and given_tokens:
        s_pat = re.escape(surname_tokens[0])
        g_pat = re.escape(given_tokens[0])
        g_init = re.escape(given_tokens[0][0])
        search_patterns.extend(
            [
                rf"\b{g_pat}\s+(?:[A-Z]\.\s*)?{s_pat}\b",
                rf"\b{s_pat}[,\s]+{g_pat}\b",
                rf"\b{g_init}\.\s*{s_pat}\b",
                rf"\b{s_pat}\s+{g_init}\b",
            ]
        )

    for pat in search_patterns:
        if re.search(pat, note_text, flags=re.IGNORECASE):
            author_mentioned = True
            break

    unique_note_emails = list(dict.fromkeys(all_emails))
    if len(unique_note_emails) == 1 and author_mentioned:
        return unique_note_emails

    coauthor_patterns: List[str] = []
    for co_sur, co_giv in coauthors:
        if co_sur == target_surname and co_giv == target_given:
            continue
        co_full = normalize_text(f"{co_giv} {co_sur}")
        if co_full:
            coauthor_patterns.append(re.escape(co_full))
        co_s = tokenize_name(co_sur)
        co_g = tokenize_name(co_giv)
        if co_s and co_g:
            coauthor_patterns.append(rf"\b{re.escape(co_g[0][0])}\.\s*{re.escape(co_s[0])}\b")
            coauthor_patterns.append(rf"\b{re.escape(co_s[0])}\s+{re.escape(co_g[0][0])}\b")

    matched_emails: List[str] = []
    for pat in search_patterns:
        for m in re.finditer(pat, note_text, flags=re.IGNORECASE):
            window = note_text[m.end() : m.end() + 500]
            semi_idx = window.find(";")
            if semi_idx != -1 and EMAIL_REGEX.search(window[:semi_idx]):
                window = window[:semi_idx]
            earliest_co = len(window)
            for co_pat in coauthor_patterns:
                co_m = re.search(co_pat, window, flags=re.IGNORECASE)
                if co_m and co_m.start() < earliest_co:
                    earliest_co = co_m.start()
            window = window[:earliest_co]
            for em in EMAIL_REGEX.findall(window):
                if em not in matched_emails:
                    matched_emails.append(em)

    return matched_emails


def parse_pubmed_xml(roots: List[ET.Element], query_name: str, query_aff: str) -> List[Dict]:
    records: List[Dict] = []

    for root in roots:
        for article in root.findall(".//PubmedArticle"):
            pmid = normalize_text(article.findtext(".//MedlineCitation/PMID", ""))
            title = (
                normalize_text("".join(article.find(".//ArticleTitle").itertext()))
                if article.find(".//ArticleTitle") is not None
                else ""
            )
            journal = normalize_text(article.findtext(".//Journal/Title", ""))

            pub_year = (
                article.findtext(".//JournalIssue/PubDate/Year")
                or article.findtext(".//ArticleDate/Year")
                or ""
            )
            pub_month = (
                article.findtext(".//JournalIssue/PubDate/Month")
                or article.findtext(".//ArticleDate/Month")
                or ""
            )
            pub_date = normalize_text(f"{pub_year} {pub_month}")

            doi = ""
            pmcid = ""
            for aid in article.findall(".//PubmedData/ArticleIdList/ArticleId"):
                id_type = aid.attrib.get("IdType", "")
                if id_type == "doi" and aid.text:
                    doi = normalize_text(aid.text)
                elif id_type == "pmc" and aid.text:
                    raw_pmc = normalize_text(aid.text).replace("PMC", "").strip()
                    if raw_pmc:
                        pmcid = f"PMC{raw_pmc}"

            url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""
            canonical_key = (
                f"doi:{doi.lower()}"
                if doi
                else (f"pmid:{pmid}" if pmid else f"title:{title.lower()}")
            )

            for author in article.findall(".//AuthorList/Author"):
                surname = normalize_text(author.findtext("LastName", ""))
                given_names = normalize_text(author.findtext("ForeName", ""))
                if not is_name_match(query_name, surname, given_names):
                    continue

                raw_affs = [
                    normalize_text("".join(aff.itertext()))
                    for aff in author.findall(".//AffiliationInfo/Affiliation")
                ]
                if not is_affiliation_match(query_aff, raw_affs):
                    continue

                emails: List[str] = []
                clean_affs: List[str] = []
                for raw_aff in raw_affs:
                    for em in EMAIL_REGEX.findall(raw_aff):
                        if em not in emails:
                            emails.append(em)
                    cleaned = clean_affiliation_text(raw_aff)
                    if cleaned and cleaned not in clean_affs:
                        clean_affs.append(cleaned)

                records.append(
                    {
                        "canonical_key": canonical_key,
                        "source": "PubMed",
                        "author": normalize_text(f"{given_names} {surname}"),
                        "emails": emails,
                        "affiliation": " | ".join(clean_affs),
                        "title": title,
                        "journal": journal,
                        "date": pub_date,
                        "pmid": pmid,
                        "pmcid": pmcid,
                        "doi": doi,
                        "url": url,
                    }
                )

    return records


def parse_pmc_xml(roots: List[ET.Element], query_name: str, query_aff: str) -> List[Dict]:
    records: List[Dict] = []

    for root in roots:
        for article in root.findall(".//article"):
            title_el = article.find(".//front//title-group/article-title")
            title = normalize_text("".join(title_el.itertext())) if title_el is not None else ""
            journal = normalize_text(article.findtext(".//front//journal-title", ""))

            pub_date_el = article.find(".//front//pub-date[@pub-type='epub']") or article.find(".//front//pub-date")
            pub_year = pub_date_el.findtext("year", "") if pub_date_el is not None else ""
            pub_month = pub_date_el.findtext("month", "") if pub_date_el is not None else ""
            pub_date = normalize_text(f"{pub_year} {pub_month}")

            pmid = ""
            pmcid = ""
            doi = ""
            for aid in article.findall(".//front//article-meta/article-id"):
                id_type = aid.attrib.get("pub-id-type", "")
                val = normalize_text(aid.text or "")
                if id_type == "pmid":
                    pmid = val
                elif id_type in ("pmc", "pmcid", "pmc-uid") and val:
                    raw_num = val.replace("PMC", "").strip()
                    pmcid = f"PMC{raw_num}"
                elif id_type == "doi":
                    doi = val

            url = (
                f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
                if pmcid
                else (
                    f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                    if pmid
                    else (f"https://doi.org/{doi}" if doi else "")
                )
            )
            canonical_key = (
                f"doi:{doi.lower()}"
                if doi
                else (
                    f"pmid:{pmid}"
                    if pmid
                    else (f"pmc:{pmcid}" if pmcid else f"title:{title.lower()}")
                )
            )

            aff_map: Dict[str, str] = {}
            for aff_el in article.findall(".//front//aff"):
                aff_id = aff_el.attrib.get("id", "")
                aff_txt = normalize_text("".join(aff_el.itertext()))
                if aff_id:
                    aff_map[aff_id] = aff_txt

            corresp_map: Dict[str, str] = {}
            all_notes: List[str] = []
            seen_notes = set()
            # Include both <front> correspondence notes and <back> Contributor Information notes
            note_elements = (
                article.findall(".//front//author-notes/corresp")
                + article.findall(".//front//author-notes/fn")
                + article.findall(".//front//notes")
                + article.findall(".//back//notes")
                + article.findall(".//back//fn-group/fn")
                + article.findall(".//back//corresp")
            )
            for note_el in note_elements:
                note_id = note_el.attrib.get("id", "")
                note_txt = normalize_text("".join(note_el.itertext()))
                if note_id:
                    corresp_map[note_id] = note_txt
                if note_txt and note_txt not in seen_notes:
                    seen_notes.add(note_txt)
                    all_notes.append(note_txt)

            contrib_authors: List[Tuple[ET.Element, str, str]] = []
            for contrib in article.findall(".//front//contrib-group/contrib[@contrib-type='author']"):
                sur = normalize_text(contrib.findtext(".//name/surname", ""))
                giv = normalize_text(contrib.findtext(".//name/given-names", ""))
                contrib_authors.append((contrib, sur, giv))

            coauthor_names = [(s, g) for _, s, g in contrib_authors]

            for contrib, surname, given_names in contrib_authors:
                if not is_name_match(query_name, surname, given_names):
                    continue

                raw_affs: List[str] = []
                linked_corresp_texts: List[str] = []

                for xref in contrib.findall(".//xref"):
                    ref_type = xref.attrib.get("ref-type", "")
                    rid = xref.attrib.get("rid", "")
                    for single_id in rid.split():
                        if ref_type == "aff" and single_id in aff_map:
                            raw_affs.append(aff_map[single_id])
                        elif ref_type in ("corresp", "fn") and single_id in corresp_map:
                            linked_corresp_texts.append(corresp_map[single_id])

                for inline_aff in contrib.findall(".//aff"):
                    raw_affs.append(normalize_text("".join(inline_aff.itertext())))

                if not raw_affs and aff_map:
                    raw_affs = list(aff_map.values())

                if not is_affiliation_match(query_aff, raw_affs):
                    continue

                emails: List[str] = []
                for inline_em in contrib.findall(".//email"):
                    em_txt = normalize_text(inline_em.text or "")
                    for em in EMAIL_REGEX.findall(em_txt):
                        if em not in emails:
                            emails.append(em)

                for c_txt in linked_corresp_texts:
                    note_emails = EMAIL_REGEX.findall(c_txt)
                    if len(set(note_emails)) == 1:
                        if note_emails[0] not in emails:
                            emails.append(note_emails[0])
                    else:
                        for em in extract_author_email_from_note(c_txt, surname, given_names, coauthor_names):
                            if em not in emails:
                                emails.append(em)

                for raw_aff in raw_affs:
                    for em in EMAIL_REGEX.findall(raw_aff):
                        if em not in emails:
                            emails.append(em)

                if not emails:
                    for n_txt in all_notes:
                        for em in extract_author_email_from_note(n_txt, surname, given_names, coauthor_names):
                            if em not in emails:
                                emails.append(em)

                clean_affs: List[str] = []
                for raw_aff in raw_affs:
                    cleaned = clean_affiliation_text(raw_aff)
                    if cleaned and cleaned not in clean_affs:
                        clean_affs.append(cleaned)

                records.append(
                    {
                        "canonical_key": canonical_key,
                        "source": "PMC",
                        "author": normalize_text(f"{given_names} {surname}"),
                        "emails": emails,
                        "affiliation": " | ".join(clean_affs),
                        "title": title,
                        "journal": journal,
                        "date": pub_date,
                        "pmid": pmid,
                        "pmcid": pmcid,
                        "doi": doi,
                        "url": url,
                    }
                )

    return records


# =====================================================================
# Cached Search Orchestrator & Deduplication
# =====================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def search_ncbi_publications(
    author_name: str,
    affiliation: str,
    max_papers: int,
    has_api_key: bool,
) -> List[Dict]:
    pubmed_ids = fetch_ids_tiered("pubmed", author_name, affiliation, max_papers, has_api_key)
    pmc_ids = fetch_ids_tiered("pmc", author_name, affiliation, max_papers, has_api_key)

    pubmed_roots = fetch_xml_batches("pubmed", pubmed_ids, has_api_key) if pubmed_ids else []
    pmc_roots = fetch_xml_batches("pmc", pmc_ids, has_api_key) if pmc_ids else []

    pubmed_records = parse_pubmed_xml(pubmed_roots, author_name, affiliation)
    pmc_records = parse_pmc_xml(pmc_roots, author_name, affiliation)

    # Cross-fetch PMC full-text XML for any matching PubMed records whose PMCID was not
    # already inspected in the initial PMC search (e.g., to extract <back> Contributor Information emails)
    fetched_pmc_numeric = {pid.replace("PMC", "").strip() for pid in pmc_ids}
    already_parsed_pmc_numeric = {
        rec["pmcid"].replace("PMC", "").strip() for rec in pmc_records if rec.get("pmcid")
    }
    known_pmc_numeric = fetched_pmc_numeric | already_parsed_pmc_numeric

    missing_pmc_ids: List[str] = []
    for rec in pubmed_records:
        raw_pmc = (rec.get("pmcid") or "").replace("PMC", "").strip()
        if raw_pmc and raw_pmc not in known_pmc_numeric and not rec["emails"]:
            known_pmc_numeric.add(raw_pmc)
            missing_pmc_ids.append(raw_pmc)

    if missing_pmc_ids:
        cross_pmc_roots = fetch_xml_batches("pmc", missing_pmc_ids, has_api_key)
        pmc_records.extend(parse_pmc_xml(cross_pmc_roots, author_name, affiliation))

    merged: Dict[str, Dict] = {}
    for rec in pubmed_records + pmc_records:
        key = rec["canonical_key"]
        if key not in merged:
            merged[key] = rec
        else:
            existing = merged[key]
            if rec["source"] not in existing["source"]:
                existing["source"] = f"{existing['source']} + {rec['source']}"
            for em in rec["emails"]:
                if em not in existing["emails"]:
                    existing["emails"].append(em)
            if not existing["affiliation"] and rec["affiliation"]:
                existing["affiliation"] = rec["affiliation"]
            if not existing["pmcid"] and rec["pmcid"]:
                existing["pmcid"] = rec["pmcid"]
            if not existing["pmid"] and rec["pmid"]:
                existing["pmid"] = rec["pmid"]
            if rec["source"] == "PMC" and rec["url"]:
                existing["url"] = rec["url"]

    return list(merged.values())


def build_csv_bytes(rows: List[Dict]) -> bytes:
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        ["Author", "Email(s)", "Affiliation", "Source", "Date", "Journal", "Title", "PMID", "PMCID", "DOI", "URL"]
    )
    for r in rows:
        writer.writerow(
            [
                r["author"],
                "; ".join(r["emails"]),
                r["affiliation"],
                r["source"],
                r["date"],
                r["journal"],
                r["title"],
                r["pmid"],
                r["pmcid"],
                r["doi"],
                r["url"],
            ]
        )
    return output.getvalue().encode("utf-8")


# =====================================================================
# Session State & UI Callbacks
# =====================================================================
if "author_input" not in st.session_state:
    st.session_state["author_input"] = ""
if "affiliation_input" not in st.session_state:
    st.session_state["affiliation_input"] = ""
if "max_papers_input" not in st.session_state:
    st.session_state["max_papers_input"] = 100
if "last_search_time" not in st.session_state:
    st.session_state["last_search_time"] = 0.0
if "search_results" not in st.session_state:
    st.session_state["search_results"] = None
if "last_searched_author" not in st.session_state:
    st.session_state["last_searched_author"] = ""


def clear_inputs_and_results() -> None:
    st.session_state["author_input"] = ""
    st.session_state["affiliation_input"] = ""
    st.session_state["max_papers_input"] = 100
    st.session_state["search_results"] = None
    st.session_state["last_searched_author"] = ""


# =====================================================================
# Main Streamlit UI
# =====================================================================
st.title("🔬 NCBI Author Email Finder")
st.caption("Search PubMed and PubMed Central (PMC) for author publications and corresponding email addresses.")

creds_ok, api_key_val = configure_entrez()
has_api_key = bool(api_key_val)

if not creds_ok:
    st.error(
        "Missing `NCBI_EMAIL` in Streamlit Secrets. Add `NCBI_EMAIL = \"you@example.com\"` "
        "in `.streamlit/secrets.toml` (local) or **Settings → Secrets** (Streamlit Community Cloud)."
    )
    st.stop()

col_name, col_aff = st.columns(2)
with col_name:
    author_name = st.text_input(
        "Author Name *",
        key="author_input",
        placeholder="e.g., Takashi Ogura",
    )
with col_aff:
    affiliation = st.text_input(
        "Affiliation (Optional)",
        key="affiliation_input",
        placeholder="e.g., St. Marianna University or Tokyo",
    )

max_papers = st.selectbox(
    "Max articles to inspect per database",
    options=[100, 300],
    key="max_papers_input",
)

now = time.monotonic()
seconds_since_last = now - st.session_state["last_search_time"]
is_locked = seconds_since_last < SEARCH_COOLDOWN_SECONDS

btn_col_search, btn_col_clear = st.columns(2)
with btn_col_search:
    search_clicked = st.button(
        "🔍 Search",
        type="primary",
        use_container_width=True,
        disabled=is_locked,
    )
with btn_col_clear:
    st.button(
        "🧹 Clear",
        use_container_width=True,
        on_click=clear_inputs_and_results,
    )

if search_clicked:
    if not author_name.strip():
        st.warning("Please enter an author name before searching.")
    else:
        st.session_state["last_search_time"] = time.monotonic()
        clean_author = author_name.strip()
        clean_aff = affiliation.strip()
        try:
            with st.spinner(f"Searching PubMed and PMC for **{clean_author}** (up to {max_papers} articles)..."):
                results = search_ncbi_publications(
                    author_name=clean_author,
                    affiliation=clean_aff,
                    max_papers=max_papers,
                    has_api_key=has_api_key,
                )

            has_any_email = any(r["emails"] for r in results)
            if not has_any_email and max_papers == 100:
                with st.spinner(
                    f"No emails found in top 100 — expanding search for **{clean_author}** to 300 articles..."
                ):
                    results = search_ncbi_publications(
                        author_name=clean_author,
                        affiliation=clean_aff,
                        max_papers=300,
                        has_api_key=has_api_key,
                    )

            st.session_state["search_results"] = results
            st.session_state["last_searched_author"] = clean_author
        except Exception as exc:
            st.error(f"NCBI search failed: {exc}")

results = st.session_state["search_results"]
if results is not None:
    if not results:
        st.info(f"No matching publications found for **{st.session_state['last_searched_author']}**.")
    else:
        email_results = [r for r in results if r["emails"]]

        # Collect unique emails (case-insensitive deduplication preserving order)
        unique_emails: List[str] = []
        seen_lower = set()
        for row in email_results:
            for em in row["emails"]:
                em_low = em.lower()
                if em_low not in seen_lower:
                    seen_lower.add(em_low)
                    unique_emails.append(em)

        # Summary Metrics Row
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Total Publications Found", len(results))
        m_col2.metric("Publications with Email", len(email_results))
        m_col3.metric("Unique Emails Found", len(unique_emails))

        if email_results:
            st.success(
                f"Found **{len(results)}** matching publication(s) and **{len(unique_emails)}** unique email(s) "
                f"across **{len(email_results)}** publication(s) for **{st.session_state['last_searched_author']}**."
            )

            st.subheader("📧 Unique Emails Found")
            st.code("\n".join(unique_emails), language="text")

            st.subheader(f"📄 Publications with Email ({len(email_results)})")
            table_rows = [
                {
                    "Author": r["author"],
                    "Email(s)": "; ".join(r["emails"]),
                    "Affiliation": r["affiliation"],
                    "Source": r["source"],
                    "Date": r["date"],
                    "Journal": r["journal"],
                    "Title": r["title"],
                    "URL": r["url"],
                }
                for r in email_results
            ]

            st.dataframe(
                table_rows,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "URL": st.column_config.LinkColumn("Article Link", display_text="Open Article"),
                },
            )

            st.download_button(
                label="⬇️ Download Results (CSV)",
                data=build_csv_bytes(email_results),
                file_name=f"{quote_plus(st.session_state['last_searched_author'])}_ncbi_emails.csv",
                mime="text/csv",
            )
        else:
            st.info(
                f"Found **{len(results)}** matching publication(s) for "
                f"**{st.session_state['last_searched_author']}**, but none listed a public email address."
            )
