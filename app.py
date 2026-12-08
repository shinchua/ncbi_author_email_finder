import csv
import io
import re
import threading
import time
import urllib.error
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import streamlit as st
from Bio import Entrez

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NCBI Author Email Finder",
    page_icon="🔬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Secrets & Entrez Configuration
# ---------------------------------------------------------------------------
NCBI_EMAIL = st.secrets.get("NCBI_EMAIL", "")
NCBI_API_KEY = st.secrets.get("NCBI_API_KEY", "")

if not NCBI_EMAIL:
    st.error(
        "Missing `NCBI_EMAIL` in Streamlit secrets. "
        "Please configure `.streamlit/secrets.toml` locally or add `NCBI_EMAIL` in "
        "Streamlit Community Cloud -> Settings -> Secrets."
    )
    st.stop()

Entrez.email = NCBI_EMAIL
if NCBI_API_KEY:
    Entrez.api_key = NCBI_API_KEY

# ---------------------------------------------------------------------------
# Thread-Safe Global Rate Limiter & Retry Wrapper
# ---------------------------------------------------------------------------
_RATE_LOCK = threading.Lock()
_LAST_REQUEST_TS = 0.0
# NCBI allows 3 req/sec without API key, 10 req/sec with API key.
# Use conservative margins (2.5 req/sec and 8.5 req/sec) for multi-user safety.
_MIN_INTERVAL = (1.0 / 8.5) if NCBI_API_KEY else (1.0 / 2.5)


def throttled_entrez_call(func, *args, max_retries: int = 3, **kwargs):
    """Execute a Bio.Entrez call with global rate limiting and exponential backoff."""
    global _LAST_REQUEST_TS

    for attempt in range(max_retries):
        with _RATE_LOCK:
            now = time.monotonic()
            wait = _MIN_INTERVAL - (now - _LAST_REQUEST_TS)
            if wait > 0:
                time.sleep(wait)
            _LAST_REQUEST_TS = time.monotonic()

        try:
            return func(*args, **kwargs)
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


# ---------------------------------------------------------------------------
# Regex & Normalization Helpers
# ---------------------------------------------------------------------------
EMAIL_REGEX = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace."""
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def tokenize_name(name: str) -> List[str]:
    """Split a name into lowercase alphabetic tokens (splitting spaces, commas, hyphens)."""
    raw_tokens = re.split(r"[\s,.-]+", (name or "").strip().lower())
    return [t for t in raw_tokens if t]


def is_name_match(query_name: str, surname: str, given_names: str) -> bool:
    """
    Check whether a paper's author (surname + given_names) matches the user's query.
    Supports exact tokens, hyphenated/compound surnames (e.g., Shishido -> Shishido-Hara),
    and initial-only given names (e.g., Hirofumi -> H).
    """
    q_tokens = tokenize_name(query_name)
    if not q_tokens:
        return False

    s_tokens = tokenize_name(surname)
    g_tokens = tokenize_name(given_names)
    all_author_tokens = s_tokens + g_tokens

    if not all_author_tokens:
        return False

    # Require the query's surname token (last token) to match a surname token (exact or prefix)
    q_surname = q_tokens[-1]
    surname_matched = any(
        st_tok == q_surname or st_tok.startswith(q_surname) or q_surname.startswith(st_tok)
        for st_tok in s_tokens
    )
    if not surname_matched:
        return False

    if len(q_tokens) == 1:
        return True

    # Check given name tokens (either full match or initial match against given_names)
    q_given = q_tokens[:-1]
    for qt in q_given:
        matched = False
        for gt in g_tokens:
            if gt == qt or gt.startswith(qt) or (len(qt) == 1 and gt.startswith(qt)):
                matched = True
                break
            if len(gt) == 1 and qt.startswith(gt):
                matched = True
                break
        if not matched:
            return False

    return True


def is_affiliation_match(query_aff: str, author_affs: List[str]) -> bool:
    """Check if all tokens in query_aff appear within the author's affiliation strings."""
    if not query_aff or not query_aff.strip():
        return True
    q_tokens = [t for t in re.split(r"[\s,;()/-]+", query_aff.strip().lower()) if len(t) > 1]
    if not q_tokens:
        return True
    combined_aff = " ".join(author_affs).lower()
    return all(tok in combined_aff for tok in q_tokens)


def extract_emails(text: str) -> List[str]:
    """Return unique cleaned email addresses found in text."""
    if not text:
        return []
    found = EMAIL_REGEX.findall(text)
    cleaned = []
    seen = set()
    for em in found:
        em_clean = em.rstrip(".,;:)]}>")
        em_lower = em_clean.lower()
        if em_lower not in seen:
            seen.add(em_lower)
            cleaned.append(em_clean)
    return cleaned


def extract_author_email_from_note(
    note_text: str,
    target_surname: str,
    target_given: str,
    coauthor_surnames: List[str],
) -> List[str]:
    """
    Extract email(s) belonging to the target author inside a <corresp> or <fn> block,
    handling single-author correspondence notes, long address blocks, and multi-author
    shared correspondence blocks without bleeding across co-authors.
    """
    all_emails = extract_emails(note_text)
    if not all_emails:
        return []

    s_tokens = tokenize_name(target_surname)
    g_tokens = tokenize_name(target_given)
    if not s_tokens:
        return []

    note_lower = note_text.lower()
    # Match any surname token (handles hyphenated surnames like Shishido-Hara)
    surname_pattern = "|".join(re.escape(tok) for tok in s_tokens if len(tok) > 1)
    if not surname_pattern:
        surname_pattern = re.escape(s_tokens[0])

    matches = list(re.finditer(rf"\b(?:{surname_pattern})\b", note_lower))
    if not matches:
        # Also check initials pattern like "Y.S.-H." or "T.O."
        if g_tokens and s_tokens:
            initials_regex = (
                re.escape(g_tokens[0][0])
                + r"\.?\s*"
                + r"[-.]?\s*".join(re.escape(st[0]) for st in s_tokens)
                + r"\.?"
            )
            matches = list(re.finditer(initials_regex, note_lower))

    if not matches:
        return []

    # If the note contains only one email and mentions the target author, assign directly
    if len(all_emails) == 1:
        return all_emails

    # Build a stop-pattern for co-author surnames so we don't bleed into the next author's email
    other_tokens = set()
    target_set = set(s_tokens)
    for cs in coauthor_surnames:
        for tok in tokenize_name(cs):
            if len(tok) > 2 and tok not in target_set:
                other_tokens.add(tok)

    coauthor_stop_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(t) for t in sorted(other_tokens)) + r")\b", re.I)
        if other_tokens
        else None
    )

    extracted = []
    seen = set()

    for m in matches:
        # Look up to 500 chars after the author's name (handles long postal/tel/fax blocks)
        after_slice = note_text[m.end() : m.end() + 500]
        # Stop at semicolon or next co-author surname if an email already appeared or another author starts
        semi_idx = after_slice.find(";")
        if semi_idx != -1 and extract_emails(after_slice[:semi_idx]):
            after_slice = after_slice[:semi_idx]

        if coauthor_stop_re:
            co_m = coauthor_stop_re.search(after_slice)
            if co_m:
                after_slice = after_slice[: co_m.start()]

        slice_emails = extract_emails(after_slice)
        if not slice_emails:
            # Fallback: check immediately preceding 120 chars (e.g., "email@domain.com (T. Ogura)")
            before_start = max(0, m.start() - 120)
            before_slice = note_text[before_start : m.start()]
            if coauthor_stop_re:
                co_matches = list(coauthor_stop_re.finditer(before_slice))
                if co_matches:
                    before_slice = before_slice[co_matches[-1].end() :]
            slice_emails = extract_emails(before_slice)

        for em in slice_emails:
            if em.lower() not in seen:
                seen.add(em.lower())
                extracted.append(em)

    return extracted


# ---------------------------------------------------------------------------
# Query Builders & Tiered NCBI Search
# ---------------------------------------------------------------------------
def build_tiered_queries(db: str, author_name: str, affiliation: str) -> List[str]:
    """
    Build prioritized NCBI queries:
      Tier 1: Full given name + surname (with hyphen/compound surname wildcard support)
      Tier 2: Surname + first initial (with compound surname wildcard support)
      Tier 3: Broad token AND fallback
    """
    tokens = tokenize_name(author_name)
    aff_clean = (affiliation or "").strip()
    aff_clause = f' AND ("{aff_clean}"[Affiliation] OR {aff_clean}[Affiliation])' if aff_clean else ""

    if not tokens:
        return []

    if len(tokens) == 1:
        s = tokens[0]
        return [f"({s}[Author] OR {s}*[Author]){aff_clause}"]

    first_token = tokens[0]
    first_initial = first_token[0]
    surname_token = tokens[-1]

    queries: List[str] = []

    if db == "pubmed":
        # Tier 1: PubMed [fau] indexes "Surname, Forename" (and "Surname-Compound, Forename")
        t1_author = (
            f'("{surname_token}, {first_token}"[fau] OR '
            f'({surname_token}*[fau] AND {first_token}[fau]))'
        )
        queries.append(f"{t1_author}{aff_clause}")

        # Tier 2: Initial-based fallback (including compound surname wildcard)
        t2_author = (
            f'("{surname_token} {first_initial}"[Author] OR '
            f'{surname_token}* {first_initial}[Author])'
        )
        queries.append(f"{t2_author}{aff_clause}")
    else:
        # PMC: Tier 1 full given name + surname token search
        t1_author = (
            f'("{first_token} {surname_token}"[Author] OR '
            f'({first_token}[Author] AND ({surname_token}[Author] OR {surname_token}*[Author])))'
        )
        queries.append(f"{t1_author}{aff_clause}")

        # Tier 2: PMC standard "Surname Initial" + compound surname wildcard
        t2_author = (
            f'("{surname_token} {first_initial}"[Author] OR '
            f'{surname_token}* {first_initial}[Author])'
        )
        queries.append(f"{t2_author}{aff_clause}")

    # Tier 3: Broad fallback across all fields if prior tiers under-fetch
    t3_author = f"({first_token} AND {surname_token}*)"
    queries.append(f"{t3_author}{aff_clause}")

    return queries


def fetch_ids_tiered(db: str, author_name: str, affiliation: str, max_papers: int) -> List[str]:
    """Fetch deduplicated NCBI IDs across prioritized query tiers up to max_papers."""
    queries = build_tiered_queries(db, author_name, affiliation)
    collected_ids: List[str] = []
    seen = set()

    for idx, query in enumerate(queries):
        if len(collected_ids) >= max_papers:
            break
        # Only run Tier 3 broad fallback if Tier 1 + Tier 2 yielded fewer than 5 results
        if idx == 2 and len(collected_ids) >= 5:
            break

        remaining = max_papers - len(collected_ids)
        handle = throttled_entrez_call(
            Entrez.esearch,
            db=db,
            term=query,
            retmax=remaining,
            sort="relevance",
        )
        record = Entrez.read(handle)
        handle.close()

        for doc_id in record.get("IdList", []):
            if doc_id not in seen:
                seen.add(doc_id)
                collected_ids.append(doc_id)

    return collected_ids[:max_papers]


# ---------------------------------------------------------------------------
# XML Parsers for PubMed & PMC
# ---------------------------------------------------------------------------
def parse_pubmed_xml(
    xml_bytes: bytes,
    query_name: str,
    query_aff: str,
) -> List[Dict[str, str]]:
    """Parse PubMed efetch XML and extract matching authors, affiliations, and emails."""
    results: List[Dict[str, str]] = []
    root = ET.fromstring(xml_bytes)

    for article in root.findall(".//PubmedArticle"):
        pmid = (article.findtext(".//MedlineCitation/PMID") or "").strip()
        title = "".join(article.find(".//ArticleTitle").itertext()).strip() if article.find(".//ArticleTitle") is not None else "Untitled"

        # Publication Date
        pub_year = (
            article.findtext(".//Journal/JournalIssue/PubDate/Year")
            or article.findtext(".//Journal/JournalIssue/PubDate/MedlineDate")
            or ""
        ).strip()
        pub_month = (article.findtext(".//Journal/JournalIssue/PubDate/Month") or "").strip()
        pub_date = f"{pub_year} {pub_month}".strip() or "N/A"

        # Canonical Identifiers
        doi = ""
        pmcid = ""
        for aid in article.findall(".//PubmedData/ArticleIdList/ArticleId"):
            id_type = aid.attrib.get("IdType", "")
            val = (aid.text or "").strip()
            if id_type == "doi":
                doi = val
            elif id_type == "pmc":
                pmcid = val

        url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""
        canonical_id = doi.lower() if doi else (pmcid.upper() if pmcid else f"PMID:{pmid}")

        for author in article.findall(".//AuthorList/Author"):
            surname = (author.findtext("LastName") or "").strip()
            fore_name = (author.findtext("ForeName") or author.findtext("Initials") or "").strip()
            if not surname:
                continue

            if not is_name_match(query_name, surname, fore_name):
                continue

            aff_texts = [
                "".join(aff.itertext()).strip()
                for aff in author.findall(".//AffiliationInfo/Affiliation")
                if "".join(aff.itertext()).strip()
            ]

            if not is_affiliation_match(query_aff, aff_texts):
                continue

            emails: List[str] = []
            seen_em = set()
            clean_affs: List[str] = []
            for aff_t in aff_texts:
                for em in extract_emails(aff_t):
                    if em.lower() not in seen_em:
                        seen_em.add(em.lower())
                        emails.append(em)
                # Keep clean affiliation text for display
                clean_affs.append(aff_t)

            if not emails:
                continue

            full_author_display = f"{fore_name} {surname}".strip()
            results.append(
                {
                    "canonical_id": canonical_id,
                    "Author": full_author_display,
                    "Email": "; ".join(emails),
                    "Affiliation": " | ".join(clean_affs) if clean_affs else "N/A",
                    "Publication Title": title,
                    "Pub Date": pub_date,
                    "Source": "PubMed",
                    "URL": url,
                }
            )

    return results


def parse_pmc_xml(
    xml_bytes: bytes,
    query_name: str,
    query_aff: str,
) -> List[Dict[str, str]]:
    """Parse PMC efetch JATS XML and extract matching authors, affiliations, and emails."""
    results: List[Dict[str, str]] = []
    root = ET.fromstring(xml_bytes)

    for article in root.findall(".//article"):
        front = article.find(".//front")
        if front is None:
            continue

        # Identifiers
        pmcid = ""
        pmid = ""
        doi = ""
        for aid in front.findall(".//article-meta/article-id"):
            pub_id_type = aid.attrib.get("pub-id-type", "")
            val = (aid.text or "").strip()
            if pub_id_type == "pmc":
                pmcid = val if val.upper().startswith("PMC") else f"PMC{val}"
            elif pub_id_type == "pmid":
                pmid = val
            elif pub_id_type == "doi":
                doi = val

        title_el = front.find(".//article-meta/title-group/article-title")
        title = "".join(title_el.itertext()).strip() if title_el is not None else "Untitled"

        # Publication Date
        pub_date_el = front.find(".//article-meta/pub-date[@pub-type='epub']") or front.find(
            ".//article-meta/pub-date"
        )
        pub_date = "N/A"
        if pub_date_el is not None:
            y = (pub_date_el.findtext("year") or "").strip()
            m = (pub_date_el.findtext("month") or "").strip()
            pub_date = f"{y}-{m.zfill(2)}" if (y and m.isdigit()) else (f"{y} {m}".strip() or "N/A")

        url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/" if pmcid else (
            f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else ""
        )
        canonical_id = doi.lower() if doi else (pmcid.upper() if pmcid else f"PMID:{pmid}")

        # Build lookup maps for <aff id="..."> and <corresp id="..."> / <fn id="...">
        aff_map: Dict[str, str] = {}
        for aff in front.findall(".//aff"):
            aff_id = aff.attrib.get("id", "")
            aff_txt = re.sub(r"\s+", " ", "".join(aff.itertext())).strip()
            if aff_id and aff_txt:
                aff_map[aff_id] = aff_txt

        note_map: Dict[str, str] = {}
        all_notes: List[str] = []
        for note_el in front.findall(".//corresp") + front.findall(".//author-notes//fn"):
            nid = note_el.attrib.get("id", "")
            ntxt = re.sub(r"\s+", " ", "".join(note_el.itertext())).strip()
            if ntxt:
                all_notes.append(ntxt)
                if nid:
                    note_map[nid] = ntxt

        # Collect all author surnames on the article to prevent cross-author email bleed
        all_contribs = front.findall(".//contrib-group/contrib[@contrib-type='author']")
        coauthor_surnames = [
            (c.findtext(".//name/surname") or "").strip()
            for c in all_contribs
            if (c.findtext(".//name/surname") or "").strip()
        ]

        for contrib in all_contribs:
            surname = (contrib.findtext(".//name/surname") or "").strip()
            given_names = (contrib.findtext(".//name/given-names") or "").strip()
            if not surname:
                continue

            if not is_name_match(query_name, surname, given_names):
                continue

            # Gather author affiliations via xref or inline <aff>
            author_affs: List[str] = []
            for xref in contrib.findall(".//xref[@ref-type='aff']"):
                rid = xref.attrib.get("rid", "")
                for single_rid in rid.split():
                    if single_rid in aff_map and aff_map[single_rid] not in author_affs:
                        author_affs.append(aff_map[single_rid])

            for inline_aff in contrib.findall(".//aff"):
                itxt = re.sub(r"\s+", " ", "".join(inline_aff.itertext())).strip()
                if itxt and itxt not in author_affs:
                    author_affs.append(itxt)

            # Fallback: if article has only 1 affiliation total, associate it
            if not author_affs and len(aff_map) == 1:
                author_affs.extend(aff_map.values())

            if not is_affiliation_match(query_aff, author_affs):
                continue

            # Extract emails from:
            # 1. Direct <email> child inside <contrib>
            # 2. Linked <xref ref-type="corresp"> or <xref ref-type="fn">
            # 3. Inline affiliation text
            # 4. All <corresp>/<fn> notes matched by author name (handles shared/unlinked notes)
            emails: List[str] = []
            seen_em = set()

            def add_emails(candidates: List[str]):
                for em in candidates:
                    if em.lower() not in seen_em:
                        seen_em.add(em.lower())
                        emails.append(em)

            for em_el in contrib.findall(".//email"):
                add_emails(extract_emails("".join(em_el.itertext())))

            for xref in contrib.findall(".//xref"):
                ref_type = xref.attrib.get("ref-type", "")
                if ref_type in ("corresp", "fn", "author-notes"):
                    for single_rid in xref.attrib.get("rid", "").split():
                        if single_rid in note_map:
                            ntxt = note_map[single_rid]
                            note_emails = extract_emails(ntxt)
                            # If linked note has multiple emails (shared corresp), isolate by author name
                            if len(note_emails) > 1:
                                isolated = extract_author_email_from_note(
                                    ntxt, surname, given_names, coauthor_surnames
                                )
                                add_emails(isolated if isolated else note_emails)
                            else:
                                add_emails(note_emails)

            for aff_t in author_affs:
                add_emails(extract_emails(aff_t))

            if not emails:
                for ntxt in all_notes:
                    add_emails(
                        extract_author_email_from_note(
                            ntxt, surname, given_names, coauthor_surnames
                        )
                    )

            if not emails:
                continue

            full_author_display = f"{given_names} {surname}".strip()
            results.append(
                {
                    "canonical_id": canonical_id,
                    "Author": full_author_display,
                    "Email": "; ".join(emails),
                    "Affiliation": " | ".join(author_affs) if author_affs else "N/A",
                    "Publication Title": title,
                    "Pub Date": pub_date,
                    "Source": "PMC",
                    "URL": url,
                }
            )

    return results


# ---------------------------------------------------------------------------
# Cached Search Orchestrator
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def search_ncbi_author_emails(
    author_name: str,
    affiliation: str,
    max_papers: int = 100,
) -> List[Dict[str, str]]:
    """Search both PubMed and PMC, parse XML in batches, and deduplicate results."""
    all_rows: List[Dict[str, str]] = []

    for db, parser_fn in (("pubmed", parse_pubmed_xml), ("pmc", parse_pmc_xml)):
        doc_ids = fetch_ids_tiered(db, author_name, affiliation, max_papers)
        if not doc_ids:
            continue

        # Fetch in batches of 50 to avoid large payload timeouts
        batch_size = 50
        for start in range(0, len(doc_ids), batch_size):
            batch_ids = doc_ids[start : start + batch_size]
            handle = throttled_entrez_call(
                Entrez.efetch,
                db=db,
                id=",".join(batch_ids),
                rettype="xml",
                retmode="xml",
            )
            xml_data = handle.read()
            handle.close()
            if isinstance(xml_data, str):
                xml_data = xml_data.encode("utf-8")

            parsed = parser_fn(xml_data, author_name, affiliation)
            all_rows.extend(parsed)

    # Deduplicate by (canonical_id, normalized_email), merging Source labels if found in both
    deduped: Dict[Tuple[str, str], Dict[str, str]] = {}
    for row in all_rows:
        key = (row["canonical_id"], row["Email"].lower())
        if key not in deduped:
            deduped[key] = dict(row)
        else:
            existing = deduped[key]
            if row["Source"] not in existing["Source"]:
                existing["Source"] = f"{existing['Source']} + {row['Source']}"
            # Prefer PMC full-text URL if available, and richer affiliation if N/A
            if row["Source"] == "PMC" and row["URL"]:
                existing["URL"] = row["URL"]
            if existing["Affiliation"] == "N/A" and row["Affiliation"] != "N/A":
                existing["Affiliation"] = row["Affiliation"]

    final_rows = []
    for item in deduped.values():
        item.pop("canonical_id", None)
        final_rows.append(item)

    return final_rows


def rows_to_csv_bytes(rows: List[Dict[str, str]]) -> bytes:
    """Serialize result rows to UTF-8 CSV bytes using standard library csv."""
    if not rows:
        return b""
    fieldnames = ["Author", "Email", "Affiliation", "Publication Title", "Pub Date", "Source", "URL"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# Session State & Callbacks
# ---------------------------------------------------------------------------
if "author_input" not in st.session_state:
    st.session_state["author_input"] = ""
if "affiliation_input" not in st.session_state:
    st.session_state["affiliation_input"] = ""
if "max_papers_input" not in st.session_state:
    st.session_state["max_papers_input"] = 100
if "last_search_click_ts" not in st.session_state:
    st.session_state["last_search_click_ts"] = 0.0
if "search_results" not in st.session_state:
    st.session_state["search_results"] = None
if "last_query_meta" not in st.session_state:
    st.session_state["last_query_meta"] = None
if "cooldown_warning" not in st.session_state:
    st.session_state["cooldown_warning"] = False


def clear_inputs():
    """Reset input fields."""
    st.session_state["author_input"] = ""
    st.session_state["affiliation_input"] = ""
    st.session_state["max_papers_input"] = 100
    st.session_state["cooldown_warning"] = False


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.title("🔬 NCBI Author Email Finder")
st.caption(
    "Search both **PubMed** and **PubMed Central (PMC)** for author contact emails, "
    "affiliations, publication dates, and direct article links."
)

col_name, col_aff = st.columns(2)
with col_name:
    author_name = st.text_input(
        "Author Name *",
        key="author_input",
        placeholder="e.g., Takashi Ogura or Yukiko Shishido",
    )
with col_aff:
    affiliation = st.text_input(
        "Affiliation (Optional)",
        key="affiliation_input",
        placeholder="e.g., Kindai University or Kawasaki",
    )

max_papers = st.slider(
    "Max articles to inspect per database (PubMed & PMC)",
    min_value=20,
    max_value=300,
    step=20,
    key="max_papers_input",
)

# Symmetrical 50% / 50% Search and Clear buttons
btn_col1, btn_col2 = st.columns(2)
with btn_col1:
    search_clicked = st.button("🔍 Search", type="primary", use_container_width=True)
with btn_col2:
    st.button("🧹 Clear", on_click=clear_inputs, use_container_width=True)

# 1-second temporary button lock / cooldown guard
SEARCH_COOLDOWN_SECONDS = 5.0

if search_clicked:
    now_ts = time.monotonic()
    elapsed = now_ts - st.session_state["last_search_click_ts"]
    if elapsed < SEARCH_COOLDOWN_SECONDS:
        st.session_state["cooldown_warning"] = True
    else:
        st.session_state["last_search_click_ts"] = now_ts
        st.session_state["cooldown_warning"] = False
        if not author_name.strip():
            st.warning("Please enter an **Author Name** before searching.")
        else:
            with st.spinner("Searching PubMed and PubMed Central..."):
                try:
                    results = search_ncbi_author_emails(
                        author_name.strip(),
                        affiliation.strip(),
                        max_papers,
                    )
                    st.session_state["search_results"] = results
                    st.session_state["last_query_meta"] = (
                        author_name.strip(),
                        affiliation.strip(),
                    )
                except Exception as exc:
                    st.error(f"NCBI search failed: {exc}")

if st.session_state.get("cooldown_warning"):
    st.toast("⏳ Search temporarily locked (1s cooldown) to prevent duplicate requests.")

# Render Results
results = st.session_state.get("search_results")
meta = st.session_state.get("last_query_meta")

if results is not None and meta is not None:
    q_author, q_aff = meta
    st.divider()
    if not results:
        st.info(
            f"No publicly listed emails found for **{q_author}**"
            + (f" matching affiliation **{q_aff}**" if q_aff else "")
            + "."
        )
    else:
        unique_emails = sorted({em.strip() for r in results for em in r["Email"].split(";") if em.strip()})
        st.success(
            f"Found **{len(results)}** matching record(s) with **{len(unique_emails)}** unique email(s) "
            f"for **{q_author}**."
        )

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True,
            column_config={
                "URL": st.column_config.LinkColumn("Publication Link", display_text="Open Article"),
            },
        )

        csv_bytes = rows_to_csv_bytes(results)
        safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", q_author).strip("_") or "author"
        st.download_button(
            label="📥 Download Results as CSV",
            data=csv_bytes,
            file_name=f"{safe_slug}_ncbi_emails.csv",
            mime="text/csv",
        )
