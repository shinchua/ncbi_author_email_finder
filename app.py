import csv
import io
import re
import threading
import time
import urllib.error
import xml.etree.ElementTree as ET
import streamlit as st
from Bio import Entrez

# ==============================================================================
# 1. Streamlit Secrets & NCBI Entrez Configuration
# ==============================================================================
st.set_page_config(
    page_title="NCBI Author Email Finder",
    page_icon="🔬",
    layout="wide",
)

def configure_entrez():
    """Reads NCBI credentials safely from st.secrets."""
    try:
        ncbi_email = st.secrets.get("NCBI_EMAIL", "").strip()
        ncbi_api_key = st.secrets.get("NCBI_API_KEY", "").strip()
    except Exception:
        ncbi_email = ""
        ncbi_api_key = ""

    if not ncbi_email:
        st.error(
            "⚠️ **Missing `NCBI_EMAIL` in Streamlit Secrets.**\n\n"
            "NCBI requires a valid contact email for E-utilities API requests. "
            "Add `NCBI_EMAIL = \"your-email@example.com\"` to `.streamlit/secrets.toml` "
            "(locally) or in **App Settings → Secrets** (on Streamlit Community Cloud)."
        )
        st.stop()

    Entrez.email = ncbi_email
    if ncbi_api_key:
        Entrez.api_key = ncbi_api_key
    return bool(ncbi_api_key)

HAS_API_KEY = configure_entrez()

# ==============================================================================
# 2. Thread-Safe Global Rate Limiter & Retry Wrapper
# ==============================================================================
# NCBI limits: 3 req/sec without API key, 10 req/sec with API key.
# Cap slightly below NCBI thresholds to prevent HTTP 429 across concurrent users.
MAX_REQUESTS_PER_SEC = 8.5 if HAS_API_KEY else 2.5
MIN_INTERVAL = 1.0 / MAX_REQUESTS_PER_SEC

_rate_lock = threading.Lock()
_last_request_time = 0.0

def throttled_entrez_call(func, *args, max_retries=3, **kwargs):
    """Executes an Entrez API call with global rate limiting and exponential backoff."""
    global _last_request_time

    for attempt in range(max_retries + 1):
        with _rate_lock:
            now = time.monotonic()
            elapsed = now - _last_request_time
            if elapsed < MIN_INTERVAL:
                time.sleep(MIN_INTERVAL - elapsed)
            _last_request_time = time.monotonic()

        try:
            return func(*args, **kwargs)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                backoff = (2 ** attempt) + 0.5
                time.sleep(backoff)
                continue
            raise
        except Exception:
            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise

# ==============================================================================
# 3. XML Parsing & Name Matching Helpers
# ==============================================================================
EMAIL_REGEX = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"

def clean_itertext(elem):
    """Joins XML text nodes with spaces so adjacent tags don't merge."""
    if elem is None:
        return ""
    return " ".join(t.strip() for t in elem.itertext() if t.strip())

def tokenize_name(name_str):
    """Splits names on spaces, commas, and hyphens into lowercase tokens."""
    return [
        part
        for part in re.split(r"[\s,.-]+", name_str.lower().strip())
        if part
    ]

def is_name_match(target_name, given_names, surname):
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

def build_query(author_name, affiliation=None, db="pubmed", mode="full_name"):
    """
    Builds database-specific search queries:
      - mode='full_name':
          * PubMed: inverted '"Surname, Forename"[fau]' + unquoted fallback so PubMed's
            Full Author Name index matches the exact forename instead of all shared initials.
          * PMC: '"Forename Surname"[Author]' + combined [Author] tokens.
      - mode='initials': 'Surname Initial[Author]' fallback for records indexed only with initials.
      - mode='broad': quoted token AND search.
    """
    tokens = [part for part in re.split(r"[\s,.-]+", author_name.strip()) if part]

    if mode == "full_name":
        if len(tokens) >= 2:
            surname_token = tokens[-1]
            first_token = tokens[0]
            if db == "pubmed":
                author_query = (
                    f'("{surname_token}, {first_token}"[fau] OR '
                    f"{first_token} {surname_token}[fau])"
                )
            else:
                author_query = (
                    f'("{first_token} {surname_token}"[Author] OR '
                    f"({first_token}[Author] AND {surname_token}[Author]))"
                )
        else:
            field = "fau" if db == "pubmed" else "Author"
            author_query = f"{author_name.strip()}[{field}]"
    elif mode == "initials":
        if len(tokens) >= 2:
            surname_token = tokens[-1]
            first_initial = tokens[0][0]
            author_query = f"{surname_token} {first_initial}[Author]"
        else:
            author_query = f"{author_name.strip()}[Author]"
    else:
        if len(tokens) >= 2:
            author_query = "(" + " AND ".join(f'"{t}"' for t in tokens) + ")"
        else:
            author_query = f"{author_name.strip()}[Author]"

    if affiliation:
        return f"{author_query} AND {affiliation.strip()}[Affiliation]"
    return author_query

def fetch_ids_tiered(db, author_name, affiliation, max_papers):
    """
    Searches NCBI in priority tiers and deduplicates IDs while preserving order:
      1. Full given name + surname (inverted [fau] on PubMed, [Author] on PMC)
      2. Top up with Surname + First Initial [Author] if fewer than max_papers found
      3. Broad token search only if both tiers yield 0 hits
    """
    collected_ids = []
    seen = set()

    for mode in ("full_name", "initials"):
        if len(collected_ids) >= max_papers:
            break
        remaining = max_papers - len(collected_ids)
        query = build_query(author_name, affiliation, db=db, mode=mode)
        handle = throttled_entrez_call(
            Entrez.esearch, db=db, term=query, retmax=remaining
        )
        res = Entrez.read(handle)
        handle.close()
        for doc_id in res.get("IdList", []):
            if doc_id not in seen:
                seen.add(doc_id)
                collected_ids.append(doc_id)

    if not collected_ids:
        query = build_query(author_name, affiliation, db=db, mode="broad")
        handle = throttled_entrez_call(
            Entrez.esearch, db=db, term=query, retmax=max_papers
        )
        res = Entrez.read(handle)
        handle.close()
        collected_ids = res.get("IdList", [])

    return collected_ids

def batched_efetch(db, id_list, batch_size=50):
    """Fetches XML records in safe chunks of 50 to avoid URI length limits and timeouts."""
    xml_chunks = []
    for i in range(0, len(id_list), batch_size):
        batch = id_list[i : i + batch_size]
        handle = throttled_entrez_call(
            Entrez.efetch, db=db, id=batch, retmode="xml"
        )
        xml_chunks.append(handle.read())
        handle.close()
    return xml_chunks

# ==============================================================================
# 4. PMC & PubMed Extraction Functions
# ==============================================================================
def extract_pmc_pub_date(article):
    pub_date = (
        article.find(".//front/article-meta/pub-date[@pub-type='epub']")
        or article.find(".//front/article-meta/pub-date[@date-type='pub']")
        or article.find(".//front/article-meta/pub-date")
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

def extract_pmc_identifiers(article):
    """Reads canonical IDs strictly from <front><article-meta> (never index-guessing)."""
    article_meta = article.find(".//front/article-meta")
    if article_meta is None:
        return "Unknown", "Unavailable", set()

    ids = {}
    for id_el in article_meta.findall("./article-id"):
        id_type = id_el.attrib.get("pub-id-type", "").strip().lower()
        val = (id_el.text or "").strip()
        if id_type and val:
            ids[id_type] = val

    canonical_keys = set()
    if "pmid" in ids:
        canonical_keys.add(f"pmid:{ids['pmid']}")
    if "doi" in ids:
        canonical_keys.add(f"doi:{ids['doi'].lower()}")

    raw_pmc = ids.get("pmcid") or ids.get("pmc") or ids.get("pmc-uid")
    if raw_pmc:
        num = raw_pmc.replace("PMC", "").strip()
        pmc_id = f"PMC{num}"
        canonical_keys.add(f"pmc:{pmc_id}")
        return pmc_id, f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc_id}/", canonical_keys

    if "doi" in ids:
        return f"DOI:{ids['doi']}", f"https://doi.org/{ids['doi']}", canonical_keys
    if "pmid" in ids:
        return f"PMID:{ids['pmid']}", f"https://pubmed.ncbi.nlm.nih.gov/{ids['pmid']}/", canonical_keys

    return "Unknown", "Unavailable", canonical_keys

def build_author_initials_set(given_names, surname):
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

def extract_email_from_shared_aff(aff_text, given_names, surname, all_authors_in_aff):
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
            matched.append(email_match.rstrip("."))
    return matched

def build_author_name_patterns(given_names, surname):
    given_parts = tokenize_name(given_names)
    surname_parts = tokenize_name(surname)
    if not given_parts or not surname_parts:
        return []

    first_initial = given_parts[0][0]
    full_given = r"\s+".join(re.escape(p) for p in given_parts)
    full_surname = r"[-\s]+".join(re.escape(p) for p in surname_parts)
    patterns = [
        rf"\b{full_given}\s+{full_surname}\b",
        rf"\b{full_surname}[,\s]+{full_given}\b",
    ]
    for s_part in surname_parts:
        patterns.append(rf"\b{re.escape(first_initial)}\.?\s+{re.escape(s_part)}\b")
    return patterns

def extract_author_email_from_note(note_text, given_names, surname, coauthors=None):
    """
    Extracts the email belonging specifically to (given_names, surname) inside a <corresp>
    or <fn> block—even when shared by multiple co-authors or separated by a long postal address.
    """
    note_lower = note_text.lower()
    author_patterns = build_author_name_patterns(given_names, surname)
    if not author_patterns:
        return []

    all_emails_in_note = [e.rstrip(".") for e in re.findall(EMAIL_REGEX, note_text)]
    if not all_emails_in_note:
        return []

    # 1. Single-email note mentioning this author's name anywhere
    if len(set(all_emails_in_note)) == 1:
        if any(re.search(pat, note_lower) for pat in author_patterns):
            return [all_emails_in_note[0]]

    # 2. Multi-author / multi-email note: slice from target author's name up to the next
    #    co-author's name (or semicolon / 500-char window) so emails don't bleed across authors.
    coauthor_patterns = []
    for c_given, c_surname in (coauthors or []):
        if c_given.lower() == given_names.lower() and c_surname.lower() == surname.lower():
            continue
        coauthor_patterns.extend(build_author_name_patterns(c_given, c_surname))

    matched_emails = []
    for pat in author_patterns:
        for m in re.finditer(pat, note_lower):
            snippet = note_text[m.end() : m.end() + 500]
            snippet = snippet.split(";")[0]
            if coauthor_patterns:
                earliest_end = len(snippet)
                snippet_lower = snippet.lower()
                for c_pat in coauthor_patterns:
                    c_match = re.search(c_pat, snippet_lower)
                    if c_match and c_match.start() < earliest_end:
                        earliest_end = c_match.start()
                snippet = snippet[:earliest_end]

            emails = re.findall(EMAIL_REGEX, snippet)
            if emails:
                matched_emails.extend(e.rstrip(".") for e in emails)

    return matched_emails

def parse_pmc_xml_chunks(xml_chunks, author_name, affiliation_filter):
    results = []
    for xml_data in xml_chunks:
        root = ET.fromstring(xml_data)
        for article in root.findall(".//article"):
            doc_id, pub_url, canonical_keys = extract_pmc_identifiers(article)
            pub_date = extract_pmc_pub_date(article)
            title_el = article.find(".//front/article-meta/title-group/article-title")
            title = clean_itertext(title_el) if title_el is not None else "Unknown Title"

            id_elem_map = {}
            aff_authors_map = {}
            for elem in article.findall(".//*[@id]"):
                id_elem_map[elem.attrib["id"]] = elem

            all_contribs = article.findall(".//contrib[@contrib-type='author']")
            coauthors_list = []
            for c in all_contribs:
                s_el = c.find(".//surname")
                g_el = c.find(".//given-names")
                s_txt = s_el.text.strip() if (s_el is not None and s_el.text) else ""
                g_txt = g_el.text.strip() if (g_el is not None and g_el.text) else ""
                coauthors_list.append((g_txt, s_txt))
                for xref in c.findall(".//xref"):
                    rid_attr = xref.attrib.get("rid", "")
                    ref_type = xref.attrib.get("ref-type", "")
                    for single_rid in rid_attr.split():
                        if ref_type == "aff" or (
                            single_rid in id_elem_map and id_elem_map[single_rid].tag == "aff"
                        ):
                            aff_authors_map.setdefault(single_rid, []).append((g_txt, s_txt))

            all_corresp_notes = (
                article.findall(".//corresp")
                + article.findall(".//author-notes//fn")
                + article.findall(".//fn[@fn-type='corresp']")
            )

            for contrib in all_contribs:
                surname_el = contrib.find(".//surname")
                given_el = contrib.find(".//given-names")
                surname = surname_el.text.strip() if (surname_el is not None and surname_el.text) else ""
                given_names = given_el.text.strip() if (given_el is not None and given_el.text) else ""

                if not is_name_match(author_name, given_names, surname):
                    continue

                aff_elements = []
                linked_corresp_elements = []
                for xref in contrib.findall(".//xref"):
                    rid = xref.attrib.get("rid", "")
                    for single_rid in rid.split():
                        target_el = id_elem_map.get(single_rid)
                        if target_el is None:
                            continue
                        if target_el.tag == "aff":
                            aff_elements.append((single_rid, target_el))
                        else:
                            linked_corresp_elements.append(target_el)

                aff_texts = [clean_itertext(e) for _, e in aff_elements if clean_itertext(e)]
                affiliation_display = " | ".join(dict.fromkeys(aff_texts)) if aff_texts else "Not listed"

                all_linked_text = " ".join(
                    clean_itertext(el)
                    for el in ([contrib] + [e for _, e in aff_elements] + linked_corresp_elements)
                )
                if affiliation_filter and affiliation_filter.lower() not in all_linked_text.lower():
                    continue

                author_emails = set()

                # 1. Explicit <email> inside <contrib>
                for email_tag in contrib.findall(".//email"):
                    if email_tag.text:
                        author_emails.add(email_tag.text.strip().rstrip("."))

                # 2. Directly linked <corresp>/<fn> elements (scoped to this author if shared)
                if not author_emails:
                    for el in linked_corresp_elements:
                        note_text = clean_itertext(el)
                        emails_in_el = [e.rstrip(".") for e in re.findall(EMAIL_REGEX, note_text)]
                        if len(set(emails_in_el)) == 1:
                            author_emails.add(emails_in_el[0])
                        elif len(set(emails_in_el)) > 1:
                            scoped = extract_author_email_from_note(
                                note_text, given_names, surname, coauthors=coauthors_list
                            )
                            author_emails.update(scoped)

                # 3. Shared <aff> blocks with parenthesized initials: e.g. "email@uni.jp (R.T.)"
                if not author_emails:
                    for aff_rid, aff_el in aff_elements:
                        aff_text = clean_itertext(aff_el)
                        coauthors_in_aff = aff_authors_map.get(aff_rid, [])
                        for e in extract_email_from_shared_aff(
                            aff_text, given_names, surname, coauthors_in_aff
                        ):
                            author_emails.add(e)

                # 4. Scan all <corresp>/<fn> notes by author name (handles shared/unlinked notes)
                if not author_emails:
                    for note in all_corresp_notes:
                        note_text = clean_itertext(note)
                        for e in extract_author_email_from_note(
                            note_text, given_names, surname, coauthors=coauthors_list
                        ):
                            author_emails.add(e)

                for clean_email in sorted(author_emails):
                    results.append(
                        {
                            "source": "PMC",
                            "author": f"{given_names} {surname}".strip(),
                            "email": clean_email,
                            "affiliation": affiliation_display,
                            "date": pub_date,
                            "doc_id": doc_id,
                            "title": title,
                            "url": pub_url,
                            "canonical_keys": canonical_keys,
                        }
                    )
    return results

def extract_pubmed_pub_date(article_node):
    pub_date = (
        article_node.find(".//Journal/JournalIssue/PubDate")
        or article_node.find(".//ArticleDate")
    )
    if pub_date is None:
        return "Unknown Date"
    year = pub_date.findtext("Year", "").strip()
    month = pub_date.findtext("Month", "").strip()
    day = pub_date.findtext("Day", "").strip()
    if month.isdigit():
        month = month.zfill(2)
    if day.isdigit():
        day = day.zfill(2)
    parts = [p for p in (year, month, day) if p]
    return "-".join(parts) if parts else "Unknown Date"

def parse_pubmed_xml_chunks(xml_chunks, author_name, affiliation_filter):
    results = []
    for xml_data in xml_chunks:
        root = ET.fromstring(xml_data)
        for pubmed_article in root.findall(".//PubmedArticle"):
            pmid = (pubmed_article.findtext(".//MedlineCitation/PMID") or "").strip()
            canonical_keys = set()
            if pmid:
                canonical_keys.add(f"pmid:{pmid}")

            doi = ""
            pmc_id = ""
            for aid in pubmed_article.findall(".//PubmedData/ArticleIdList/ArticleId"):
                id_type = aid.attrib.get("IdType", "").lower()
                val = (aid.text or "").strip()
                if id_type == "doi" and val:
                    doi = val
                    canonical_keys.add(f"doi:{val.lower()}")
                elif id_type == "pmc" and val:
                    pmc_id = val if val.startswith("PMC") else f"PMC{val}"
                    canonical_keys.add(f"pmc:{pmc_id}")

            doc_id = f"PMID:{pmid}" if pmid else (pmc_id or "Unknown")
            pub_url = (
                f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                if pmid
                else (f"https://doi.org/{doi}" if doi else "Unavailable")
            )

            pub_date = extract_pubmed_pub_date(pubmed_article)
            title_el = pubmed_article.find(".//ArticleTitle")
            title = clean_itertext(title_el) if title_el is not None else "Unknown Title"

            for author_el in pubmed_article.findall(".//AuthorList/Author"):
                surname = (author_el.findtext("LastName") or "").strip()
                given_names = (author_el.findtext("ForeName") or "").strip()

                if not is_name_match(author_name, given_names, surname):
                    continue

                aff_texts = [
                    clean_itertext(aff_el)
                    for aff_el in author_el.findall(".//AffiliationInfo/Affiliation")
                    if clean_itertext(aff_el)
                ]
                combined_aff = " | ".join(dict.fromkeys(aff_texts))

                if affiliation_filter and affiliation_filter.lower() not in combined_aff.lower():
                    continue

                author_emails = {
                    m.rstrip(".") for m in re.findall(EMAIL_REGEX, combined_aff)
                }

                # Strip trailing "Electronic address: ..." from displayed affiliation
                clean_affs = [
                    re.sub(
                        r"\s*Electronic address:.*$", "", a, flags=re.IGNORECASE
                    ).strip().rstrip(".")
                    for a in dict.fromkeys(aff_texts)
                ]
                affiliation_display = " | ".join(a for a in clean_affs if a) or "Not listed"

                for clean_email in sorted(author_emails):
                    results.append(
                        {
                            "source": "PubMed",
                            "author": f"{given_names} {surname}".strip(),
                            "email": clean_email,
                            "affiliation": affiliation_display,
                            "date": pub_date,
                            "doc_id": doc_id,
                            "title": title,
                            "url": pub_url,
                            "canonical_keys": canonical_keys,
                        }
                    )
    return results

# ==============================================================================
# 5. Cached Dual-Database Search Orchestrator
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def search_ncbi_author_emails(author_name: str, affiliation: str, max_papers: int):
    aff_clean = affiliation.strip() if affiliation.strip() else None

    pubmed_ids = fetch_ids_tiered("pubmed", author_name, aff_clean, max_papers)
    pmc_ids = fetch_ids_tiered("pmc", author_name, aff_clean, max_papers)

    pubmed_records = []
    if pubmed_ids:
        pm_chunks = batched_efetch("pubmed", pubmed_ids)
        pubmed_records = parse_pubmed_xml_chunks(pm_chunks, author_name, aff_clean)

    pmc_records = []
    if pmc_ids:
        pmc_chunks = batched_efetch("pmc", pmc_ids)
        pmc_records = parse_pmc_xml_chunks(pmc_chunks, author_name, aff_clean)

    # Deduplicate across PubMed & PMC using canonical article keys + email
    merged = []
    seen_entries = set()
    for rec in pubmed_records + pmc_records:
        email_lower = rec["email"].lower()
        keys = rec["canonical_keys"] or {f"title:{rec['title'].lower()[:80]}"}
        if any((k, email_lower) in seen_entries for k in keys):
            continue
        for k in keys:
            seen_entries.add((k, email_lower))
        merged.append({k: v for k, v in rec.items() if k != "canonical_keys"})

    return merged, len(pubmed_ids), len(pmc_ids)

# ==============================================================================
# 6. Streamlit Web UI
# ==============================================================================
st.title("🔬 NCBI Author Email Finder")
st.markdown(
    "Search **PubMed** and **PubMed Central (PMC)** for author-specific contact emails "
    "with strict contributor matching."
)

if "author_input" not in st.session_state:
    st.session_state["author_input"] = ""
if "affiliation_input" not in st.session_state:
    st.session_state["affiliation_input"] = ""
if "max_papers_input" not in st.session_state:
    st.session_state["max_papers_input"] = 100

def clear_inputs():
    st.session_state["author_input"] = ""
    st.session_state["affiliation_input"] = ""
    st.session_state["max_papers_input"] = 100

with st.form("search_form"):
    col1, col2 = st.columns([1.2, 1.5])
    with col1:
        author_input = st.text_input(
            "Author Name *",
            key="author_input",
            placeholder="e.g., Yasuyuki Shirai",
            help="Enter full name (First Last). PubMed searches inverted 'Last, First[fau]' first.",
        )
    with col2:
        affiliation_input = st.text_input(
            "Affiliation / Institution (Optional)",
            key="affiliation_input",
            placeholder="e.g., Kokura Memorial Hospital or Tokyo",
            help="Optional keyword filter applied to the author's affiliation.",
        )

    max_papers = st.slider(
        "Max articles to scan per database",
        min_value=20,
        max_value=300,
        step=20,
        key="max_papers_input",
    )

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        submitted = st.form_submit_button(
            "🔍 Search", type="primary", use_container_width=True
        )
    with btn_col2:
        cleared = st.form_submit_button(
            "🗑️ Clear", on_click=clear_inputs, use_container_width=True
        )

if submitted:
    if not author_input.strip():
        st.warning("Please enter an author name before searching.")
    else:
        try:
            with st.spinner(f"Querying PubMed & PMC for '{author_input.strip()}'..."):
                records, pm_count, pmc_count = search_ncbi_author_emails(
                    author_input.strip(),
                    affiliation_input.strip(),
                    max_papers,
                )

            st.caption(
                f"Scanned **{pm_count}** PubMed articles and **{pmc_count}** PMC full-text articles."
            )

            if not records:
                st.info(
                    f"No email addresses linked specifically to **{author_input.strip()}** were found."
                )
            else:
                unique_emails = sorted({r["email"] for r in records})

                m1, m2 = st.columns(2)
                m1.metric("Unique Emails Found", len(unique_emails))
                m2.metric("Matching Publications", len(records))

                st.subheader("Unique Email Addresses")
                st.code("\n".join(unique_emails), language="text")

                st.subheader("Publication Matches")
                table_rows = [
                    {
                        "Author": r["author"],
                        "Email": r["email"],
                        "Affiliation": r["affiliation"],
                        "Date": r["date"],
                        "Source": r["source"],
                        "ID": r["doc_id"],
                        "Paper Title": r["title"],
                        "Article Link": r["url"],
                    }
                    for r in records
                ]

                st.dataframe(
                    table_rows,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Article Link": st.column_config.LinkColumn(
                            "Article Link", display_text="Open Paper"
                        )
                    },
                )

                csv_buf = io.StringIO()
                writer = csv.DictWriter(
                    csv_buf,
                    fieldnames=[
                        "author",
                        "email",
                        "affiliation",
                        "date",
                        "source",
                        "doc_id",
                        "title",
                        "url",
                    ],
                )
                writer.writeheader()
                writer.writerows(records)

                safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", author_input.strip().lower())
                st.download_button(
                    label="⬇️ Download Results as CSV",
                    data=csv_buf.getvalue(),
                    file_name=f"{safe_slug}_ncbi_emails.csv",
                    mime="text/csv",
                )

        except Exception as err:
            st.error(f"An error occurred while querying NCBI: {err}")
