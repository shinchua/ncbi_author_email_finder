import csv
import io
import re
import threading
import time
import urllib.error
import xml.etree.ElementTree as ET
import streamlit as st
from Bio import Entrez

# ---------------------------------------------------------------------------
# Configuration & Secrets
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PubMed & PMC Author Email Finder",
    page_icon="🔬",
    layout="wide",
)

def configure_entrez():
    email = ""
    api_key = ""
    try:
        email = st.secrets.get("NCBI_EMAIL", "")
        api_key = st.secrets.get("NCBI_API_KEY", "")
    except Exception:
        pass

    Entrez.email = email.strip() if email else "shinasuka.net@gmail.com"
    if api_key and api_key.strip():
        Entrez.api_key = api_key.strip()
        return True
    return False

HAS_API_KEY = configure_entrez()

# ---------------------------------------------------------------------------
# Thread-safe Global Rate Limiter & Retries for NCBI E-utilities
# ---------------------------------------------------------------------------
_RATE_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0
# NCBI allows 3 req/sec without API key, 10 req/sec with API key
_MIN_INTERVAL = 0.12 if HAS_API_KEY else 0.40


def throttled_entrez_call(func, *args, max_retries=3, **kwargs):
    global _LAST_CALL_TS
    for attempt in range(max_retries):
        with _RATE_LOCK:
            now = time.monotonic()
            wait = _MIN_INTERVAL - (now - _LAST_CALL_TS)
            if wait > 0:
                time.sleep(wait)
            _LAST_CALL_TS = time.monotonic()

        try:
            handle = func(*args, **kwargs)
            data = handle.read()
            handle.close()
            return data
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise


def throttled_esearch_ids(db, term, retmax=100, max_retries=3):
    global _LAST_CALL_TS
    for attempt in range(max_retries):
        with _RATE_LOCK:
            now = time.monotonic()
            wait = _MIN_INTERVAL - (now - _LAST_CALL_TS)
            if wait > 0:
                time.sleep(wait)
            _LAST_CALL_TS = time.monotonic()

        try:
            handle = Entrez.esearch(db=db, term=term, retmax=retmax)
            record = Entrez.read(handle)
            handle.close()
            return record.get("IdList", [])
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise


# ---------------------------------------------------------------------------
# Text & Name Normalization Helpers
# ---------------------------------------------------------------------------
EMAIL_REGEX = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"


def clean_itertext(elem):
    """Joins XML text nodes with spaces so adjacent tags don't merge."""
    return " ".join(t.strip() for t in elem.itertext() if t.strip())


def tokenize_name(name_str):
    """Splits names on spaces, commas, and hyphens into lowercase tokens."""
    return [
        part
        for part in re.split(r"[\s,-]+", name_str.lower().strip())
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


def build_search_queries(author_name, affiliation=None):
    """
    Builds tiered queries prioritizing full first-name + surname matches
    before falling back to initial-only queries so common surnames with
    shared initials (e.g., Hirofumi Hashimoto vs H. Hashimoto) are not
    drowned out past retmax.
    """
    tokens = [part for part in re.split(r"[\s,-]+", author_name.strip()) if part]
    queries = []

    if len(tokens) >= 2:
        first_token = tokens[0]
        surname_token = tokens[-1]
        first_initial = first_token[0]

        # Tier 1: Full given name + surname (exact phrase & field-combined)
        queries.append(
            f'("{first_token} {surname_token}"[Author] OR '
            f'"{surname_token} {first_token}"[Author] OR '
            f'({first_token}[Author] AND {surname_token}[Author]))'
        )
        # Tier 2: Initial-based fallback (for older records indexed only with initials)
        queries.append(f"({surname_token} {first_initial}[Author])")
    else:
        queries.append(f"{author_name.strip()}[Author]")

    if affiliation and affiliation.strip():
        aff = affiliation.strip()
        queries = [f"{q} AND {aff}[Affiliation]" for q in queries]

    return queries


def fetch_ids_tiered(db, author_name, affiliation=None, max_papers=100):
    """
    Runs Tier 1 (full name) first; only runs Tier 2 (initials) if Tier 1
    has fewer results than max_papers, preserving full-name matches at the top.
    """
    queries = build_search_queries(author_name, affiliation)
    seen = set()
    ordered_ids = []

    for q in queries:
        remaining = max_papers - len(ordered_ids)
        if remaining <= 0:
            break
        ids = throttled_esearch_ids(db=db, term=q, retmax=remaining)
        for doc_id in ids:
            if doc_id not in seen:
                seen.add(doc_id)
                ordered_ids.append(doc_id)
        # If Tier 1 already returned substantial full-name hits, skip noisy initial expansion
        if len(ordered_ids) >= 25:
            break

    return ordered_ids


# ---------------------------------------------------------------------------
# PMC XML Parsing & Extraction
# ---------------------------------------------------------------------------
def extract_pmc_pub_date(article):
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


def extract_pmc_identifiers(article):
    """Safely extracts PMCID, PMID, and DOI from <front><article-meta> without index fallback."""
    article_meta = article.find(".//front/article-meta")
    if article_meta is None:
        article_meta = article

    pmc_raw = ""
    for pub_type in ("pmcid", "pmc", "pmc-uid"):
        el = article_meta.find(f"./article-id[@pub-id-type='{pub_type}']")
        if el is not None and el.text and el.text.strip():
            pmc_raw = el.text.replace("PMC", "").strip()
            break

    pmid_el = article_meta.find("./article-id[@pub-id-type='pmid']")
    pmid = pmid_el.text.strip() if (pmid_el is not None and pmid_el.text) else ""

    doi_el = article_meta.find("./article-id[@pub-id-type='doi']")
    doi = doi_el.text.strip() if (doi_el is not None and doi_el.text) else ""

    if pmc_raw:
        pmc_id = f"PMC{pmc_raw}"
        url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc_id}/"
        canonical_key = f"pmid:{pmid}" if pmid else (f"doi:{doi.lower()}" if doi else f"pmc:{pmc_id}")
        return pmc_id, url, canonical_key

    if pmid:
        return f"PMID:{pmid}", f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", f"pmid:{pmid}"

    if doi:
        return f"DOI:{doi}", f"https://doi.org/{doi}", f"doi:{doi.lower()}"

    return "Unknown", "Unavailable", ""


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


def extract_author_email_from_note(note_text, given_names, surname, all_authors=None):
    """Extracts the email associated with this author in a correspondence note, supporting long postal blocks."""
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

    all_note_emails = [e.rstrip(".") for e in re.findall(EMAIL_REGEX, note_text)]
    if len(all_note_emails) == 1:
        return all_note_emails

    # Build stop patterns for other co-authors so long windows don't bleed into the next author's email
    other_author_patterns = []
    if all_authors:
        for og, osur in all_authors:
            if og.lower() == given_names.lower() and osur.lower() == surname.lower():
                continue
            og_parts = tokenize_name(og)
            os_parts = tokenize_name(osur)
            if og_parts and os_parts:
                og_full = r"\s+".join(re.escape(p) for p in og_parts)
                os_full = r"[-\s]+".join(re.escape(p) for p in os_parts)
                other_author_patterns.append(rf"\b{og_full}\s+{os_full}\b")
                other_author_patterns.append(rf"\b{os_full}[,\s]+{og_full}\b")

    matched_emails = []
    for m in name_matches:
        snippet = note_text[m.end() : m.end() + 500]
        snippet = snippet.split(";")[0]
        if other_author_patterns:
            stop_idx = len(snippet)
            snippet_lower = snippet.lower()
            for opat in other_author_patterns:
                om = re.search(opat, snippet_lower)
                if om and om.start() < stop_idx:
                    stop_idx = om.start()
            snippet = snippet[:stop_idx]

        emails = re.findall(EMAIL_REGEX, snippet)
        if emails:
            matched_emails.extend(e.rstrip(".") for e in emails)

    return matched_emails


def search_pmc(author_name, affiliation=None, max_papers=100):
    pmc_ids = fetch_ids_tiered("pmc", author_name, affiliation, max_papers=max_papers)
    if not pmc_ids:
        return []

    results = []
    batch_size = 50
    for i in range(0, len(pmc_ids), batch_size):
        batch = pmc_ids[i : i + batch_size]
        xml_data = throttled_entrez_call(Entrez.efetch, db="pmc", id=batch, retmode="xml")
        root = ET.fromstring(xml_data)

        for article in root.findall(".//article"):
            record_id, pub_url, canonical_key = extract_pmc_identifiers(article)
            pub_date = extract_pmc_pub_date(article)
            title_el = article.find(".//article-title")
            title = clean_itertext(title_el) if title_el is not None else "Unknown Title"

            id_elem_map = {}
            aff_authors_map = {}
            claimed_corresp_ids = set()

            for elem in article.findall(".//*[@id]"):
                id_elem_map[elem.attrib["id"]] = elem

            all_contribs = article.findall(".//contrib[@contrib-type='author']")
            all_author_names = []
            for c in all_contribs:
                s_el = c.find(".//surname")
                g_el = c.find(".//given-names")
                s_txt = s_el.text.strip() if (s_el is not None and s_el.text) else ""
                g_txt = g_el.text.strip() if (g_el is not None and g_el.text) else ""
                all_author_names.append((g_txt, s_txt))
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

                all_linked_text = " ".join(
                    clean_itertext(el)
                    for el in ([contrib] + [e for _, e in aff_elements] + corresp_elements)
                )
                if affiliation and affiliation.strip().lower() not in all_linked_text.lower():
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
                            note_text, given_names, surname, all_authors=all_author_names
                        ):
                            author_emails.add(e)

                for clean_email in author_emails:
                    results.append(
                        {
                            "author": f"{given_names} {surname}".strip(),
                            "email": clean_email,
                            "date": pub_date,
                            "source": "PMC",
                            "record_id": record_id,
                            "title": title,
                            "url": pub_url,
                            "canonical_key": canonical_key or f"title:{title.lower()}",
                        }
                    )

    return results


# ---------------------------------------------------------------------------
# PubMed XML Parsing & Extraction
# ---------------------------------------------------------------------------
MONTH_MAP = {
    "jan": "01", "feb": "02", "mar": "03", "apr": "04",
    "may": "05", "jun": "06", "jul": "07", "aug": "08",
    "sep": "09", "oct": "10", "nov": "11", "dec": "12",
}


def extract_pubmed_pub_date(article):
    pub_date = (
        article.find(".//ArticleDate[@DateType='Electronic']")
        or article.find(".//Journal/JournalIssue/PubDate")
    )
    if pub_date is None:
        return "Unknown Date"

    year = pub_date.findtext("Year", "").strip()
    month = pub_date.findtext("Month", "").strip()
    day = pub_date.findtext("Day", "").strip()

    if month:
        m_low = month.lower()[:3]
        if m_low in MONTH_MAP:
            month = MONTH_MAP[m_low]
        elif month.isdigit():
            month = month.zfill(2)

    if day.isdigit():
        day = day.zfill(2)

    parts = [p for p in (year, month, day) if p]
    return "-".join(parts) if parts else "Unknown Date"


def search_pubmed(author_name, affiliation=None, max_papers=100):
    pmids = fetch_ids_tiered("pubmed", author_name, affiliation, max_papers=max_papers)
    if not pmids:
        return []

    results = []
    batch_size = 50
    for i in range(0, len(pmids), batch_size):
        batch = pmids[i : i + batch_size]
        xml_data = throttled_entrez_call(Entrez.efetch, db="pubmed", id=batch, retmode="xml")
        root = ET.fromstring(xml_data)

        for pubmed_article in root.findall(".//PubmedArticle"):
            pmid_el = pubmed_article.find(".//MedlineCitation/PMID")
            pmid = pmid_el.text.strip() if (pmid_el is not None and pmid_el.text) else ""
            pub_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "Unavailable"

            doi = ""
            for aid in pubmed_article.findall(".//PubmedData/ArticleIdList/ArticleId"):
                if aid.attrib.get("IdType") == "doi" and aid.text:
                    doi = aid.text.strip()
                    break

            canonical_key = (
                f"pmid:{pmid}"
                if pmid
                else (f"doi:{doi.lower()}" if doi else "")
            )

            title_el = pubmed_article.find(".//ArticleTitle")
            title = clean_itertext(title_el) if title_el is not None else "Unknown Title"
            pub_date = extract_pubmed_pub_date(pubmed_article)

            for author_el in pubmed_article.findall(".//AuthorList/Author"):
                last_el = author_el.find("LastName")
                fore_el = author_el.find("ForeName")
                surname = last_el.text.strip() if (last_el is not None and last_el.text) else ""
                given_names = fore_el.text.strip() if (fore_el is not None and fore_el.text) else ""

                if not is_name_match(author_name, given_names, surname):
                    continue

                aff_texts = [
                    clean_itertext(aff_el)
                    for aff_el in author_el.findall(".//AffiliationInfo/Affiliation")
                ]
                combined_aff = " ".join(aff_texts)

                if affiliation and affiliation.strip().lower() not in combined_aff.lower():
                    continue

                author_emails = set()
                for aff_str in aff_texts:
                    for match in re.findall(EMAIL_REGEX, aff_str):
                        author_emails.add(match.rstrip("."))

                for clean_email in author_emails:
                    results.append(
                        {
                            "author": f"{given_names} {surname}".strip(),
                            "email": clean_email,
                            "date": pub_date,
                            "source": "PubMed",
                            "record_id": f"PMID:{pmid}" if pmid else "Unknown",
                            "title": title,
                            "url": pub_url,
                            "canonical_key": canonical_key or f"title:{title.lower()}",
                        }
                    )

    return results


# ---------------------------------------------------------------------------
# Combined Cached Search
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def find_author_emails(author_name, affiliation="", max_papers=100):
    aff_arg = affiliation.strip() if affiliation and affiliation.strip() else None

    pmc_hits = search_pmc(author_name, affiliation=aff_arg, max_papers=max_papers)
    pubmed_hits = search_pubmed(author_name, affiliation=aff_arg, max_papers=max_papers)

    # Deduplicate by (canonical_key, email), preferring PMC links when both exist
    merged = {}
    for item in pmc_hits + pubmed_hits:
        dedup_key = (item["canonical_key"], item["email"].lower())
        if dedup_key not in merged:
            merged[dedup_key] = item

    rows = list(merged.values())
    rows.sort(key=lambda r: r["date"], reverse=True)
    return rows


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.title("PubMed & PMC Author Email Finder")
st.caption(
    "Searches both PubMed and PubMed Central (PMC) for corresponding author email addresses."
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
            "Affiliation / Institution (optional)",
            placeholder="e.g., Osaka Metropolitan University",
        )

    max_papers_input = st.slider(
        "Max articles per database (PubMed & PMC)",
        min_value=20,
        max_value=200,
        value=100,
        step=20,
    )
    submitted = st.form_submit_button("Search Emails", type="primary")

if submitted:
    if not author_input or not author_input.strip():
        st.warning("Please enter an author name before searching.")
    else:
        with st.spinner(f"Searching PubMed and PMC for '{author_input.strip()}'..."):
            try:
                results = find_author_emails(
                    author_input.strip(),
                    affiliation_input.strip(),
                    max_papers=max_papers_input,
                )
            except Exception as err:
                st.error(f"NCBI API error: {err}")
                results = []

        if results:
            unique_emails = sorted({r["email"] for r in results})
            st.success(
                f"Found {len(unique_emails)} unique email(s) across {len(results)} publication match(es)."
            )

            st.subheader("Unique Emails Found")
            st.code("\n".join(unique_emails), language="text")

            st.subheader("Publication Matches")
            display_rows = [
                {
                    "Author": r["author"],
                    "Email": r["email"],
                    "Date": r["date"],
                    "Source": r["source"],
                    "Record ID": r["record_id"],
                    "Paper Title": r["title"],
                    "URL": r["url"],
                }
                for r in results
            ]
            st.dataframe(
                display_rows,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "URL": st.column_config.LinkColumn("Article Link"),
                },
            )

            # Pure-stdlib CSV export (no pandas dependency)
            csv_buffer = io.StringIO()
            writer = csv.DictWriter(
                csv_buffer,
                fieldnames=["Author", "Email", "Date", "Source", "Record ID", "Paper Title", "URL"],
            )
            writer.writeheader()
            writer.writerows(display_rows)

            st.download_button(
                label="Download Results as CSV",
                data=csv_buffer.getvalue(),
                file_name=f"{author_input.strip().replace(' ', '_').lower()}_emails.csv",
                mime="text/csv",
            )
        else:
            st.info(
                f"No email addresses linked specifically to '{author_input.strip()}' were found."
            )
