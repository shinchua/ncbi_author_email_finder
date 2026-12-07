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
    page_title="NCBI Author Email Finder",
    page_icon="🔬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Thread-safe Global Rate Limiter for NCBI Entrez API
# NCBI allows up to 3 req/sec without an API key, or 10 req/sec with one.
# ---------------------------------------------------------------------------
_RATE_LOCK = threading.Lock()
_LAST_REQUEST_TIME = 0.0


def configure_entrez():
    """Loads NCBI credentials from Streamlit secrets (with safe fallback)."""
    email = ""
    api_key = ""
    try:
        email = st.secrets.get("NCBI_EMAIL", "").strip()
        api_key = st.secrets.get("NCBI_API_KEY", "").strip()
    except Exception:
        pass

    Entrez.email = email if email else "shinasuka.net@gmail.com"
    if api_key:
        Entrez.api_key = api_key
    return bool(api_key)


def throttled_entrez_call(fn, *args, max_retries=3, **kwargs):
    """Enforces NCBI rate limits across concurrent sessions and retries 429/5xx."""
    global _LAST_REQUEST_TIME
    has_api_key = configure_entrez()
    min_interval = (1.0 / 8.5) if has_api_key else (1.0 / 2.5)

    for attempt in range(max_retries):
        with _RATE_LOCK:
            now = time.monotonic()
            wait = min_interval - (now - _LAST_REQUEST_TIME)
            if wait > 0:
                time.sleep(wait)
            _LAST_REQUEST_TIME = time.monotonic()

        try:
            return fn(*args, **kwargs)
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(1.5 * (2 ** attempt))
                continue
            raise
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(1.0 * (2 ** attempt))
                continue
            raise


# ---------------------------------------------------------------------------
# Text & Name Normalization Helpers
# ---------------------------------------------------------------------------
EMAIL_REGEX = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"


def clean_itertext(elem):
    """Joins XML text nodes with spaces so adjacent tags don't merge."""
    if elem is None:
        return ""
    return " ".join(t.strip() for t in elem.itertext() if t.strip())


def tokenize_name(name_str):
    """Splits names on spaces, commas, and hyphens into lowercase tokens."""
    if not name_str:
        return []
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


def build_author_initials_set(given_names, surname):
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


def clean_affiliation_text(raw_aff):
    """Strips inline email addresses and 'Electronic address:' suffixes."""
    if not raw_aff:
        return ""
    cleaned = re.sub(
        r"(?:Electronic address|E-mail|Email)\s*:\s*" + EMAIL_REGEX + r"\.?",
        "",
        raw_aff,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(EMAIL_REGEX, "", cleaned)
    cleaned = re.sub(r"\s*;\s*$", "", cleaned).strip(" .,;")
    return re.sub(r"\s{2,}", " ", cleaned)


# ---------------------------------------------------------------------------
# Tiered Query Builders (Full Name First -> Initial Top-up -> Broad Fallback)
# ---------------------------------------------------------------------------
def build_pubmed_queries(author_name, affiliation=None):
    """Builds tiered PubMed queries using [fau] for full names and [Author] for initials."""
    tokens = [part for part in re.split(r"[\s,-]+", author_name.strip()) if part]
    aff_clause = f" AND {affiliation.strip()}[Affiliation]" if affiliation else ""

    queries = []
    if len(tokens) >= 2:
        first_token = tokens[0]
        surname_token = tokens[-1]
        first_initial = first_token[0]

        # Tier 1: Exact Full Author Name ([fau])
        q_full = f'"{author_name.strip()}"[fau]{aff_clause}'
        queries.append(q_full)

        # Tier 2: Surname + First Initial ([Author]) to catch papers indexing initials only
        q_init = f"({surname_token} {first_initial}[Author] OR ({first_token}[fau] AND {surname_token}[Author])){aff_clause}"
        if q_init not in queries:
            queries.append(q_init)

        # Tier 3: Broad token search
        q_broad = "(" + " AND ".join(f'"{t}"' for t in tokens) + ")" + aff_clause
        if q_broad not in queries:
            queries.append(q_broad)
    else:
        queries.append(f"{author_name.strip()}[Author]{aff_clause}")

    return queries


def build_pmc_queries(author_name, affiliation=None):
    """Builds tiered PMC queries prioritizing full given name + surname first."""
    tokens = [part for part in re.split(r"[\s,-]+", author_name.strip()) if part]
    aff_clause = f" AND {affiliation.strip()}[Affiliation]" if affiliation else ""

    queries = []
    if len(tokens) >= 2:
        first_token = tokens[0]
        surname_token = tokens[-1]
        first_initial = first_token[0]

        # Tier 1: Full given name + surname in [Author]
        q_full = (
            f'("{first_token} {surname_token}"[Author] OR '
            f'({first_token}[Author] AND {surname_token}[Author])){aff_clause}'
        )
        queries.append(q_full)

        # Tier 2: Surname + First Initial
        q_init = f"{surname_token} {first_initial}[Author]{aff_clause}"
        if q_init not in queries:
            queries.append(q_init)

        # Tier 3: Broad token search
        q_broad = "(" + " AND ".join(f'"{t}"' for t in tokens) + ")" + aff_clause
        if q_broad not in queries:
            queries.append(q_broad)
    else:
        queries.append(f"{author_name.strip()}[Author]{aff_clause}")

    return queries


def fetch_ids_tiered(db, queries, max_papers):
    """Executes tiered queries in order and tops up unique IDs up to max_papers."""
    collected_ids = []
    seen = set()

    for query in queries:
        if len(collected_ids) >= max_papers:
            break
        remaining = max_papers - len(collected_ids)
        handle = throttled_entrez_call(
            Entrez.esearch, db=db, term=query, retmax=remaining, sort="relevance"
        )
        results = Entrez.read(handle)
        handle.close()

        for doc_id in results.get("IdList", []):
            if doc_id not in seen:
                seen.add(doc_id)
                collected_ids.append(doc_id)

        # If Tier 1 already returned substantial hits, only top up if needed
        if len(collected_ids) >= max_papers:
            break

    return collected_ids


# ---------------------------------------------------------------------------
# PMC Extraction Helpers
# ---------------------------------------------------------------------------
def extract_pmc_date(article):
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
    """Safely extracts canonical identifiers & URL from <front><article-meta>."""
    article_meta = article.find(".//front/article-meta")
    if article_meta is None:
        return "Unknown", "Unavailable"

    pmcid = ""
    for pub_type in ("pmcid", "pmc", "pmc-uid"):
        el = article_meta.find(f"./article-id[@pub-id-type='{pub_type}']")
        if el is not None and el.text:
            raw_num = el.text.replace("PMC", "").strip()
            if raw_num:
                pmcid = f"PMC{raw_num}"
                break

    pmid_el = article_meta.find("./article-id[@pub-id-type='pmid']")
    pmid = pmid_el.text.strip() if (pmid_el is not None and pmid_el.text) else ""

    doi_el = article_meta.find("./article-id[@pub-id-type='doi']")
    doi = doi_el.text.strip() if (doi_el is not None and doi_el.text) else ""

    if pmcid:
        canonical = f"PMC:{pmcid}" if not pmid else f"PMID:{pmid}"
        return canonical, f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
    if pmid:
        return f"PMID:{pmid}", f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    if doi:
        return f"DOI:{doi}", f"https://doi.org/{doi}"
    return "Unknown", "Unavailable"


def extract_email_from_shared_aff(aff_text, given_names, surname, all_authors_in_aff):
    """Extracts MDPI-style parenthesized initial-tagged emails from shared <aff> blocks."""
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


def build_author_name_patterns(given_names, surname):
    """Builds regex patterns matching full name, reversed name, and initial + surname."""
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


def extract_author_email_from_note(note_text, given_names, surname, all_article_authors=None):
    """Extracts ONLY the email belonging to the target author inside a <corresp> note."""
    note_lower = note_text.lower()
    author_patterns = build_author_name_patterns(given_names, surname)
    if not author_patterns:
        return []

    all_emails_in_note = [e.rstrip(".") for e in re.findall(EMAIL_REGEX, note_text)]
    if not all_emails_in_note:
        return []

    # Check if the target author is mentioned anywhere in this note
    target_matches = []
    for pat in author_patterns:
        for m in re.finditer(pat, note_lower):
            target_matches.append((m.start(), m.end()))

    if not target_matches:
        return []

    # If the note has only ONE unique email and mentions this author, return it directly
    unique_note_emails = list(dict.fromkeys(all_emails_in_note))
    if len(unique_note_emails) == 1:
        return unique_note_emails

    # Otherwise, multiple emails exist (e.g., Elsevier multi-author <corresp>).
    # Bound the window after the target author's name by the next co-author's name or semicolon.
    coauthor_positions = []
    if all_article_authors:
        for other_given, other_surname in all_article_authors:
            if (
                other_given.lower() == given_names.lower()
                and other_surname.lower() == surname.lower()
            ):
                continue
            for c_pat in build_author_name_patterns(other_given, other_surname):
                for cm in re.finditer(c_pat, note_lower):
                    coauthor_positions.append(cm.start())

    matched_emails = []
    for _, end_pos in target_matches:
        next_boundaries = [end_pos + 500]
        semi_idx = note_text.find(";", end_pos)
        if semi_idx != -1:
            next_boundaries.append(semi_idx)
        for c_pos in coauthor_positions:
            if c_pos > end_pos:
                next_boundaries.append(c_pos)

        stop_pos = min(next_boundaries)
        snippet = note_text[end_pos:stop_pos]
        emails = re.findall(EMAIL_REGEX, snippet)
        if emails:
            matched_emails.extend(e.rstrip(".") for e in emails)

    return matched_emails


def search_pmc(author_name, affiliation=None, max_papers=100):
    queries = build_pmc_queries(author_name, affiliation)
    pmc_ids = fetch_ids_tiered("pmc", queries, max_papers)
    if not pmc_ids:
        return []

    records = []
    batch_size = 50
    for start in range(0, len(pmc_ids), batch_size):
        batch = pmc_ids[start : start + batch_size]
        fetch_handle = throttled_entrez_call(
            Entrez.efetch, db="pmc", id=batch, retmode="xml"
        )
        xml_data = fetch_handle.read()
        fetch_handle.close()

        root = ET.fromstring(xml_data)
        for article in root.findall(".//article"):
            canonical_id, pub_url = extract_pmc_identifiers(article)
            pub_date = extract_pmc_date(article)
            title_el = article.find(".//article-title")
            title = clean_itertext(title_el) or "Unknown Title"

            id_elem_map = {}
            aff_authors_map = {}
            for elem in article.findall(".//*[@id]"):
                id_elem_map[elem.attrib["id"]] = elem

            all_contribs = article.findall(".//contrib[@contrib-type='author']")
            all_article_authors = []
            for c in all_contribs:
                s_el = c.find(".//surname")
                g_el = c.find(".//given-names")
                s_txt = s_el.text.strip() if (s_el is not None and s_el.text) else ""
                g_txt = g_el.text.strip() if (g_el is not None and g_el.text) else ""
                if s_txt or g_txt:
                    all_article_authors.append((g_txt, s_txt))
                for xref in c.findall(".//xref"):
                    rid_attr = xref.attrib.get("rid", "")
                    ref_type = xref.attrib.get("ref-type", "")
                    for single_rid in rid_attr.split():
                        if ref_type == "aff" or (
                            single_rid in id_elem_map
                            and id_elem_map[single_rid].tag == "aff"
                        ):
                            aff_authors_map.setdefault(single_rid, []).append(
                                (g_txt, s_txt)
                            )

            all_corresp_notes = (
                article.findall(".//corresp")
                + article.findall(".//author-notes//fn")
                + article.findall(".//fn[@fn-type='corresp']")
            )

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

                # Also capture inline <aff> inside <contrib> if present
                inline_affs = [clean_itertext(a) for a in contrib.findall(".//aff")]
                linked_affs = [clean_itertext(e) for _, e in aff_elements]
                aff_texts = [t for t in (linked_affs + inline_affs) if t]

                all_linked_text = " ".join(
                    clean_itertext(el)
                    for el in ([contrib] + [e for _, e in aff_elements] + corresp_elements)
                )
                if affiliation and affiliation.lower() not in all_linked_text.lower():
                    continue

                cleaned_aff = " | ".join(
                    dict.fromkeys(
                        clean_affiliation_text(t)
                        for t in aff_texts
                        if clean_affiliation_text(t)
                    )
                )

                author_emails = set()

                # 1. Explicit <email> tags directly inside <contrib> or linked <corresp>/<fn>
                for el in corresp_elements:
                    el_text = clean_itertext(el)
                    emails_in_el = [
                        et.text.strip().rstrip(".")
                        for et in el.findall(".//email")
                        if et.text
                    ]
                    if len(emails_in_el) <= 1:
                        author_emails.update(emails_in_el)
                    else:
                        # Shared <corresp> block with multiple emails: isolate by author name
                        scoped = extract_author_email_from_note(
                            el_text, given_names, surname, all_article_authors
                        )
                        author_emails.update(scoped if scoped else emails_in_el)

                # 2. Fallback regex on <contrib> and linked <corresp>/<fn>
                if not author_emails:
                    for el in corresp_elements:
                        c_text = clean_itertext(el)
                        raw_matches = [
                            m.rstrip(".") for m in re.findall(EMAIL_REGEX, c_text)
                        ]
                        if len(set(raw_matches)) <= 1:
                            author_emails.update(raw_matches)
                        else:
                            author_emails.update(
                                extract_author_email_from_note(
                                    c_text, given_names, surname, all_article_authors
                                )
                            )

                # 3. Shared <aff> blocks with parenthesized initials: e.g. "foo@bar.jp (R.T.)"
                if not author_emails:
                    for aff_rid, aff_el in aff_elements:
                        aff_text = clean_itertext(aff_el)
                        coauthors_in_aff = aff_authors_map.get(aff_rid, [])
                        for e in extract_email_from_shared_aff(
                            aff_text, given_names, surname, coauthors_in_aff
                        ):
                            author_emails.add(e)

                # 4. Scan ALL <corresp> / <fn> notes by author name (handles shared or unlinked notes)
                if not author_emails:
                    for note in all_corresp_notes:
                        note_text = clean_itertext(note)
                        for e in extract_author_email_from_note(
                            note_text, given_names, surname, all_article_authors
                        ):
                            author_emails.add(e)

                for clean_email in sorted(author_emails):
                    records.append(
                        {
                            "canonical_id": canonical_id,
                            "author": f"{given_names} {surname}".strip(),
                            "email": clean_email,
                            "affiliation": cleaned_aff or "Not listed",
                            "date": pub_date,
                            "source": "PMC",
                            "title": title,
                            "url": pub_url,
                        }
                    )

    return records


# ---------------------------------------------------------------------------
# PubMed Extraction Helpers
# ---------------------------------------------------------------------------
MONTH_MAP = {
    "jan": "01", "feb": "02", "mar": "03", "apr": "04",
    "may": "05", "jun": "06", "jul": "07", "aug": "08",
    "sep": "09", "oct": "10", "nov": "11", "dec": "12",
}


def extract_pubmed_date(article):
    pub_date = (
        article.find(".//Journal/JournalIssue/PubDate")
        or article.find(".//ArticleDate")
    )
    if pub_date is None:
        return "Unknown Date"

    year = pub_date.findtext("Year", "").strip()
    month = pub_date.findtext("Month", "").strip()
    day = pub_date.findtext("Day", "").strip()

    if month.isdigit():
        month = month.zfill(2)
    elif month[:3].lower() in MONTH_MAP:
        month = MONTH_MAP[month[:3].lower()]

    if day.isdigit():
        day = day.zfill(2)

    parts = [p for p in (year, month, day) if p]
    return "-".join(parts) if parts else "Unknown Date"


def search_pubmed(author_name, affiliation=None, max_papers=100):
    queries = build_pubmed_queries(author_name, affiliation)
    pmids = fetch_ids_tiered("pubmed", queries, max_papers)
    if not pmids:
        return []

    records = []
    batch_size = 50
    for start in range(0, len(pmids), batch_size):
        batch = pmids[start : start + batch_size]
        fetch_handle = throttled_entrez_call(
            Entrez.efetch, db="pubmed", id=batch, retmode="xml"
        )
        xml_data = fetch_handle.read()
        fetch_handle.close()

        root = ET.fromstring(xml_data)
        for pubmed_article in root.findall(".//PubmedArticle"):
            pmid_el = pubmed_article.find(".//MedlineCitation/PMID")
            pmid = pmid_el.text.strip() if (pmid_el is not None and pmid_el.text) else ""
            if not pmid:
                continue

            canonical_id = f"PMID:{pmid}"
            pub_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            pub_date = extract_pubmed_date(pubmed_article)
            title_el = pubmed_article.find(".//ArticleTitle")
            title = clean_itertext(title_el) or "Unknown Title"

            for author_el in pubmed_article.findall(".//AuthorList/Author"):
                last_name = author_el.findtext("LastName", "").strip()
                fore_name = author_el.findtext("ForeName", "").strip()

                if not is_name_match(author_name, fore_name, last_name):
                    continue

                aff_strings = [
                    clean_itertext(aff_el)
                    for aff_el in author_el.findall(".//AffiliationInfo/Affiliation")
                ]
                combined_aff = " ".join(aff_strings)

                if affiliation and affiliation.lower() not in combined_aff.lower():
                    continue

                cleaned_aff = " | ".join(
                    dict.fromkeys(
                        clean_affiliation_text(t)
                        for t in aff_strings
                        if clean_affiliation_text(t)
                    )
                )

                author_emails = set()
                for aff_text in aff_strings:
                    for match in re.findall(EMAIL_REGEX, aff_text):
                        author_emails.add(match.rstrip("."))

                for clean_email in sorted(author_emails):
                    records.append(
                        {
                            "canonical_id": canonical_id,
                            "author": f"{fore_name} {last_name}".strip(),
                            "email": clean_email,
                            "affiliation": cleaned_aff or "Not listed",
                            "date": pub_date,
                            "source": "PubMed",
                            "title": title,
                            "url": pub_url,
                        }
                    )

    return records


# ---------------------------------------------------------------------------
# Cached Combined Search
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def search_ncbi_cached(author_name, affiliation, max_papers):
    pmc_records = search_pmc(author_name, affiliation or None, max_papers)
    pubmed_records = search_pubmed(author_name, affiliation or None, max_papers)

    deduped = {}
    for rec in pmc_records + pubmed_records:
        key = (rec["email"].lower(), rec["canonical_id"])
        if key not in deduped:
            deduped[key] = rec
        else:
            existing = deduped[key]
            if rec["source"] not in existing["source"]:
                existing["source"] = f"{existing['source']} + {rec['source']}"
            if (
                existing["affiliation"] == "Not listed"
                and rec["affiliation"] != "Not listed"
            ):
                existing["affiliation"] = rec["affiliation"]

    results = list(deduped.values())
    results.sort(key=lambda r: r["date"], reverse=True)
    return results


def records_to_csv(records):
    output = io.StringIO()
    fieldnames = [
        "author",
        "email",
        "affiliation",
        "date",
        "source",
        "canonical_id",
        "title",
        "url",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for row in records:
        writer.writerow({k: row.get(k, "") for k in fieldnames})
    return output.getvalue().encode("utf-8")


# ---------------------------------------------------------------------------
# Streamlit User Interface
# ---------------------------------------------------------------------------
st.title("🔬 NCBI Author Email Finder")
st.caption(
    "Searches **PubMed** and **PubMed Central (PMC)** using full-name-first tiered queries "
    "to extract author-linked email addresses, affiliations, and publication links."
)

if "author_input" not in st.session_state:
    st.session_state.author_input = ""
if "aff_input" not in st.session_state:
    st.session_state.aff_input = ""
if "max_papers_input" not in st.session_state:
    st.session_state.max_papers_input = 100


def clear_inputs():
    st.session_state.author_input = ""
    st.session_state.aff_input = ""
    st.session_state.max_papers_input = 100


with st.form("search_form"):
    col1, col2 = st.columns([1.2, 1.2])
    with col1:
        author_name = st.text_input(
            "Author Name *",
            key="author_input",
            placeholder="e.g., Yasuyuki Shirai",
        )
    with col2:
        affiliation = st.text_input(
            "Affiliation / Institution (optional)",
            key="aff_input",
            placeholder="e.g., Kokura Memorial Hospital",
        )

    max_papers = st.slider(
        "Max articles to inspect per database",
        min_value=20,
        max_value=200,
        step=20,
        key="max_papers_input",
    )

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        submitted = st.form_submit_button(
            "🔍 Search", type="primary", use_container_width=True
        )
    with btn_col2:
        st.form_submit_button(
            "🧹 Clear", on_click=clear_inputs, use_container_width=True
        )

if submitted:
    clean_author = author_name.strip()
    clean_aff = affiliation.strip()

    if not clean_author:
        st.warning("Please enter an author name before searching.")
    else:
        with st.spinner(
            f"Querying PubMed and PMC for **{clean_author}**..."
        ):
            try:
                results = search_ncbi_cached(clean_author, clean_aff, max_papers)
            except Exception as err:
                st.error(f"NCBI API request failed: {err}")
                results = []

        if not results:
            st.info(
                f"No email addresses linked specifically to **{clean_author}** were found."
            )
        else:
            unique_emails = sorted({r["email"] for r in results})
            m1, m2 = st.columns(2)
            m1.metric("Unique Email(s) Found", len(unique_emails))
            m2.metric("Matching Publications", len(results))

            st.subheader("Unique Email Addresses")
            for em in unique_emails:
                st.code(em, language=None)

            st.subheader("Publication Matches")
            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True,
                column_order=[
                    "author",
                    "email",
                    "affiliation",
                    "date",
                    "source",
                    "title",
                    "url",
                ],
                column_config={
                    "author": st.column_config.TextColumn("Author"),
                    "email": st.column_config.TextColumn("Email"),
                    "affiliation": st.column_config.TextColumn("Affiliation"),
                    "date": st.column_config.TextColumn("Date"),
                    "source": st.column_config.TextColumn("Source"),
                    "title": st.column_config.TextColumn("Publication Title"),
                    "url": st.column_config.LinkColumn(
                        "Article Link", display_text="Open Article"
                    ),
                },
            )

            st.download_button(
                label="⬇️ Download Results (CSV)",
                data=records_to_csv(results),
                file_name=f"{clean_author.lower().replace(' ', '_')}_ncbi_emails.csv",
                mime="text/csv",
            )
