import re
import time
import threading
import urllib.error
import xml.etree.ElementTree as ET
from Bio import Entrez
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NCBI Author Email Finder",
    page_icon="🔬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Secrets & Rate Limiter Setup
# ---------------------------------------------------------------------------
DEFAULT_EMAIL = "shinasuka.net@gmail.com"
_RATE_LOCK = threading.Lock()
_LAST_REQUEST_TS = 0.0


def configure_entrez():
    """Loads NCBI credentials from st.secrets with a safe fallback."""
    try:
        email = st.secrets.get("NCBI_EMAIL", DEFAULT_EMAIL)
        api_key = st.secrets.get("NCBI_API_KEY", None)
    except Exception:
        email = DEFAULT_EMAIL
        api_key = None

    Entrez.email = email
    if api_key:
        Entrez.api_key = api_key
        # NCBI allows 10 req/sec with an API key; stay safely at 8.5 req/sec
        min_interval = 1.0 / 8.5
    else:
        Entrez.api_key = None
        # NCBI allows 3 req/sec without an API key; stay safely at 2.5 req/sec
        min_interval = 1.0 / 2.5
    return min_interval


def throttled_entrez_call(fn, *args, max_retries=4, **kwargs):
    """Thread-safe global rate limiter with exponential backoff on HTTP 429/5xx."""
    global _LAST_REQUEST_TS
    min_interval = configure_entrez()

    for attempt in range(max_retries):
        with _RATE_LOCK:
            now = time.monotonic()
            wait = min_interval - (now - _LAST_REQUEST_TS)
            if wait > 0:
                time.sleep(wait)
            _LAST_REQUEST_TS = time.monotonic()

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
# Helper Functions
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


def build_ncbi_query(author_name, affiliation=None, strict_author=True):
    """Builds NCBI query using [Author] and optional [Affiliation] field tags."""
    tokens = [
        part for part in re.split(r"[\s,-]+", author_name.strip()) if part
    ]

    if strict_author:
        if len(tokens) >= 2:
            surname_token = tokens[-1]
            first_initial = tokens[0][0]
            author_query = (
                f"({surname_token} {first_initial}[Author] OR "
                f"({tokens[0]}[Author] AND {surname_token}[Author]))"
            )
        else:
            author_query = f"{author_name.strip()}[Author]"
    else:
        if len(tokens) >= 2:
            author_query = (
                "(" + " AND ".join(f'"{token}"' for token in tokens) + ")"
            )
        else:
            author_query = f"{author_name.strip()}[Author]"

    if affiliation:
        return f"{author_query} AND {affiliation.strip()}[Affiliation]"
    return author_query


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


def build_author_regex_patterns(given_names, surname):
    """Builds case-insensitive regex patterns matching an author's name."""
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
        patterns.append(
            rf"\b{re.escape(first_initial)}\.?\s+{re.escape(s_part)}\b"
        )
        patterns.append(
            rf"\b{re.escape(s_part)}\s+{re.escape(first_initial)}\.?\b"
        )
    return patterns


def extract_email_from_shared_aff(aff_text, given_names, surname, all_authors_in_aff):
    """Extracts parenthesized initial-tagged emails from MDPI-style shared <aff> blocks."""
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
        coauthor_initials.update(
            build_author_initials_set(other_given, other_surname)
        )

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
    note_text, given_names, surname, coauthors=None
):
    """
    Extracts emails associated with this author in an unlinked <corresp> or <fn> block.
    Handles:
      1) Single-email correspondence blocks mentioning the target author.
      2) Multi-author blocks with long postal addresses (up to 500 chars) bounded by
         semicolons or the next co-author's name.
    """
    note_lower = note_text.lower()
    author_patterns = build_author_regex_patterns(given_names, surname)
    if not author_patterns:
        return []

    name_matches = []
    for pat in author_patterns:
        name_matches.extend(re.finditer(pat, note_lower))

    if not name_matches:
        return []

    all_note_emails = [
        e.rstrip(".") for e in re.findall(EMAIL_REGEX, note_text)
    ]
    if not all_note_emails:
        return []

    # Case 1: Only one unique email in the entire note and the author's name matches
    unique_note_emails = list(dict.fromkeys(all_note_emails))
    if len(unique_note_emails) == 1:
        return unique_note_emails

    # Build boundary regexes for other co-authors so slices don't bleed across authors
    coauthor_patterns = []
    if coauthors:
        for cg, cs in coauthors:
            if (
                cg.lower() == given_names.lower()
                and cs.lower() == surname.lower()
            ):
                continue
            coauthor_patterns.extend(build_author_regex_patterns(cg, cs))

    # Case 2: Multiple emails in the note — inspect up to 500 chars after target author's name
    matched_emails = []
    for m in name_matches:
        raw_slice = note_text[m.end() : m.end() + 500]
        raw_slice = raw_slice.split(";")[0]

        if coauthor_patterns:
            earliest_cut = len(raw_slice)
            slice_lower = raw_slice.lower()
            for cpat in coauthor_patterns:
                cm = re.search(cpat, slice_lower)
                if cm and cm.start() < earliest_cut:
                    earliest_cut = cm.start()
            raw_slice = raw_slice[:earliest_cut]

        emails = re.findall(EMAIL_REGEX, raw_slice)
        if emails:
            matched_emails.extend(e.rstrip(".") for e in emails)

    return list(dict.fromkeys(matched_emails))


# ---------------------------------------------------------------------------
# PMC Extraction
# ---------------------------------------------------------------------------
def extract_pmc_pub_date(article):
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


def extract_pmc_identifiers(article):
    article_meta = article.find(".//front/article-meta")
    if article_meta is None:
        return None, None, None, "Unknown", "Unavailable"

    pmc_raw = None
    for pub_type in ("pmcid", "pmc", "pmc-uid"):
        el = article_meta.find(f"./article-id[@pub-id-type='{pub_type}']")
        if el is not None and el.text and el.text.strip():
            pmc_raw = el.text.replace("PMC", "").strip()
            break

    pmid_el = article_meta.find("./article-id[@pub-id-type='pmid']")
    pmid = pmid_el.text.strip() if (pmid_el is not None and pmid_el.text) else None

    doi_el = article_meta.find("./article-id[@pub-id-type='doi']")
    doi = doi_el.text.strip() if (doi_el is not None and doi_el.text) else None

    if pmc_raw:
        pmc_id = f"PMC{pmc_raw}"
        return pmc_id, pmid, doi, pmc_id, f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc_id}/"
    if pmid:
        return None, pmid, doi, f"PMID:{pmid}", f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    if doi:
        return None, pmid, doi, f"DOI:{doi}", f"https://doi.org/{doi}"

    return None, None, None, "Unknown", "Unavailable"


def search_pmc(author_name, affiliation=None, max_papers=100):
    query = build_ncbi_query(author_name, affiliation, strict_author=True)
    handle = throttled_entrez_call(
        Entrez.esearch, db="pmc", term=query, retmax=max_papers
    )
    results = Entrez.read(handle)
    handle.close()
    pmc_ids = results.get("IdList", [])

    if not pmc_ids:
        query = build_ncbi_query(author_name, affiliation, strict_author=False)
        handle = throttled_entrez_call(
            Entrez.esearch, db="pmc", term=query, retmax=max_papers
        )
        results = Entrez.read(handle)
        handle.close()
        pmc_ids = results.get("IdList", [])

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
            pmc_id, pmid, doi, display_id, pub_url = extract_pmc_identifiers(article)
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
                            single_rid in id_elem_map
                            and id_elem_map[single_rid].tag == "aff"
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
                n
                for n in all_corresp_notes
                if n.attrib.get("id") not in claimed_corresp_ids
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

                aff_texts = [clean_itertext(e) for _, e in aff_elements]
                all_linked_text = " ".join(
                    clean_itertext(el)
                    for el in ([contrib] + [e for _, e in aff_elements] + corresp_elements)
                )
                if affiliation and affiliation.lower() not in all_linked_text.lower():
                    continue

                author_emails = set()

                # 1. Explicit <email> tags in <contrib> or linked <corresp>/<fn>
                for el in corresp_elements:
                    for email_tag in el.findall(".//email"):
                        if email_tag.text:
                            author_emails.add(email_tag.text.strip().rstrip("."))

                # 2. Regex on <contrib> and linked <corresp>/<fn>
                if not author_emails:
                    corresp_text = " ".join(clean_itertext(el) for el in corresp_elements)
                    for match in re.findall(EMAIL_REGEX, corresp_text):
                        author_emails.add(match.rstrip("."))

                # 3. MDPI-style shared <aff> blocks with initial-tagged emails
                if not author_emails:
                    for aff_rid, aff_el in aff_elements:
                        aff_text = clean_itertext(aff_el)
                        coauthors_in_aff = aff_authors_map.get(aff_rid, [])
                        for e in extract_email_from_shared_aff(
                            aff_text, given_names, surname, coauthors_in_aff
                        ):
                            author_emails.add(e)

                # 4. Unclaimed <corresp> notes (supports single-email blocks & long postal addresses)
                if not author_emails:
                    for note in unclaimed_notes:
                        note_text = clean_itertext(note)
                        for e in extract_author_email_from_note(
                            note_text, given_names, surname, coauthors=coauthors_list
                        ):
                            author_emails.add(e)

                dedup_key = (
                    f"pmid:{pmid}"
                    if pmid
                    else (
                        f"doi:{doi.lower()}"
                        if doi
                        else (f"pmc:{pmc_id}" if pmc_id else f"title:{title.lower()}")
                    )
                )

                for clean_email in author_emails:
                    records.append(
                        {
                            "dedup_key": dedup_key,
                            "source": "PMC",
                            "author": f"{given_names} {surname}".strip(),
                            "email": clean_email,
                            "affiliation": " | ".join(dict.fromkeys(aff_texts)) or "N/A",
                            "date": pub_date,
                            "article_id": display_id,
                            "title": title,
                            "url": pub_url,
                        }
                    )

    return records


# ---------------------------------------------------------------------------
# PubMed Extraction
# ---------------------------------------------------------------------------
def extract_pubmed_pub_date(article):
    pub_date = (
        article.find(".//Journal/JournalIssue/PubDate")
        or article.find(".//ArticleDate")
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
    if month.isdigit():
        month = month.zfill(2)
    elif month.lower()[:3] in month_map:
        month = month_map[month.lower()[:3]]

    if day.isdigit():
        day = day.zfill(2)

    parts = [p for p in (year, month, day) if p]
    return "-".join(parts) if parts else "Unknown Date"


def search_pubmed(author_name, affiliation=None, max_papers=100):
    query = build_ncbi_query(author_name, affiliation, strict_author=True)
    handle = throttled_entrez_call(
        Entrez.esearch, db="pubmed", term=query, retmax=max_papers
    )
    results = Entrez.read(handle)
    handle.close()
    pmids = results.get("IdList", [])

    if not pmids:
        query = build_ncbi_query(author_name, affiliation, strict_author=False)
        handle = throttled_entrez_call(
            Entrez.esearch, db="pubmed", term=query, retmax=max_papers
        )
        results = Entrez.read(handle)
        handle.close()
        pmids = results.get("IdList", [])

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
        for pub_article in root.findall(".//PubmedArticle"):
            pmid_el = pub_article.find(".//MedlineCitation/PMID")
            pmid = pmid_el.text.strip() if (pmid_el is not None and pmid_el.text) else None
            display_id = f"PMID:{pmid}" if pmid else "Unknown"
            pub_url = (
                f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "Unavailable"
            )

            doi_el = pub_article.find(".//PubmedData/ArticleIdList/ArticleId[@IdType='doi']")
            doi = doi_el.text.strip() if (doi_el is not None and doi_el.text) else None

            pub_date = extract_pubmed_pub_date(pub_article)
            title_el = pub_article.find(".//Article/ArticleTitle")
            title = clean_itertext(title_el) if title_el is not None else "Unknown Title"

            for author_el in pub_article.findall(".//AuthorList/Author"):
                last_el = author_el.find("LastName")
                fore_el = author_el.find("ForeName")
                surname = last_el.text.strip() if (last_el is not None and last_el.text) else ""
                given_names = fore_el.text.strip() if (fore_el is not None and fore_el.text) else ""

                if not is_name_match(author_name, given_names, surname):
                    continue

                aff_texts = [
                    clean_itertext(aff_el)
                    for aff_el in author_el.findall(".//AffiliationInfo/Affiliation")
                    if clean_itertext(aff_el)
                ]
                combined_aff = " ".join(aff_texts)

                if affiliation and affiliation.lower() not in combined_aff.lower():
                    continue

                author_emails = {
                    m.rstrip(".") for m in re.findall(EMAIL_REGEX, combined_aff)
                }

                dedup_key = (
                    f"pmid:{pmid}"
                    if pmid
                    else (f"doi:{doi.lower()}" if doi else f"title:{title.lower()}")
                )

                for clean_email in author_emails:
                    records.append(
                        {
                            "dedup_key": dedup_key,
                            "source": "PubMed",
                            "author": f"{given_names} {surname}".strip(),
                            "email": clean_email,
                            "affiliation": " | ".join(dict.fromkeys(aff_texts)) or "N/A",
                            "date": pub_date,
                            "article_id": display_id,
                            "title": title,
                            "url": pub_url,
                        }
                    )

    return records


# ---------------------------------------------------------------------------
# Cached Combined Search
# ---------------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def run_combined_search(author_name: str, affiliation: str, max_papers: int):
    aff_clean = affiliation.strip() if affiliation.strip() else None
    pubmed_hits = search_pubmed(author_name, affiliation=aff_clean, max_papers=max_papers)
    pmc_hits = search_pmc(author_name, affiliation=aff_clean, max_papers=max_papers)

    merged = []
    seen = set()
    for item in pubmed_hits + pmc_hits:
        unique_pair = (item["dedup_key"], item["email"].lower())
        if unique_pair in seen:
            continue
        seen.add(unique_pair)
        merged.append(item)

    merged.sort(key=lambda r: r["date"], reverse=True)
    return merged


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.title("🔬 NCBI Author Email Finder")
st.caption(
    "Search PubMed and PubMed Central (PMC) for verified author correspondence emails."
)

with st.form("search_form", clear_on_submit=False):
    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        author_input = st.text_input(
            "Author Name *",
            placeholder="e.g., Takashi Ogura or Tomomi Shijo",
        )
    with col2:
        affiliation_input = st.text_input(
            "Affiliation / Institution (optional)",
            placeholder="e.g., St. Marianna University or Tohoku University",
        )
    with col3:
        max_papers_input = st.number_input(
            "Max Articles / DB",
            min_value=10,
            max_value=250,
            value=100,
            step=10,
        )

    submitted = st.form_submit_button("Search NCBI", type="primary", use_container_width=True)

if submitted:
    if not author_input.strip():
        st.warning("Please enter an author name before searching.")
    else:
        with st.spinner(
            f"Searching PubMed & PMC for '{author_input.strip()}'..."
        ):
            try:
                results = run_combined_search(
                    author_input.strip(),
                    affiliation_input.strip(),
                    int(max_papers_input),
                )
            except Exception as err:
                st.error(f"NCBI API error: {err}")
                results = []

        if not results:
            st.info(
                f"No author-specific email addresses found for **{author_input.strip()}**."
            )
        else:
            unique_emails = sorted({r["email"] for r in results})

            m1, m2 = st.columns(2)
            m1.metric("Unique Email Addresses", len(unique_emails))
            m2.metric("Matched Publications", len(results))

            st.subheader("Unique Emails Found")
            st.code("\n".join(unique_emails), language="text")

            df = pd.DataFrame(results).drop(columns=["dedup_key"])
            df = df[
                [
                    "author",
                    "email",
                    "date",
                    "source",
                    "article_id",
                    "title",
                    "affiliation",
                    "url",
                ]
            ]
            df.columns = [
                "Author",
                "Email",
                "Date",
                "Source",
                "ID",
                "Article Title",
                "Affiliation",
                "URL",
            ]

            st.subheader("Publication Matches")
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "URL": st.column_config.LinkColumn(
                        "Article Link", display_text="Open Article"
                    )
                },
            )

            csv_bytes = df.to_csv(index=False).encode("utf-8")
            safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", author_input.strip().lower())
            st.download_button(
                label="Download Results as CSV",
                data=csv_bytes,
                file_name=f"{safe_slug}_ncbi_emails.csv",
                mime="text/csv",
            )
