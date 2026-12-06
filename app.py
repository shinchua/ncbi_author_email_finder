import re
import time
import threading
import urllib.error
import xml.etree.ElementTree as ET
import pandas as pd
import streamlit as st
from Bio import Entrez

st.set_page_config(
    page_title="NCBI Author Email Finder",
    page_icon="🔬",
    layout="wide",
)

EMAIL_REGEX = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"

# Global thread-safe rate limiter across concurrent Streamlit sessions
_RATE_LOCK = threading.Lock()
_LAST_REQUEST_TIME = 0.0


def configure_entrez():
    """Loads NCBI credentials from st.secrets and returns requests-per-second limit."""
    ncbi_email = ""
    ncbi_api_key = ""

    try:
        ncbi_email = str(st.secrets.get("NCBI_EMAIL", "")).strip()
        ncbi_api_key = str(st.secrets.get("NCBI_API_KEY", "")).strip()
    except Exception:
        pass

    Entrez.email = ncbi_email if ncbi_email else "ncbi_lookup_user@example.com"
    if ncbi_api_key:
        Entrez.api_key = ncbi_api_key
        # NCBI allows up to 10 req/sec with an API key; keep 8.5 req/sec for safety margin
        return 8.5
    # NCBI allows up to 3 req/sec without an API key; keep 2.5 req/sec for safety margin
    return 2.5


def throttled_entrez_call(func, *args, max_retries=3, **kwargs):
    """Executes an Entrez API call with global rate limiting and HTTP 429 exponential backoff."""
    rps = configure_entrez()
    min_interval = 1.0 / rps

    for attempt in range(max_retries):
        with _RATE_LOCK:
            global _LAST_REQUEST_TIME
            now = time.monotonic()
            elapsed = now - _LAST_REQUEST_TIME
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            _LAST_REQUEST_TIME = time.monotonic()

        try:
            return func(*args, **kwargs)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(1.5 * (2 ** attempt))
                continue
            raise
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(1.0 * (2 ** attempt))
                continue
            raise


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


def build_ncbi_query(author_name, affiliation=None, strict_author=True):
    """Builds search query for both PubMed and PMC."""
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


def esearch_with_fallback(db, author_name, affiliation, max_papers):
    """Searches an NCBI database using strict [Author] tags, falling back to broader terms."""
    query = build_ncbi_query(author_name, affiliation, strict_author=True)
    handle = throttled_entrez_call(Entrez.esearch, db=db, term=query, retmax=max_papers)
    results = Entrez.read(handle)
    handle.close()
    id_list = results.get("IdList", [])

    if not id_list:
        query = build_ncbi_query(author_name, affiliation, strict_author=False)
        handle = throttled_entrez_call(Entrez.esearch, db=db, term=query, retmax=max_papers)
        results = Entrez.read(handle)
        handle.close()
        id_list = results.get("IdList", [])

    return id_list


def fetch_xml_in_batches(db, id_list, batch_size=50):
    """Fetches XML records in safe batches with rate limiting."""
    xml_chunks = []
    for start in range(0, len(id_list), batch_size):
        batch = id_list[start : start + batch_size]
        handle = throttled_entrez_call(Entrez.efetch, db=db, id=batch, retmode="xml")
        xml_chunks.append(handle.read())
        handle.close()
    return xml_chunks


# =====================================================================
# 1. PUBMED (db="pubmed") EXTRACTION
# =====================================================================

def extract_pubmed_pub_date(article):
    """Extracts YYYY-MM-DD (or YYYY-MM / YYYY) from PubMed XML."""
    month_map = {
        "jan": "01", "feb": "02", "mar": "03", "apr": "04",
        "may": "05", "jun": "06", "jul": "07", "aug": "08",
        "sep": "09", "oct": "10", "nov": "11", "dec": "12",
    }

    pub_date = article.find(".//JournalIssue/PubDate")
    if pub_date is None:
        pub_date = article.find(".//ArticleDate")
    if pub_date is None:
        return "Unknown Date"

    year = pub_date.findtext("Year", "").strip()
    raw_month = pub_date.findtext("Month", "").strip()
    day = pub_date.findtext("Day", "").strip()

    month = ""
    if raw_month:
        if raw_month.isdigit():
            month = raw_month.zfill(2)
        else:
            month = month_map.get(raw_month[:3].lower(), raw_month)

    if day.isdigit():
        day = day.zfill(2)

    parts = [p for p in (year, month, day) if p]
    return "-".join(parts) if parts else "Unknown Date"


def extract_pubmed_identifiers(pubmed_article):
    """Extracts PMID, PMCID (if present), DOI, canonical key, and URL from PubMed XML."""
    pmid_el = pubmed_article.find(".//MedlineCitation/PMID")
    pmid = pmid_el.text.strip() if (pmid_el is not None and pmid_el.text) else ""

    pmcid = ""
    doi = ""
    for aid in pubmed_article.findall(".//PubmedData/ArticleIdList/ArticleId"):
        id_type = aid.attrib.get("IdType", "").lower()
        val = aid.text.strip() if aid.text else ""
        if not val:
            continue
        if id_type == "pmc":
            raw = val.replace("PMC", "").strip()
            pmcid = f"PMC{raw}"
        elif id_type == "doi":
            doi = val

    if pmid:
        canonical_key = f"PMID:{pmid}"
        display_id = f"PMID:{pmid}" + (f" ({pmcid})" if pmcid else "")
        pub_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    elif pmcid:
        canonical_key = f"PMCID:{pmcid}"
        display_id = pmcid
        pub_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
    elif doi:
        canonical_key = f"DOI:{doi.lower()}"
        display_id = f"DOI:{doi}"
        pub_url = f"https://doi.org/{doi}"
    else:
        canonical_key = ""
        display_id = "Unknown"
        pub_url = ""

    return canonical_key, display_id, pub_url


def search_pubmed(author_name, affiliation=None, max_papers=100):
    """Searches PubMed (db='pubmed') and extracts emails from <AffiliationInfo>."""
    pmids = esearch_with_fallback("pubmed", author_name, affiliation, max_papers)
    if not pmids:
        return []

    records = []
    for xml_data in fetch_xml_in_batches("pubmed", pmids, batch_size=50):
        root = ET.fromstring(xml_data)
        for pubmed_article in root.findall(".//PubmedArticle"):
            canonical_key, display_id, pub_url = extract_pubmed_identifiers(pubmed_article)
            pub_date = extract_pubmed_pub_date(pubmed_article)

            title_el = pubmed_article.find(".//ArticleTitle")
            title = clean_itertext(title_el) if title_el is not None else "Unknown Title"

            if not canonical_key:
                canonical_key = f"TITLE:{title.lower()}"

            for author_el in pubmed_article.findall(".//AuthorList/Author"):
                surname_el = author_el.find("LastName")
                given_el = author_el.find("ForeName")
                if given_el is None:
                    given_el = author_el.find("Initials")

                surname = surname_el.text.strip() if (surname_el is not None and surname_el.text) else ""
                given_names = given_el.text.strip() if (given_el is not None and given_el.text) else ""

                if not is_name_match(author_name, given_names, surname):
                    continue

                aff_texts = [
                    clean_itertext(aff_el)
                    for aff_el in author_el.findall(".//AffiliationInfo/Affiliation")
                ]
                combined_aff = " ".join(aff_texts)

                if affiliation and affiliation.lower() not in combined_aff.lower():
                    continue

                author_emails = set()
                for aff_text in aff_texts:
                    for match in re.findall(EMAIL_REGEX, aff_text):
                        author_emails.add(match.rstrip("."))

                for clean_email in author_emails:
                    records.append({
                        "canonical_key": canonical_key,
                        "source": "PubMed",
                        "author": f"{given_names} {surname}".strip(),
                        "email": clean_email,
                        "date": pub_date,
                        "record_id": display_id,
                        "title": title,
                        "url": pub_url,
                    })

    return records


# =====================================================================
# 2. PUBMED CENTRAL (db="pmc") EXTRACTION
# =====================================================================

def extract_pmc_pub_date(article):
    """Extracts the publication date (YYYY-MM-DD or YYYY-MM or YYYY) from PMC <pub-date>."""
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
    """Extracts PMCID, PMID, DOI, canonical key, and URL from <front><article-meta>."""
    article_meta = article.find(".//front/article-meta")
    if article_meta is None:
        article_meta = article

    pmcid = ""
    for pub_type in ("pmcid", "pmc", "pmc-uid"):
        el = article_meta.find(f"./article-id[@pub-id-type='{pub_type}']")
        if el is not None and el.text and el.text.strip():
            raw = el.text.replace("PMC", "").strip()
            pmcid = f"PMC{raw}"
            break

    pmid_el = article_meta.find("./article-id[@pub-id-type='pmid']")
    pmid = pmid_el.text.strip() if (pmid_el is not None and pmid_el.text) else ""

    doi_el = article_meta.find("./article-id[@pub-id-type='doi']")
    doi = doi_el.text.strip() if (doi_el is not None and doi_el.text) else ""

    if pmid:
        canonical_key = f"PMID:{pmid}"
    elif pmcid:
        canonical_key = f"PMCID:{pmcid}"
    elif doi:
        canonical_key = f"DOI:{doi.lower()}"
    else:
        canonical_key = ""

    if pmcid:
        display_id = pmcid + (f" (PMID:{pmid})" if pmid else "")
        pub_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
    elif pmid:
        display_id = f"PMID:{pmid}"
        pub_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    elif doi:
        display_id = f"DOI:{doi}"
        pub_url = f"https://doi.org/{doi}"
    else:
        display_id = "Unknown"
        pub_url = ""

    return canonical_key, display_id, pub_url


def build_author_initials_set(given_names, surname):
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


def extract_email_from_shared_aff(aff_text, given_names, surname, all_authors_in_aff):
    """Extracts parenthesized initial-tagged emails in shared <aff> blocks."""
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


def extract_author_email_from_note(note_text, given_names, surname):
    """Extracts ONLY the email directly associated with this author in a correspondence note."""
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

    matched_emails = []
    for pat in author_patterns:
        for m in re.finditer(pat, note_lower):
            snippet = note_text[m.end() : m.end() + 120]
            snippet = snippet.split(";")[0]
            emails = re.findall(EMAIL_REGEX, snippet)
            if emails:
                matched_emails.extend(e.rstrip(".") for e in emails)

    return matched_emails


def search_pmc(author_name, affiliation=None, max_papers=100):
    """Searches PubMed Central (db='pmc') and parses contributor/correspondence tags."""
    pmc_ids = esearch_with_fallback("pmc", author_name, affiliation, max_papers)
    if not pmc_ids:
        return []

    records = []
    for xml_data in fetch_xml_in_batches("pmc", pmc_ids, batch_size=50):
        root = ET.fromstring(xml_data)
        for article in root.findall(".//article"):
            canonical_key, display_id, pub_url = extract_pmc_identifiers(article)
            pub_date = extract_pmc_pub_date(article)

            title_el = article.find(".//article-title")
            title = clean_itertext(title_el) if title_el is not None else "Unknown Title"

            if not canonical_key:
                canonical_key = f"TITLE:{title.lower()}"

            id_elem_map = {}
            aff_authors_map = {}
            claimed_corresp_ids = set()

            for elem in article.findall(".//*[@id]"):
                id_elem_map[elem.attrib["id"]] = elem

            all_contribs = article.findall(".//contrib[@contrib-type='author']")
            for c in all_contribs:
                s_el = c.find(".//surname")
                g_el = c.find(".//given-names")
                s_txt = s_el.text.strip() if (s_el is not None and s_el.text) else ""
                g_txt = g_el.text.strip() if (g_el is not None and g_el.text) else ""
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
                            note_text, given_names, surname
                        ):
                            author_emails.add(e)

                for clean_email in author_emails:
                    records.append({
                        "canonical_key": canonical_key,
                        "source": "PMC",
                        "author": f"{given_names} {surname}".strip(),
                        "email": clean_email,
                        "date": pub_date,
                        "record_id": display_id,
                        "title": title,
                        "url": pub_url,
                    })

    return records


# =====================================================================
# CACHED COMBINED SEARCH
# =====================================================================

@st.cache_data(ttl=3600, show_spinner=False)
def find_author_emails_all(author_name, affiliation=None, max_papers=100):
    """Searches both PubMed and PMC and deduplicates results."""
    pubmed_records = search_pubmed(author_name, affiliation=affiliation, max_papers=max_papers)
    pmc_records = search_pmc(author_name, affiliation=affiliation, max_papers=max_papers)

    seen_entries = set()
    merged_records = []

    for rec in pmc_records + pubmed_records:
        dedup_key = (rec["canonical_key"], rec["email"].lower())
        if dedup_key in seen_entries:
            continue
        seen_entries.add(dedup_key)
        merged_records.append(rec)

    merged_records.sort(key=lambda r: r["date"], reverse=True)
    return merged_records


# =====================================================================
# STREAMLIT UI
# =====================================================================

st.title("🔬 PubMed & PMC Author Email Finder")
st.markdown(
    "Search **PubMed** and **PubMed Central (PMC)** to find verified correspondence email addresses "
    "linked to a specific author."
)

# Check if NCBI secrets are configured
has_email_secret = False
has_api_key_secret = False
try:
    has_email_secret = bool(str(st.secrets.get("NCBI_EMAIL", "")).strip())
    has_api_key_secret = bool(str(st.secrets.get("NCBI_API_KEY", "")).strip())
except Exception:
    pass

if not has_email_secret:
    st.warning(
        "**Setup Note:** `NCBI_EMAIL` is not configured in `.streamlit/secrets.toml` (or Streamlit Cloud Secrets). "
        "Add your email and an optional `NCBI_API_KEY` to comply with NCBI policies and increase rate limits to 10 req/sec."
    )

with st.form("author_search_form"):
    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        author_input = st.text_input(
            "Author Name *",
            placeholder="e.g., Tomomi Shijo",
        )
    with col2:
        affiliation_input = st.text_input(
            "Affiliation / Institution (optional)",
            placeholder="e.g., Tohoku University",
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
    clean_author = author_input.strip()
    clean_aff = affiliation_input.strip() or None

    if not clean_author:
        st.warning("Please enter an author name before searching.")
    else:
        with st.spinner(f"Searching PubMed & PMC for '{clean_author}'..."):
            try:
                results = find_author_emails_all(
                    clean_author,
                    affiliation=clean_aff,
                    max_papers=int(max_papers_input),
                )
            except urllib.error.HTTPError as exc:
                if exc.code == 429:
                    st.error(
                        "NCBI rate limit reached (HTTP 429). Please wait a few seconds and try again, "
                        "or add an `NCBI_API_KEY` in Streamlit Secrets."
                    )
                else:
                    st.error(f"NCBI HTTP error ({exc.code}): {exc.reason}")
                results = []
            except Exception as exc:
                st.error(f"An error occurred while querying NCBI: {exc}")
                results = []

        if not results:
            st.info(f"No email addresses linked specifically to **{clean_author}** were found.")
        else:
            unique_emails = sorted({r["email"] for r in results})

            m1, m2 = st.columns(2)
            m1.metric("Unique Email Addresses Found", len(unique_emails))
            m2.metric("Matching Publications", len(results))

            st.subheader("Unique Email Addresses")
            st.code("\n".join(unique_emails), language="text")

            df = pd.DataFrame(results)[
                ["author", "email", "date", "source", "record_id", "title", "url"]
            ]
            df.columns = [
                "Author",
                "Email",
                "Publication Date",
                "Database",
                "Article ID",
                "Paper Title",
                "URL",
            ]

            st.subheader("Publication Matches")
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "URL": st.column_config.LinkColumn("Article Link", display_text="Open Article"),
                    "Email": st.column_config.TextColumn("Email"),
                },
            )

            csv_data = df.to_csv(index=False).encode("utf-8")
            safe_filename = re.sub(r"[^a-zA-Z0-9_-]+", "_", clean_author.lower())
            st.download_button(
                label="Download Results as CSV",
                data=csv_data,
                file_name=f"{safe_filename}_ncbi_emails.csv",
                mime="text/csv",
            )
