from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree as ET
import os
import re
import unicodedata
from urllib.parse import urlsplit, unquote

import faiss
import numpy as np
import requests
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

# This mapping is the complete source list for this topic.
PAPERS = {
    "PMC11681333": "10.1016/j.prnil.2024.04.004",
    "PMC11136784": "10.1007/s11701-024-01986-8",
    "PMC13409912": "10.3390/healthcare14142090",
}

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "topic_evidence" / "urinary_continence"
BASE = "https://www.ebi.ac.uk/europepmc/webservices/rest"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Reuse the existing OpenAI answer and quotation-checking function.
spec = spec_from_file_location("live_helpers", ROOT / "pages" / "Live_Evidence.py")
live = module_from_spec(spec)
spec.loader.exec_module(live)


def plain(node):
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def article_overview(meta):
    """Select short excerpts from the authors' methods, aims, and outcome descriptions."""
    abstract = meta.find("abstract")
    sentences = []
    if abstract is not None:
        for paragraph in abstract.iter("p"):
            parts = [part.strip() for part in paragraph.itertext() if part.strip()]
            for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", " ".join(parts)):
                sentences.append(sentence)
    def select(pattern, excluded=""):
        for sentence in sentences:
            if sentence != excluded and re.search(pattern, sentence, re.I):
                return sentence
        return ""
    study = select(r"\b(randomi[sz]ed|retrospective|prospective|enrolled|compared|examined|investigated|systematic review|we assessed)\b")
    coverage = select(r"\b(outcomes?|endpoints?|measured|evaluated|follow-up|assessed)\b", study)
    keywords = [plain(node) for node in meta.findall(".//kwd") if plain(node)]
    def shorten(sentence):
        words = sentence.split()
        return sentence if len(words) <= 36 else " ".join(words[:36]) + "…"
    return (shorten(study) or "Study design unavailable in the abstract.",
            shorten(coverage) or ", ".join(keywords[:5]) or plain(meta.find("./title-group/article-title")))


def parse_article(raw, doi):
    root = ET.fromstring(raw)
    article = root if root.tag == "article" else root.find(".//article")
    if article is None:
        raise ValueError("The download contains no article.")

    meta = article.find("./front/article-meta")
    if meta is None or (doi and not any(
        plain(x).lower() == doi.lower()
        for x in meta.findall("article-id[@pub-id-type='doi']")
    )):
        raise ValueError(f"The downloaded paper does not match DOI {doi}.")

    body = article.find("body")
    if body is None:
        raise ValueError(f"No full-text body available for {doi}.")

    authors = []
    for person in meta.findall(".//contrib[@contrib-type='author']"):
        name = person.find(".//name")
        if name is not None:
            authors.append(" ".join(filter(None, [
                plain(name.find("given-names")), plain(name.find("surname"))
            ])))
        elif plain(person.find("collab")):
            authors.append(plain(person.find("collab")))

    # Preserve table headers with each row. Continence results often appear in tables.
    parents = {child: parent for parent in body.iter() for child in parent}
    def location(node):
        labels = []
        while node is not None:
            if node.tag in ("sec", "table-wrap"):
                heading = plain(node.find("title" if node.tag == "sec" else "label"))
                if heading:
                    labels.append(heading)
            node = parents.get(node)
        return " / ".join(reversed(labels)) or "Article body"

    blocks = []
    for paragraph in body.findall(".//p"):
        text = plain(paragraph)
        if text:
            blocks.append((text, location(paragraph)))
    for table in body.findall(".//table-wrap"):
        caption = plain(table.find("caption"))
        headers = " / ".join(plain(row) for row in table.findall(".//thead/tr"))
        for row in table.findall(".//tbody/tr"):
            cells = " | ".join(plain(cell) for cell in row)
            blocks.append((f"{caption} {headers} | {cells}".strip(), location(table)))

    chunks = []
    locations = []
    for block, section in blocks:
        words = block.split()
        for start in range(0, len(words), 65):
            chunks.append(" ".join(words[start:start + 80]))
            locations.append(section)
            if start + 80 >= len(words):
                break
    if not chunks:
        raise ValueError(f"No usable passages found for {doi}.")

    return {
        "title": plain(meta.find("./title-group/article-title")),
        "authors": ", ".join(authors),
        "year": plain(meta.find("./pub-date/year")),
        "overview": article_overview(meta),
        "chunks": chunks,
        "locations": locations,
        "journal": plain(article.find("./front/journal-meta/journal-title-group/journal-title")),
        "doi": plain(meta.find("article-id[@pub-id-type='doi']")) or doi,
    }


@st.cache_data(show_spinner=False)
def load_paper(pmc, doi, metadata_version):
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / f"{pmc}.xml"
    if path.exists():
        return parse_article(path.read_bytes(), doi)

    response = requests.get(f"{BASE}/{pmc}/fullTextXML", timeout=(10, 60))
    response.raise_for_status()
    paper = parse_article(response.content, doi)
    with NamedTemporaryFile(dir=FOLDER, delete=False) as temp:
        temp.write(response.content)
        temp_path = Path(temp.name)
    temp_path.replace(path)
    return paper


@st.cache_resource(show_spinner=False)
def encoder():
    return SentenceTransformer(MODEL, device="cpu")


@st.cache_resource(show_spinner=False)
def build_index(records):
    texts = [text for _, text in records]
    vectors = encoder().encode(texts, normalize_embeddings=True)
    vectors = np.ascontiguousarray(vectors, dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


ADDED = FOLDER / "physician_added"


def resolve_source(value):
    value = value.strip()
    if value.startswith(("https://", "http://")):
        url = urlsplit(value)
        if url.hostname in {"doi.org", "dx.doi.org"}:
            value = unquote(url.path.lstrip("/"))
        elif url.hostname in {"pmc.ncbi.nlm.nih.gov", "europepmc.org", "www.ncbi.nlm.nih.gov"}:
            value = url.path.rstrip("/").split("/")[-1]
    if re.fullmatch(r"PMC[0-9]+", value, re.I):
        return value.upper(), ""
    if not re.fullmatch(r'10\.[0-9]{4,9}/[^\s"\\]+', value, re.I):
        raise ValueError("Enter a PMC ID, PMC article link, or DOI.")
    response = requests.get(BASE + "/search", params={
        "query": f'DOI:"{value}"', "format": "json", "pageSize": 10
    }, timeout=(8, 30))
    response.raise_for_status()
    for row in response.json().get("resultList", {}).get("result", []):
        if row.get("doi", "").lower() == value.lower() and re.fullmatch(r"PMC\d+", row.get("pmcid") or ""):
            return row["pmcid"], value
    raise ValueError("No PMC full-text record was found for that DOI.")


def add_source(value):
    pmc, requested_doi = resolve_source(value)
    dest = ADDED / f"{pmc}.xml"
    if pmc in PAPERS or dest.is_file():
        return "This article is already on the list."
    response = requests.get(f"{BASE}/{pmc}/fullTextXML", timeout=(10, 60))
    if response.status_code == 404:
        raise ValueError("Europe PMC has no downloadable full text for this article.")
    response.raise_for_status()
    raw = response.content
    root = ET.fromstring(raw)
    ids = root.findall(".//article-meta/article-id")
    if not any(x.get("pub-id-type") in ("pmcid", "pmc", "pmcid-ver")
               and plain(x).upper().removeprefix("PMC").split(".")[0] == pmc[3:] for x in ids):
        raise ValueError("The downloaded article ID could not be verified.")
    paper = parse_article(raw, requested_doi)
    if not paper["title"]:
        raise ValueError("The full text has no article title.")
    ADDED.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=ADDED, delete=False) as tmp:
        tmp.write(raw)
        temp = Path(tmp.name)
    try:
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return f'Added: {paper["title"]}'


def citation(pmc, paper):
    st.markdown(f'**[{paper["title"]}](https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/)**')
    st.caption(" · ".join(filter(None, [paper["authors"], paper["journal"], paper["year"]])))
    if paper["doi"]:
        st.markdown(f'[DOI {paper["doi"]}](https://doi.org/{paper["doi"]})')


def normalize(text):
    return re.sub("[^a-z0-9]", "", unicodedata.normalize("NFKC", text).casefold())


@st.cache_data(show_spinner=False)
def pdf_pages(pmc):
    import pymupdf
    path = FOLDER / f"{pmc}.pdf"
    if path.exists():
        raw = path.read_bytes()
    else:
        response = requests.get(f"https://pmc-oa-opendata.s3.amazonaws.com/{pmc}.1/{pmc}.1.pdf",
                                timeout=(5, 15))
        response.raise_for_status()
        raw = response.content
    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        pages = [normalize(page.get_text()) for page in doc]
    if not path.exists():
        with NamedTemporaryFile(dir=FOLDER, delete=False) as tmp:
            tmp.write(raw)
            temp = Path(tmp.name)
        temp.replace(path)
    return pages


def show_source(label, evidence, papers, quote=""):
    pmc, num = label.rsplit("-", 1)
    paper = papers[pmc]
    citation(pmc, paper)
    if pmc not in page_texts:
        try:
            page_texts[pmc] = pdf_pages(pmc)
        except (ImportError, RuntimeError, OSError, ValueError, requests.RequestException):
            page_texts[pmc] = []
    info = "PDF page unverified"
    for kind, text in [("Passage", evidence[label]), ("Quotation", quote)]:
        needle = normalize(text)
        if len(needle) >= 35:
            matches = [i for i, page in enumerate(page_texts[pmc], 1) if needle in page]
            if len(matches) == 1:
                info = f"{kind} on PDF page {matches[0]}"
                break
    st.caption(f'{paper["locations"][int(num)-1]} · {info} · Passage {num}')
    st.write(evidence[label])


page_texts = {}
st.title("Urinary continence after robotic prostatectomy")
st.write("Review the articles for this topic. You can add an open-access paper and approve the sources you want to use.")

with st.expander("Add a source"):
    with st.form("physician_add_source"):
        identifier = st.text_input("PMC ID, PMC article link, or DOI")
        add = st.form_submit_button("Add article to this topic")
    if add:
        try:
            with st.spinner("Checking and downloading the article…"):
                status = add_source(identifier)
            st.info(status)
        except (ValueError, ET.ParseError, OSError, requests.RequestException) as error:
            st.error(f"Article could not be added: {error}")

papers = {}
try:
    for pmc, doi in PAPERS.items():
        papers[pmc] = load_paper(pmc, doi, metadata_version=5)
    for path in sorted(ADDED.glob("PMC*.xml")):
        if path.stem not in papers:
            papers[path.stem] = parse_article(path.read_bytes(), "")
except (requests.RequestException, ET.ParseError, OSError, ValueError) as error:
    st.error(f"Could not prepare the article list: {error}")
    st.stop()

guides = {
    "PMC11681333": (
        "Pooled studies comparing robotic prostatectomy with and without bladder neck sparing.",
        "Pad-free recovery during follow-up and positive surgical margins.",
        "How did pad-free recovery compare with and without bladder neck sparing?",
    ),
    "PMC11136784": (
        "Examined predictors of continence after Retzius-sparing robotic prostatectomy.",
        "The relationship between membranous urethral length and urinary continence at 12 months.",
        "How was membranous urethral length related to continence at 12 months?",
    ),
    "PMC13409912": (
        "Randomized patients undergoing Retzius-sparing surgery to receive a vas deferens sling or surgery alone.",
        "Early urinary continence, including recovery during the first postoperative month.",
        "How did early continence compare between the sling and control groups?",
    ),
}

articles, suggestions = st.columns([3, 2])
approved = {}
with articles:
    st.subheader("Articles and sources")
    for pmc, paper in papers.items():
        citation(pmc, paper)
        if pmc in guides:
            study, coverage, _ = guides[pmc]
        elif paper["doi"].casefold() == "10.2147/rru.s599921":
            study = "Examined urinary recovery in older patients undergoing robotic radical prostatectomy using the Robosling technique."
            coverage = "Early return of bladder control and whether continence was sustained over follow-up."
        else:
            study, coverage = paper["overview"]
        st.markdown(f"- **What the study did.** {study}")
        st.markdown(f"- **What it covers.** {coverage}")
        if st.checkbox("Approve source", key=f"continence_approve_{pmc}"):
            approved[pmc] = paper
        st.divider()

suggested = None
with suggestions:
    st.subheader("Suggested questions")
    st.caption("Approve the corresponding article to ask its question.")
    for pmc, (_, _, prompt) in guides.items():
        if st.button(prompt, disabled=pmc not in approved, key=f"continence_suggest_{pmc}"):
            suggested = prompt

if not approved:
    st.stop()
papers = approved
records = tuple(
    (f"{pmc}-{number}", text)
    for pmc, paper in papers.items()
    for number, text in enumerate(paper["chunks"], 1)
)
with st.spinner("Preparing the approved article index…"):
    index = build_index(records)

st.success(f"Ready for questions · {len(papers)} approved articles · {index.ntotal} passages")
if suggested:
    st.session_state["continence_question_text"] = suggested
elif "continence_question_text" not in st.session_state:
    st.session_state["continence_question_text"] = "How did the studies define urinary continence, and when did they measure it?"

if hasattr(st, "audio_input"):
    recording = st.audio_input("Record your question", key="continence_recording")
    if recording is not None and st.button("Transcribe into question box", key="continence_transcribe"):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            st.error("Set OPENAI_API_KEY to transcribe a recording.")
        elif recording.size > 25_000_000:
            st.error("Please record a shorter question. The recording exceeds 25 MB.")
        else:
            try:
                with st.spinner("Transcribing your question…"):
                    response = requests.post(
                        "https://api.openai.com/v1/audio/transcriptions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        files={"file": ("question.wav", recording.getvalue(), "audio/wav")},
                        data={"model": "whisper-1"},
                        timeout=(10, 90),
                    )
                    response.raise_for_status()
                    transcript = response.json().get("text", "").strip()
                if transcript:
                    st.session_state["continence_question_text"] = transcript
                else:
                    st.warning("No speech was recognized. Please record your question again.")
            except (requests.RequestException, ValueError) as error:
                st.error(f"Could not transcribe the recording: {error}")
else:
    st.caption("Update Streamlit to enable microphone recording on this page.")

with st.form("continence_question"):
    question = st.text_area(
        "Question for the approved articles",
        key="continence_question_text",
    )
    ask = st.form_submit_button(f"Ask about these {len(papers)} articles")

if (ask or suggested) and question.strip():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        st.error("Set OPENAI_API_KEY in the terminal running Streamlit.")
        st.stop()

    vector = encoder().encode([question], normalize_embeddings=True)
    vector = np.ascontiguousarray(vector, dtype="float32")
    # Rank passages by similarity. Include the best matches from each approved
    # paper so a comparative question can draw evidence from all three.
    _, order = index.search(vector, index.ntotal)
    evidence = {}
    counts = dict.fromkeys(papers, 0)
    for position in order[0]:
        label, passage = records[int(position)]
        pmc = label.split("-")[0]
        if counts[pmc] < 4:
            evidence[label] = passage
            counts[pmc] += 1
        if all(count == 4 for count in counts.values()):
            break

    try:
        with st.spinner("Answering from the approved papers…"):
            claims = live.summarize(
                question, evidence, key, os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
            )
        if not claims:
            st.info("The retrieved passages did not support an answer to this question.")
        for claim in claims:
            st.write(claim["text"])
            st.caption(claim["quote"])
            with st.expander("Supporting source and full passage", expanded=True):
                show_source(claim["id"], evidence, papers, claim["quote"])
        with st.expander(f"View all {len(evidence)} retrieved passages"):
            for label in evidence:
                show_source(label, evidence, papers)
                st.divider()
    except (requests.RequestException, ValueError, KeyError, TypeError) as error:
        if isinstance(error, requests.HTTPError) and error.response is not None and error.response.status_code == 429:
            try:
                details = error.response.json().get("error", {})
                code = details.get("code") or details.get("type") or "unspecified"
            except (ValueError, AttributeError):
                code = "unspecified"
            st.error(f"OpenAI error code: {code} (HTTP 429)")
        else:
            st.error(f"Answer generation failed: {error}")
