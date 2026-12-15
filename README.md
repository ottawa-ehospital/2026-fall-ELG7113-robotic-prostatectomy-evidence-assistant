# Robotic Prostatectomy Evidence Assistant

**Iman Nikkhouyshirazi - 101358662**  
ELG7113 · University of Ottawa · Fall 2026

This Streamlit application helps physicians review published research on outcomes after robot-assisted radical prostatectomy. Physicians select the studies the assistant can search, ask a question, and inspect the passages behind each answer.

The project addresses a common difficulty in comparing studies. Two papers may describe “recovery” using different definitions or follow-up periods. For example, a result measured at three months may tell a different story from one measured at a year. The assistant displays the source text so readers can check those details.

> This educational prototype supports literature review. Its clinical accuracy has not been validated. Do not enter identifiable patient information or use the output to make treatment decisions.

## Run the application

Use Python 3.12, an internet connection, and an OpenAI API key with available API credit. Local retrieval runs on the CPU. A dedicated GPU is unnecessary. The first run may take longer while the app downloads the embedding model and articles.

### 1. Install dependencies

Open a PowerShell terminal in the repository folder containing `surgery_app.py`. These commands use the virtual environment directly, so PowerShell activation is optional.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

PyMuPDF enables PDF page matching.

### 2. Configure OpenAI

Create a local file named `.env` beside `surgery_app.py`. Replace the placeholder with your own key.

```dotenv
OPENAI_API_KEY=replace_with_your_own_key
OPENAI_MODEL=gpt-4.1-mini
```

`OPENAI_MODEL` is optional. The default answer model is GPT-4.1 mini. Keep `.env` out of Git and never paste a real key into this README. Answer generation and audio transcription can incur API charges.

### 3. Start Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run surgery_app.py
```

With the virtual environment already activated, use `python -m streamlit run surgery_app.py`. Open the local URL printed in the terminal. The **Start Here** page should show four topics. Press **Ctrl+C** in the terminal to stop the server.

## Try a question

1. Open **Urinary Continence** and find the study about bladder neck sparing.
2. Review its summary and select **Approve source**. Approve additional studies if you want to compare them.
3. Type or select the question *How did pad-free recovery compare with and without bladder neck sparing?*
4. Submit the question and expand **Supporting source and full passage**. Check which follow-up times the quotation actually supports.
5. Expand the list of retrieved passages to see what else the model received. For a quick check of source selection, exclude one article, keep another approved, repeat the question, and compare the passage IDs.

## Research topics

| Topic | Example research question |
| --- | --- |
| Urinary Continence | How did studies define pad-free recovery, and when did they measure it? |
| Sexual Function and Erectile Recovery | How did studies define recovery relative to baseline function? |
| Postoperative Complications | Which complications did the studies report, and over what time period? |
| Cancer Outcomes | How did studies relate surgical margin status to biochemical recurrence? |

Each topic starts with three candidate articles. To include another study, open **Add a source**, enter a DOI, PubMed Central identifier (PMCID), or supported PMC article link, then select **Add article to this topic**. Approve the article to include it in the search. The app needs downloadable full-text XML from Europe PMC. A valid DOI alone does not guarantee access.

## How the code works

The assistant uses retrieval-augmented generation (RAG). Adding a paper changes the searchable collection without retraining the language model.

1. **Prepare the articles.** The topic page parses XML paragraphs and table rows, preserving section labels and attaching available table headers to rows. It splits each block into passages of up to 80 words with a 15-word overlap between consecutive full windows.
2. **Index approved passages.** Sentence Transformers runs `all-MiniLM-L6-v2` locally to generate normalized embeddings. FAISS stores the vectors in an `IndexFlatIP` index. The app keeps the passage text and IDs alongside the index.
3. **Retrieve evidence.** The same encoder converts the question into a vector. FAISS ranks passages by inner product, equivalent to cosine similarity for normalized vectors. The app selects up to four passages per approved paper. Four approved papers can therefore supply up to 16 passages.
4. **Generate claims.** The app sends the question and selected passages to OpenAI. Each returned claim must include a passage ID and a supporting quotation.
5. **Check references.** The app discards claims with an unknown ID or a quotation absent from the cited passage. It displays a PDF page number only when it finds a unique text match.

### Voice input and data handling

Typed, suggested, and dictated questions share an editable text field. Review technical terms and numbers before submitting.

| Topic pages | When audio is sent to OpenAI | Transcription model |
| --- | --- | --- |
| Urinary Continence and Sexual Function | After selecting **Transcribe into question box** | `whisper-1` |
| Postoperative Complications and Cancer Outcomes | Automatically when recording stops | `gpt-4o-mini-transcribe` |

The application caches downloaded articles under `topic_evidence/` on the machine running Streamlit. The final workflow builds its own search index from approved articles. No prebuilt FAISS database or patient records are required.

## Project files

| Path | Purpose |
| --- | --- |
| `surgery_app.py` | Starts the application and registers the four topic pages |
| `prostatectomy.png` | AI-generated illustration on the welcome page |
| `pages/Urinary_Continence.py` | Continence research and question interface |
| `pages/Sexual_Function_and_Erectile_Recovery.py` | Sexual function research and question interface |
| `pages/Postoperative_Complications.py` | Complication research and question interface |
| `pages/Cancer_Outcomes.py` | Cancer outcomes research and question interface |
| `pages/Live_Evidence.py` | Shared answer generation and quotation checks used by all four pages |
| `surgery_dictation.py` | Shared voice input for the complications and cancer outcomes pages |

## Troubleshooting and limitations

- **The wrong home page opens.** Start `surgery_app.py`.
- **No article loads.** Check internet access and whether Europe PMC provides full-text XML. Try a PMCID if DOI lookup fails.
- **The API key is missing.** Confirm the file is named `.env`, not `.env.txt`, and restart Streamlit after editing it.
- **PDF page unverified.** Check that PyMuPDF is installed. A missing PDF, repeated text, or layout differences can prevent a unique match.
- **No supported answer appears.** Retrieval may have missed a relevant passage, or the quotation checks may have rejected the response. Inspect the retrieved passages before concluding that the literature lacks an answer.
- **A quotation appears correct.** An exact text match establishes that the wording occurs in the passage. It cannot prove the interpretation. Verify study groups, table headings, units, follow-up periods, and references to earlier studies in the original publication.
