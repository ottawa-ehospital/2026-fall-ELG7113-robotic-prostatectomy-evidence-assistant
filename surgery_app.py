from pathlib import Path
import streamlit as st

root = Path(__file__).resolve().parent
topics = {
    "Urinary Continence":
        "How do studies define bladder control, and when do patients regain it?",
    "Sexual Function and Erectile Recovery":
        "How do studies measure erectile function and describe recovery over time?",
    "Postoperative Complications":
        "Which complications do studies report after surgery, and when do they occur?",
    "Cancer Outcomes":
        "What do studies report about surgical margins and the risk of cancer recurrence?",
}


def page_key(name):
    return "".join(c for c in name.casefold() if c.isalnum())


def show_guide():
    st.title("Evidence guide to robot-assisted radical prostatectomy")
    st.image(
        str(root / "prostatectomy.png"),
        caption="AI-generated illustration of robot-assisted radical prostatectomy.",
        use_container_width=True,
    )
    st.write(
        "This chatbot demonstrates how physicians can use published research "
        "to explore outcomes after robot-assisted radical prostatectomy, "
        "a surgery to remove the prostate as treatment for prostate cancer."
    )


    st.subheader("How to use the chatbot")
    st.markdown(
        "1. **Choose a topic** below to see its assigned articles.\n"
        "2. **Review and approve the articles.** You can add a relevant "
        "open-access paper before approving the list.\n"
        "3. **Ask a question.** The chatbot searches passages from the approved "
        "articles for that topic. Expand the supporting source under an answer "
        "to read the passage in context."
    )

    st.subheader("Choose a topic")
    for title, page in topic_pages.items():
        st.page_link(page, label=title)
        st.caption(topics[title])


files = {page_key(p.stem): p for p in (root / "pages").glob("*.py")}
topic_pages = {}
for title in topics:
    path = files.get(page_key(title))
    if path is None:
        st.error(f"Could not find the page for {title} in the pages folder.")
        st.stop()
    topic_pages[title] = st.Page(str(path), title=title)

guide = st.Page(show_guide, title="Start Here", default=True)
st.navigation([guide, *topic_pages.values()]).run()
