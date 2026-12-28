import base64
import csv
import html
from pathlib import Path

import pandas as pd
import streamlit as st

from rag import RAG

ICI = Path(__file__).parent
ICONE = str(ICI / "icone.png")
B64 = base64.b64encode((ICI / "icone.png").read_bytes()).decode()
EXEMPLES = ["Puis-je m'inscrire début octobre ?", "Comment demander une bourse ?",
            "Que faire si je rate un examen ?", "Comment accéder aux ressources numériques ?"]

st.set_page_config(page_title="CampusMind", page_icon=ICONE, layout="centered", initial_sidebar_state="collapsed")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Playfair+Display:wght@500&display=swap');

html, body, [class*="css"], .stMarkdown, .stTextInput, .stChatInput textarea, .stButton button {
    font-family: 'Inter', sans-serif !important;
}

[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],footer{display:none}
.block-container{max-width:760px;padding-top:3.5rem}
.tete{display:flex;align-items:center;gap:.6rem;font-weight:600;font-size:1.05rem}
.tete img{width:34px;border-radius:9px}
.accueil{text-align:center;padding:14vh 0 1.2rem}
.accueil img{width:88px;border-radius:22px}
.accueil h1{font-family:'Playfair Display',Georgia,serif;font-weight:500;font-size:2.3rem;margin-top:.6rem}
[data-testid="stChatMessage"]{background:transparent;padding:.4rem 0}
[data-testid="stChatMessage"]:has(.moi){justify-content:flex-end}
[data-testid="stChatMessage"]:has(.moi)>:not([data-testid="stChatMessageContent"]){display:none}
[data-testid="stChatMessage"]:has(.moi) [data-testid="stChatMessageContent"]{flex:0 1 auto;max-width:80%;background:#F0F2F6;border-radius:20px;padding:.65rem 1.1rem}
[data-testid="stChatInput"]{border-radius:26px}
[data-testid="stChatInput"] textarea{min-height:3rem}
.stButton button{border-radius:99px;border:1px solid #E3E6EB;width:100%;font-size:.88rem}
.fiche{line-height:1.75}
.fiche.refus{color:#6B5A1E}
.puce{display:inline-block;border:1px solid #E3E6EB;border-radius:99px;padding:.15rem .7rem;margin:.5rem .35rem 0 0;font-size:.8rem}
.page{background:#F7F8FA;color:#1F2328;border-radius:12px;padding:.9rem 1.1rem;white-space:pre-wrap;line-height:1.75}
.page mark{background:#FFE89A}
</style>""", unsafe_allow_html=True)

st.session_state.setdefault("messages", [])

gauche, droite = st.columns([5, 1])
gauche.markdown(f'<div class="tete"><img src="data:image/png;base64,{B64}">CampusMind</div>',
                unsafe_allow_html=True)
with droite.popover("Menu"):
    vue = st.radio("Espace", ["Discussion", "Comparaison", "Banc de test"])
    if st.button("Nouvelle discussion"):
        st.session_state.messages = []
    corpus = st.text_input("Dossier du corpus", "corpus_X")
    llm = st.selectbox("Modèle de langage", ["llama3.1", "llama3"])
    embed = st.text_input("Modèle d'embeddings", "mxbai-embed-large")
    threshold = st.slider("Seuil de refus", 0.0, 0.9, 0.45, 0.01)
    k = st.slider("Passages récupérés", 2, 8, 5)
    diagnostic = st.checkbox("Afficher le diagnostic")
    if st.button("Réindexer le corpus"):
        st.cache_resource.clear()
    st.caption("Projet étudiant sur le corpus d'une université fictive.")


@st.cache_resource(show_spinner="Indexation du corpus…")
def load(corpus, llm, embed):
    return RAG(corpus, llm, embed)


try:
    rag = load(corpus, llm, embed)
except Exception as e:
    st.error(f"Indexation impossible : {e}. Vérifiez le dossier et qu'Ollama est lancé.")
    st.stop()


def load_questions(path):
    """Lecture tolérante : guillemets mal placés et virgules non protégées."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    lines = [l for l in text.splitlines() if l.strip()]
    d = max(";,\t|", key=lines[0].count)
    rows = [next(csv.reader([l], delimiter=d)) for l in lines]
    header, n = rows[0], len(rows[0])
    data = []
    for r in rows[1:]:
        if len(r) == 1 and n > 1:  # ligne entière entre guillemets
            r = next(csv.reader(r, delimiter=d))
        if len(r) > n:  # le surplus est recollé dans la dernière colonne
            r = r[:n - 1] + [d.join(r[n - 1:])]
        data.append(r + [""] * (n - len(r)))
    return pd.DataFrame(data, columns=header)


def show(r):
    css = "fiche" if r["ok"] else "fiche refus"
    st.markdown(f'<div class="{css}">{html.escape(r["answer"])}</div>', unsafe_allow_html=True)
    pages = {}
    for e in r["evidence"]:
        pages.setdefault((e["file"], e["section"]), []).append(e)
    if r["ok"]:
        chips = "".join(f'<span class="puce">{html.escape(f)}</span>' for f in sorted({f for f, _ in pages}))
        st.markdown(chips, unsafe_allow_html=True)
        with st.expander("Voir les preuves"):
            for (file, section), items in pages.items():
                page = html.escape(items[0]["text"])
                for e in items:
                    q = html.escape(e["quote"])
                    page = page.replace(q, f"<mark>{q}</mark>")
                st.markdown(f"**{file}**, section « {section} »")
                info = ", ".join(f"{a} : {b}" for a, b in items[0]["meta"].items() if b)
                if info:
                    st.caption(info)
                st.markdown(f'<div class="page">{page}</div>', unsafe_allow_html=True)
    else:
        st.caption(f"Motif du refus : {r['why']} (similarité max {r['score']:.2f}).")
    if diagnostic:
        with st.expander("Passages récupérés (diagnostic)"):
            for h in r["hits"]:
                st.markdown(f"**{h['file']}, {h['section']}** (similarité {h['sim']:.2f})")
                st.text(h["text"])


def bulle(m):
    if m["role"] == "user":
        with st.chat_message("user"):
            st.markdown(f'<div class="moi">{html.escape(m["text"])}</div>', unsafe_allow_html=True)
    else:
        with st.chat_message("assistant", avatar=ICONE):
            show(m["r"])


if vue == "Discussion":
    saisie = st.session_state.pop("attente", None)
    if not st.session_state.messages and not saisie:
        st.markdown(f'<div class="accueil"><img src="data:image/png;base64,{B64}">'
                    '<h1>Comment puis-je vous aider ?</h1></div>', unsafe_allow_html=True)
        with st.container():
            choix = st.chat_input("Demandez à CampusMind", key="debut")
        cols = st.columns(2)
        for i, ex in enumerate(EXEMPLES):
            if cols[i % 2].button(ex):
                choix = ex
        if choix:
            st.session_state.attente = choix
            st.rerun()
    else:
        saisie = st.chat_input("Demandez à CampusMind", key="suite") or saisie
        for m in st.session_state.messages:
            bulle(m)
        if saisie:
            question = {"role": "user", "text": saisie}
            bulle(question)
            with st.spinner("Recherche dans les documents…"):
                try:
                    r = rag.answer(saisie, threshold, k)
                except Exception as e:
                    st.error(f"Réponse impossible : {e}. Vérifiez qu'Ollama est lancé.")
                    st.stop()
            reponse = {"role": "assistant", "r": r}
            bulle(reponse)
            st.session_state.messages += [question, reponse]
elif vue == "Comparaison":
    st.title("LLM seul ou CampusMind ?")
    q2 = st.text_input("Question à comparer")
    if st.button("Comparer") and q2:
        left, right = st.columns(2)
        with left.container(border=True):
            st.subheader("LLM seul")
            st.caption("Sans source : rien ne permet de vérifier.")
            st.write(rag.llm_alone(q2))
        with right.container(border=True):
            st.subheader("CampusMind")
            show(rag.answer(q2, threshold, k))
else:
    st.title("Banc de test")
    path = next(Path(corpus).rglob("questions_test.csv"), None)
    if not path:
        st.info("Placez questions_test.csv dans le dossier du corpus.")
    else:
        df = load_questions(path)
        guess = next((i for i, c in enumerate(df.columns) if "question" in c.lower()), 0)
        col = st.selectbox("Colonne des questions", df.columns, index=guess)
        alone = st.checkbox("Ajouter les réponses du LLM seul")
        if st.button("Lancer les questions"):
            rows, bar = [], st.progress(0.0)
            for n, question in enumerate(df[col].astype(str), 1):
                r = rag.answer(question, threshold, k)
                row = {"question": question, "réponse": r["answer"], "répondu": r["ok"],
                       "similarité": round(r["score"], 3),
                       "sources": "; ".join(sorted({f"{e['file']} ({e['section']})" for e in r["evidence"]})),
                       "extraits": " | ".join(e["quote"] for e in r["evidence"])}
                if alone:
                    row["LLM seul"] = rag.llm_alone(question)
                rows.append(row)
                bar.progress(n / len(df))
            st.session_state.results = pd.DataFrame(rows)
        if "results" in st.session_state:
            res = st.session_state.results
            st.metric("Questions avec réponse sourcée", f"{int(res['répondu'].sum())} / {len(res)}")
            st.dataframe(res, use_container_width=True)
            st.download_button("Télécharger les résultats", res.to_csv(index=False).encode("utf-8-sig"),
                               "resultats.csv")
