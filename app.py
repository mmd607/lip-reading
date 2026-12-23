"""Lip-reading panel:  streamlit run app.py"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from lipread import face  # noqa: E402
from lipread.pipeline import Pipeline, Quality  # noqa: E402
from lipread.preview import mouth_video  # noqa: E402
from lipread.topics import TopicModel  # noqa: E402

USER = ROOT / "user_data"
ADAPTER, TOPICS = USER / "adapter.pt", USER / "topics.json"
VIDEO_TYPES = ["mp4", "mov", "mkv", "avi", "webm", "mpg", "m4v"]

TEXT = {
    "title": ("What are they talking about?", "دربارهٔ چه حرف می‌زند؟"),
    "intro": (
        "Reads English from lip and chin movement. The sound of the video is never used on the Analyse tab. "
        "Everything runs on this computer. Use videos of people who agreed to it.",
        "انگلیسی را از حرکت لب و چانه می‌خواند. در بخش «تحلیل» از صدای فیلم استفاده نمی‌شود. "
        "همه‌چیز روی همین کامپیوتر اجرا می‌شود. فقط از فیلم کسانی استفاده کن که رضایت داده‌اند.",
    ),
    "analyse": ("Analyse", "تحلیل"),
    "teach": ("Teach", "آموزش"),
    "upload": ("Video of one person speaking English", "فیلم یک نفر که انگلیسی حرف می‌زند"),
    "limit": ("Seconds to analyse", "چند ثانیه تحلیل شود"),
    "force": ("Try even if the mouth is too small", "حتی اگر دهان خیلی کوچک است امتحان کن"),
    "run": ("Read the lips", "لب‌خوانی کن"),
    "loading": ("Loading the lip-reading model", "بارگذاری مدل لب‌خوانی"),
    "working": ("Following the face and reading the lips", "دنبال‌کردن چهره و خواندن لب‌ها"),
    "noface": ("No face was found in this video.", "در این فیلم چهره‌ای پیدا نشد."),
    "unreadable": (
        "Not recognisable: the mouth is about {px:.0f} pixels wide and the model needs at least {low:.0f}. "
        "Film closer, zoom optically, or record in 4K.",
        "قابل تشخیص نیست: پهنای دهان حدود {px:.0f} پیکسل است و مدل دست‌کم {low:.0f} پیکسل لازم دارد. "
        "نزدیک‌تر فیلم بگیر، زوم اپتیکال کن یا 4K ضبط کن.",
    ),
    "weak": (
        "Weak picture (small, turned or partly hidden mouth). Treat the result as a guess.",
        "تصویر ضعیف است (دهان کوچک، چرخیده یا پنهان). نتیجه را فقط یک حدس بدان.",
    ),
    "topic": ("Topic", "موضوع"),
    "unclear": ("Unclear", "نامشخص"),
    "unclear_why": (
        "Too few recognisable topic words were read to name a topic.",
        "کلمهٔ کافی برای تشخیص موضوع خوانده نشد.",
    ),
    "because": ("Because of: ", "به‌خاطر این کلمه‌ها: "),
    "words": ("Words read from the lips", "کلمه‌هایی که از لب خوانده شد"),
    "faint": ("Paler words are less certain.", "کلمه‌های کم‌رنگ‌تر اطمینان کمتری دارند."),
    "nothing": ("No speech was read.", "گفتاری خوانده نشد."),
    "confidence": ("Model confidence", "اطمینان مدل"),
    "mouth": ("Mouth width", "پهنای دهان"),
    "seen": ("Face visible", "چهره دیده شد"),
    "zoomed": ("What the model sees", "چیزی که مدل می‌بیند"),
    "movement": ("Lip and chin movement", "حرکت لب و چانه"),
    "lips": ("Lip opening", "بازشدن لب"),
    "chin": ("Chin drop", "پایین‌آمدن چانه"),
    "seconds": ("Seconds", "ثانیه"),
    "teach_intro": (
        "Add videos with clear sound. Speech is transcribed from the sound and used to teach the lip reader these "
        "faces. At least two videos are needed: one is held back to check that reading really improved.",
        "فیلم‌هایی با صدای واضح بده. صدا به متن تبدیل می‌شود و مدل با آن، این چهره‌ها را یاد می‌گیرد. "
        "دست‌کم دو فیلم لازم است: یکی کنار گذاشته می‌شود تا معلوم شود خواندن واقعاً بهتر شده.",
    ),
    "teach_upload": ("Videos with sound", "فیلم‌های صدادار"),
    "teach_topic": ("Topic of {name}", "موضوع {name}"),
    "teach_none": ("(no label)", "(بدون موضوع)"),
    "epochs": ("Training rounds", "تعداد دور آموزش"),
    "teach_run": ("Start learning", "شروع آموزش"),
    "need_two": ("Add at least two videos.", "دست‌کم دو فیلم اضافه کن."),
    "hearing": ("Preparing {name}", "آماده‌سازی {name}"),
    "learning": ("Learning", "در حال یادگیری"),
    "no_clips": (
        "Not enough clips with both clear speech and a visible face.",
        "بخش کافی با گفتار واضح و چهرهٔ دیده‌شده پیدا نشد.",
    ),
    "improved": (
        "Word error on the held-back video, near and simulated far: {a:.0%} before, {b:.0%} after. The new version is now in use.",
        "خطای کلمه روی فیلم کنارگذاشته، از نزدیک و دورِ شبیه‌سازی‌شده: قبل {a:.0%}، بعد {b:.0%}. نسخهٔ جدید فعال شد.",
    ),
    "not_improved": (
        "No improvement on the held-back video (word error {a:.0%}), so the previous version was kept.",
        "روی فیلم کنارگذاشته بهتر نشد (خطای کلمه {a:.0%})، پس نسخهٔ قبلی ماند.",
    ),
    "topics_learned": ("Topic words learned: {n}", "کلمه‌های موضوعی یادگرفته‌شده: {n}"),
    "adapted": ("Using the version trained on your videos.", "نسخهٔ آموزش‌دیده با فیلم‌های خودت فعال است."),
}

st.set_page_config("Lip reading", layout="wide")
language = st.sidebar.radio("Language / زبان", ["فارسی", "English"])
FA = language == "فارسی"
if FA:
    st.markdown(
        "<style>.stMain .stMarkdown, .stMain [data-testid=stAlert], .stMain label, .stMain h1, .stMain h3,"
        " .stMain [data-testid=stCaptionContainer] {direction: rtl; text-align: right}</style>",
        unsafe_allow_html=True,
    )


def t(key: str, **values) -> str:
    return TEXT[key][FA].format(**values)


@st.cache_resource(show_spinner=False)
def pipeline() -> Pipeline:
    return Pipeline(adapter=ADAPTER, topics=TopicModel.load(TOPICS))


def store(upload, folder: str) -> Path:
    path = Path(folder) / f"{upload.file_id}{Path(upload.name).suffix.lower()}"
    path.write_bytes(upload.getbuffer())
    return path


def words_html(words) -> str:
    # Words come from the model's fixed vocabulary (letters, digits, apostrophe): no HTML inside.
    spans = " ".join(f'<span style="opacity:{0.35 + 0.65 * p:.2f}" title="{p:.0%}">{w.lower()}</span>' for w, p in words)
    return f'<div dir="ltr" style="text-align:left;font-size:1.25rem;line-height:1.7">{spans}</div>'


def show(result, clip: bytes | None) -> None:
    quality = result.quality
    if result.signals is None:
        st.error(t("noface"))
        return
    if quality.level == "unreadable":
        st.error(t("unreadable", px=quality.mouth_px, low=Quality.LOW_PX))
    elif quality.level == "weak":
        st.warning(t("weak"))

    if result.topic is not None:
        left, right = st.columns([3, 2])
        with left:
            label = result.topic.label()
            st.subheader(f"{t('topic')}: {label or t('unclear')}")
            if label:
                st.markdown(t("because") + "، ".join(w for w, _ in result.topic.evidence[:6]))
                table = pd.DataFrame(result.topic.ranked[:5], columns=["topic", "p"])
                st.altair_chart(
                    alt.Chart(table, height=170)
                    .mark_bar(color="#0f766e", height=14, cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("p", title=None, axis=alt.Axis(format="%", grid=False), scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("topic", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
                        tooltip=["topic", alt.Tooltip("p", format=".0%")],
                    ),
                    width="stretch",
                )
            else:
                st.markdown(t("unclear_why"))
            st.markdown(f"### {t('words')}")
            if result.words:
                st.markdown(words_html(result.words), unsafe_allow_html=True)
                st.caption(t("faint"))
            else:
                st.markdown(t("nothing"))
        with right:
            if clip:
                st.markdown(f"### {t('zoomed')}")
                st.video(clip, loop=True, autoplay=True, muted=True)

    a, b, c = st.columns(3)
    a.metric(t("mouth"), f"{quality.mouth_px:.0f} px")
    b.metric(t("seen"), f"{quality.face_seen:.0%}")
    c.metric(t("confidence"), f"{result.confidence:.0%}" if result.words else "–")

    st.markdown(f"### {t('movement')}")
    s, seconds = result.signals, np.arange(len(result.signals.opening)) / face.FPS
    chin = s.jaw - np.percentile(s.jaw, 5)
    data = pd.concat(
        pd.DataFrame({"s": seconds, "v": np.where(result.track.seen, v, np.nan), "k": k})
        for k, v in ((t("lips"), s.opening), (t("chin"), chin))
    )
    st.altair_chart(
        alt.Chart(data, height=220)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("s", title=t("seconds"), axis=alt.Axis(grid=False)),
            y=alt.Y("v", title=None),
            color=alt.Color("k", title=None, legend=alt.Legend(orient="top"), scale=alt.Scale(range=["#0f766e", "#c2410c"])),
        ),
        width="stretch",
    )


st.title(t("title"))
st.markdown(t("intro"))
analyse_tab, teach_tab = st.tabs([t("analyse"), t("teach")])

with analyse_tab:
    if ADAPTER.exists():
        st.caption(t("adapted"))
    upload = st.file_uploader(t("upload"), VIDEO_TYPES)
    one, two = st.columns(2)
    limit = one.slider(t("limit"), 5, 180, 60, 5)
    force = two.checkbox(t("force"))
    if st.button(t("run"), type="primary", disabled=upload is None):
        with tempfile.TemporaryDirectory() as folder:
            path = store(upload, folder)
            with st.spinner(t("loading")):
                pipe = pipeline()
            try:
                with st.spinner(t("working")):
                    result = pipe.analyse(path, force=force, max_seconds=limit)
                    crops = [s.crops for s in result.segments]
                    clip = mouth_video(np.concatenate(crops)) if crops else None
                st.session_state["result"] = (upload.file_id, result, clip)
            except Exception as error:  # a broken upload must not take the panel down
                st.session_state.pop("result", None)
                st.error(f"{type(error).__name__}: {error}")
    if upload is not None:
        saved = st.session_state.get("result")
        if saved and saved[0] == upload.file_id:
            show(saved[1], saved[2])
        with st.expander(upload.name):
            st.video(upload)

with teach_tab:
    st.markdown(t("teach_intro"))
    uploads = st.file_uploader(t("teach_upload"), VIDEO_TYPES, accept_multiple_files=True)
    known = TopicModel.load(TOPICS).topics
    labels = {
        u.file_id: st.selectbox(t("teach_topic", name=u.name), [t("teach_none"), *known], key=f"topic-{u.file_id}", accept_new_options=True)
        for u in uploads
    }
    epochs = st.slider(t("epochs"), 2, 20, 8)
    if st.button(t("teach_run"), type="primary", disabled=not uploads):
        if len(uploads) < 2:
            st.warning(t("need_two"))
            st.stop()
        from lipread.adapt import adapt, examples_from_video

        pipe, clips = pipeline(), []
        with tempfile.TemporaryDirectory() as folder:
            for u in uploads:
                with st.spinner(t("hearing", name=u.name)):
                    clips.append(examples_from_video(store(u, folder), pipe.detect))
        usable = [i for i, c in enumerate(clips) if c]
        if len(usable) < 2:
            st.error(t("no_clips"))
            st.stop()
        # Hold back the usable video with the fewest clips: training keeps the most material.
        back = min(usable, key=lambda i: len(clips[i]))
        train = [e for i in usable if i != back for e in clips[i]]
        with st.spinner(t("learning")):
            chart = st.empty()
            rows: list[dict] = []

            def tick(row):
                rows.append(row)
                chart.altair_chart(
                    alt.Chart(pd.DataFrame(rows), height=200).mark_line(point=True).encode(x="epoch:O", y="wer:Q"),
                    width="stretch",
                )

            report = adapt(pipe.model, pipe.tokenizer, train, clips[back], ADAPTER, epochs, progress=tick)
        # Topic words come from every labelled video, spoken words being the reliable source.
        learned = 0
        for u, c in zip(uploads, clips):
            if labels[u.file_id] and labels[u.file_id] != t("teach_none"):
                learned += pipe.topics.learn(labels[u.file_id], " ".join(e.text for e in c))
        if learned:
            pipe.topics.save(TOPICS)
            st.success(t("topics_learned", n=learned))
        if report.kept:
            st.success(t("improved", a=report.wer_before, b=report.wer_after))
        else:
            st.info(t("not_improved", a=report.wer_before))
