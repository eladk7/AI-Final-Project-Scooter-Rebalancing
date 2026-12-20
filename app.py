import io
import time

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement

from dashboard_engine import (
    initialize,
    advance,
    summarize,
    POLICIES,
    POSITIONS,
    OUTPUT,
    ZONE_NAMES,
)

st.set_page_config(
    page_title="ניהול חכם של צי קורקינטים",
    page_icon="🛴",
    layout="wide",
)

st.markdown("""
<style>
html, body, [data-testid="stAppViewContainer"],
[data-testid="stSidebar"] {
    direction: rtl;
    text-align: right;
}
[data-testid="stMetric"] {
    background: rgba(128,128,128,0.07);
    border: 1px solid rgba(128,128,128,0.2);
    border-radius: 14px;
    padding: 16px;
}
.stButton button {
    min-height: 48px;
    border-radius: 10px;
}
[data-testid="stMainBlockContainer"] {
    padding-top: 3rem;
}
</style>
""", unsafe_allow_html=True)

NAMES = {
    "No Rebalancing": "ללא שינוע",
    "Greedy": "אלגוריתם חמדני (Greedy)",
    "Beam Search": "חיפוש מתקדם (Beam Search)",
    "Genetic Algorithm": "אלגוריתם גנטי",
    "Q-Learning": "למידת חיזוק (Q-Learning)",
}

EXPLANATIONS = {
    "No Rebalancing":
        "המשאית אינה מעבירה קורקינטים.",
    "Greedy":
        "בחירת הפעולה המשתלמת ביותר לשעה הקרובה.",
    "Beam Search":
        "בחינת מספר תוכניות שינוע לשלוש שעות קדימה.",
    "Genetic Algorithm":
        "שיפור תוכניות שינוע באמצעות תהליך אבולוציוני.",
    "Q-Learning":
        "בחירת פעולות לפי ניסיון שנצבר במהלך האימון.",
}

ZONES = [
    "אזור מגורים",
    "תחנת רכבת",
    "מרכז העיר",
    "אזור תעסוקה",
    "חוף הים",
]

ICONS = ["🏘️", "🚉", "🏙️", "🏢", "🏖️"]

DEMAND = {
    "נמוך": 0.5,
    "רגיל": 1.0,
    "גבוה": 1.5,
    "קיצוני": 2.0,
}

COLUMNS = {
    "agent": "אלגוריתם",
    "seed": "מספר תרחיש",
    "demand_multiplier": "מכפיל ביקוש",
    "demand": "ביקוש",
    "served": "נסיעות שבוצעו",
    "unmet": "נסיעות שלא נענו",
    "service_rate": "אחוז שירות",
    "distance": "מרחק משאית",
    "relocated": "קורקינטים ששונעו",
    "operational_cost": "עלות תפעולית",
    "reward": "תגמול",
    "decision_seconds": "זמן החלטות בשניות",
    "hour": "שעה",
    "action": "החלטת שינוע",
}


def decision_text(row):
    if row["source"] < 0:
        return "לא בוצע שינוע בשעה זו."

    source = ZONES[int(row["source"])]
    destination = ZONES[int(row["destination"])]
    quantity = int(row["relocated"])

    return (
        f"המשאית העבירה {quantity} קורקינטים "
        f"מ{source} אל {destination}."
    )


def period(hour):
    if hour >= 24:
        return "סיום היממה"
    if 6 <= hour <= 9:
        return "שעות הבוקר - נסיעות לעבודה"
    if 10 <= hour <= 15:
        return "שעות הצהריים"
    if 16 <= hour <= 19:
        return "שעות החזרה הביתה"
    if 20 <= hour <= 22:
        return "שעות הערב"
    return "שעות הלילה"


def city_map(sim):
    env = sim["env"]
    fig = go.Figure()

    for i in range(5):
        for j in range(i + 1, 5):
            x1, y1 = POSITIONS[i]
            x2, y2 = POSITIONS[j]

            fig.add_trace(go.Scatter(
                x=[x1, x2],
                y=[y1, y2],
                mode="lines",
                line=dict(color="#AAB8C2", width=5),
                hoverinfo="skip",
                showlegend=False,
            ))

    if sim["history"]:
        last = sim["history"][-1]

        if last["source"] >= 0:
            x1, y1 = POSITIONS[last["source"]]
            x2, y2 = POSITIONS[last["destination"]]

            fig.add_annotation(
                x=x2, y=y2,
                ax=x1, ay=y1,
                xref="x", yref="y",
                axref="x", ayref="y",
                showarrow=True,
                arrowhead=3,
                arrowwidth=5,
                arrowcolor="#2563EB",
                text="",
            )

    for i, zone in enumerate(ZONES):
        x, y = POSITIONS[i]
        count = int(env.inventory[i])

        color = (
            "#DC2626" if count < 10
            else "#D97706" if count < 15
            else "#059669"
        )

        fig.add_trace(go.Scatter(
            x=[x],
            y=[y],
            mode="markers+text",
            marker=dict(
                size=78,
                color=color,
                line=dict(color="white", width=3),
            ),
            text=[f"{ICONS[i]}<br>{count}"],
            textposition="middle center",
            textfont=dict(size=19, color="white"),
            hovertext=[f"{zone}: {count} קורקינטים"],
            hoverinfo="text",
            showlegend=False,
        ))

        fig.add_annotation(
            x=x, y=y,
            text=zone,
            showarrow=False,
            yshift=-53,
            font=dict(size=16),
        )

    tx, ty = POSITIONS[env.truck_zone]

    fig.add_trace(go.Scatter(
        x=[tx + 0.42],
        y=[ty + 0.32],
        mode="markers+text",
        marker=dict(
            size=35,
            color="#2563EB",
            symbol="square",
        ),
        text=["🚚"],
        textposition="middle center",
        textfont=dict(size=22),
        hovertext=["מיקום המשאית"],
        hoverinfo="text",
        showlegend=False,
    ))

    fig.update_layout(
        height=490,
        margin=dict(l=10, r=10, t=15, b=10),
        xaxis=dict(
            visible=False,
            range=[-0.9, 4.9],
            fixedrange=True,
        ),
        yaxis=dict(
            visible=False,
            range=[-0.7, 2.7],
            fixedrange=True,
        ),
    )

    return fig


def hebrew_frame(frame):
    frame = frame.copy()

    if "agent" in frame:
        frame["agent"] = frame["agent"].map(
            lambda x: NAMES.get(x, x)
        )

    return frame.rename(columns=COLUMNS)


def word_report(comparison):
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(11)

    def rtl(paragraph):
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        paragraph._p.get_or_add_pPr().append(
            OxmlElement("w:bidi")
        )
        for run in paragraph.runs:
            run._r.get_or_add_rPr().append(
                OxmlElement("w:rtl")
            )
        return paragraph

    def heading(text, level=1):
        return rtl(doc.add_heading(text, level))

    def paragraph(text):
        return rtl(doc.add_paragraph(text))

    heading("תיעוד הרצת סימולציה", 0)
    paragraph("איזון צי קורקינטים באמצעות בינה מלאכותית")

    heading("מטרת ההרצה")
    paragraph(
        "השוואת שיטות שינוע קורקינטים "
        "בסביבה עירונית מדומה."
    )

    heading("תנאי הניסוי")
    first = comparison.iloc[0]

    paragraph(
        f"מספר תרחיש: {int(first['seed'])} | "
        f"מכפיל ביקוש: {first['demand_multiplier']}"
    )

    paragraph(
        "100 קורקינטים, חמישה אזורים, "
        "משאית אחת, 24 שעות."
    )

    heading("תוצאות ההרצה")

    table = doc.add_table(rows=1, cols=5)
    table.style = "Table Grid"

    headers = [
        "שיטה",
        "שירות %",
        "נסיעות",
        "לא נענו",
        "תגמול",
    ]

    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = value
        rtl(cell.paragraphs[0])

    for _, row in comparison.iterrows():
        cells = table.add_row().cells

        values = [
            NAMES[row["agent"]],
            f"{row['service_rate']:.2f}",
            str(int(row["served"])),
            str(int(row["unmet"])),
            f"{row['reward']:.2f}",
        ]

        for cell, value in zip(cells, values):
            cell.text = value
            rtl(cell.paragraphs[0])

    heading("מסקנה")

    best = comparison.loc[
        comparison["reward"].idxmax()
    ]

    paragraph(
        f"בהרצה זו, {NAMES[best['agent']]} "
        f"השיג את התגמול הגבוה ביותר: "
        f"{best['reward']:.2f}."
    )

    paragraph(
        "מדובר בתרחיש הדגמה יחיד. "
        "המסקנות המחקריות מבוססות על "
        "אלף הרצות הניסוי הסופי."
    )

    buffer = io.BytesIO()
    doc.save(buffer)

    return buffer.getvalue()


st.title("🛴 ניהול חכם של צי קורקינטים")

st.write(
    "כיצד בינה מלאכותית יכולה להפחית מחסור "
    "בקורקינטים ולשפר את השירות בעיר?"
)

with st.expander("איך משתמשים במערכת?"):
    st.write("""
    1. בחרו אלגוריתם ורמת ביקוש בתפריט.
    2. הפעילו את הסימולציה.
    3. עקבו אחר מלאי הקורקינטים והחלטות המשאית.
    4. השוו בין כל השיטות בתרחיש זהה.
    5. הורידו מסמך Word המתעד את ההרצה.
    """)

with st.sidebar:
    st.header("⚙️ הגדרות הסימולציה")

    policy = st.selectbox(
        "שיטת קבלת החלטות",
        POLICIES,
        index=2,
        format_func=lambda x: NAMES[x],
    )

    st.caption(EXPLANATIONS[policy])

    demand_name = st.selectbox(
        "רמת ביקוש",
        list(DEMAND),
        index=1,
    )

    multiplier = DEMAND[demand_name]

    with st.expander("הגדרות מתקדמות"):
        seed = int(st.number_input(
            "מספר תרחיש אקראי (Seed)",
            min_value=0,
            max_value=1000000,
            value=6000,
            step=1,
            help="אותו מספר מאפשר לשחזר את אותו ביקוש.",
        ))

        speed = st.slider(
            "השהיה בין שעות בשניות",
            0.0, 2.0, 0.5, 0.1,
        )

    reset = st.button(
        "🔄 איפוס הסימולציה",
        use_container_width=True,
    )

    st.divider()
    st.write("100 קורקינטים")
    st.write("5 אזורים בעיר")
    st.write("משאית אחת")
    st.write("קיבולת: 20 קורקינטים")
    st.write("משך: 24 שעות")

settings = (policy, multiplier, seed)

if (
    reset
    or "hebrew_sim" not in st.session_state
    or st.session_state.get("hebrew_settings") != settings
):
    st.session_state.hebrew_sim = initialize(
        policy, multiplier, seed
    )

    st.session_state.hebrew_settings = settings

sim = st.session_state.hebrew_sim
env = sim["env"]

tab1, tab2, tab3 = st.tabs([
    "🏙️ סימולציה חיה",
    "📊 השוואת אלגוריתמים",
    "📈 תוצאות המחקר",
])

with tab1:
    st.subheader(NAMES[policy])

    st.caption(EXPLANATIONS[policy])

    a, b, c = st.columns(3)

    finished = env.hour >= 24

    run_all = a.button(
        "▶️ הפעלת סימולציה",
        type="primary",
        disabled=finished,
        use_container_width=True,
    )

    run_six = b.button(
        "⏩ התקדמות של 6 שעות",
        disabled=finished,
        use_container_width=True,
    )

    run_one = c.button(
        "➡️ התקדמות של שעה",
        disabled=finished,
        use_container_width=True,
    )

    time_slot = st.empty()
    progress_slot = st.empty()
    metrics_slot = st.empty()
    map_slot = st.empty()
    decision_slot = st.empty()

    def render():
        hour = env.hour

        time_slot.subheader(
            f"🕒 {hour:02d}:00 | {period(hour)}"
        )

        progress_slot.progress(hour / 24)

        history = pd.DataFrame(sim["history"])

        total = (
            int(history["demand"].sum())
            if not history.empty else 0
        )

        served = (
            int(history["served"].sum())
            if not history.empty else 0
        )

        reward = (
            float(history["reward"].sum())
            if not history.empty else 0.0
        )

        with metrics_slot.container():
            m = st.columns(5)

            m[0].metric("קורקינטים", int(env.inventory.sum()))
            m[1].metric("בקשות לנסיעה", total)
            m[2].metric("נסיעות שבוצעו", served)
            m[3].metric("לקוחות ללא שירות", total-served)
            m[4].metric(
                "אחוז שירות",
                f"{100*served/total:.1f}%"
                if total else "טרם החל",
            )

            st.write(f"תגמול מצטבר: **{reward:.2f}**")

        map_slot.plotly_chart(
            city_map(sim),
            use_container_width=True,
            key=f"map_{hour}",
        )

        if sim["history"]:
            last = sim["history"][-1]

            decision_slot.info(
                "🧠 החלטת האלגוריתם: "
                + decision_text(last)
                + f" | נסיעות שבוצעו: {last['served']}"
                + f" | לא נענו: {last['unmet']}"
            )
        else:
            decision_slot.info(
                "מצב התחלתי: 20 קורקינטים בכל אזור. "
                "לחצו על הפעלת סימולציה כדי להתחיל."
            )

    steps = (
        24-env.hour if run_all
        else 6 if run_six
        else 1 if run_one
        else 0
    )

    if steps:
        for _ in range(min(steps, 24-env.hour)):
            advance(sim)
            render()

            if run_all and speed:
                time.sleep(speed)

        st.rerun()
    else:
        render()

    st.caption(
        "🟢 מלאי של 15 ומעלה | "
        "🟠 מלאי של 10–14 | "
        "🔴 מלאי מתחת ל-10 | "
        "🚚 מיקום המשאית | "
        "חץ כחול: השינוע האחרון"
    )

    st.caption(
        "הצבעים מציינים ספי מלאי להמחשה, "
        "ולא תחזית מדויקת של מחסור."
    )

    if sim["history"]:
        history = pd.DataFrame(sim["history"])

        st.subheader("ביקוש ושירות לאורך היום")

        chart = history.set_index("hour")[
            ["demand", "served", "unmet"]
        ].rename(columns=COLUMNS)

        st.line_chart(chart)

        st.subheader("יומן החלטות")

        display = history.copy()
        display["action"] = [
            decision_text(r) for r in sim["history"]
        ]

        st.dataframe(
            hebrew_frame(display[[
                "hour", "action", "demand",
                "served", "unmet", "reward"
            ]]),
            hide_index=True,
            use_container_width=True,
        )

        st.download_button(
            "הורדת יומן הרצה",
            history.to_csv(index=False).encode("utf-8-sig"),
            file_name="simulation_log.csv",
            mime="text/csv",
        )

        if env.hour == 24:
            st.success("הסימולציה הסתיימה בהצלחה.")

            OUTPUT.mkdir(parents=True, exist_ok=True)

            filename = (
                f"live_{policy.replace(' ', '_')}"
                f"_{multiplier}x_seed{seed}.csv"
            )

            history.to_csv(
                OUTPUT / filename,
                index=False,
            )

with tab2:
    st.header("איזה אלגוריתם מצליח יותר?")

    st.write(
        "כל השיטות נבדקות על אותו ביקוש "
        "כדי לאפשר השוואה הוגנת."
    )

    st.write(
        f"רמת ביקוש: {demand_name} | "
        f"מספר תרחיש: {seed}"
    )

    if st.button(
        "▶️ הרצת כל חמש השיטות",
        type="primary",
    ):
        summaries = []
        events = []
        progress = st.progress(0)

        for i, name in enumerate(POLICIES):
            with st.spinner(f"מריץ: {NAMES[name]}"):
                current = initialize(
                    name, multiplier, seed
                )

                while current["env"].hour < 24:
                    advance(current)

                summaries.append(
                    summarize(current["history"])
                )

                events.extend(current["history"])

            progress.progress((i+1)/5)

        comparison = pd.DataFrame(summaries)

        assert comparison["demand"].nunique() == 1
        assert len(events) == 120

        OUTPUT.mkdir(parents=True, exist_ok=True)

        prefix = f"hebrew_{multiplier}x_seed{seed}"

        comparison.to_csv(
            OUTPUT / f"{prefix}_summary.csv",
            index=False,
        )

        pd.DataFrame(events).to_csv(
            OUTPUT / f"{prefix}_hourly.csv",
            index=False,
        )

        st.session_state.hebrew_comparison = comparison

    if "hebrew_comparison" in st.session_state:
        comparison = st.session_state.hebrew_comparison

        first = comparison.iloc[0]

        st.caption(
            f"תוצאות הרצה שבוצעה: "
            f"תרחיש {first['seed']}, "
            f"מכפיל ביקוש {first['demand_multiplier']}"
        )

        best = comparison.loc[
            comparison["reward"].idxmax()
        ]

        st.success(
            "השיטה בעלת התגמול הגבוה ביותר בהרצה: "
            + NAMES[best["agent"]]
        )

        st.dataframe(
            hebrew_frame(comparison[[
                "agent", "served", "unmet",
                "service_rate", "operational_cost",
                "reward"
            ]]).round(2),
            hide_index=True,
            use_container_width=True,
        )

        display = hebrew_frame(comparison)

        st.subheader("השוואת אחוז השירות")

        st.bar_chart(
            display.set_index("אלגוריתם")["אחוז שירות"]
        )

        st.subheader("השוואת התגמול")

        st.bar_chart(
            display.set_index("אלגוריתם")["תגמול"]
        )

        st.download_button(
            "📄 הורדת תיעוד ההרצה ב-Word",
            word_report(comparison),
            file_name="Simulation_Report_HE.docx",
            mime=(
                "application/vnd.openxmlformats-"
                "officedocument.wordprocessingml.document"
            ),
            type="primary",
        )

with tab3:
    st.header("תוצאות המחקר המקיף")

    st.write(
        "1,000 הרצות | 50 תרחישים אקראיים | "
        "4 רמות ביקוש | 5 שיטות"
    )

    from pathlib import Path

    path = Path(
        "results/final/analysis/final_rankings.csv"
    )

    if path.exists():
        research = pd.read_csv(path)

        selected = [
            c for c in [
                "agent", "service_rate",
                "served", "unmet",
                "operational_cost", "total_reward"
            ] if c in research.columns
        ]

        if selected:
            st.dataframe(
                hebrew_frame(
                    research[selected].rename(
                        columns={"total_reward": "reward"}
                    )
                ).round(2),
                hide_index=True,
            )

    st.subheader("אחוז שירות לפי רמת ביקוש")

    figure = Path(
        "results/figures/final_service_by_scenario.png"
    )

    if figure.exists():
        st.image(str(figure))

    st.subheader("תגמול לפי רמת ביקוש")

    figure = Path(
        "results/figures/final_reward_by_scenario.png"
    )

    if figure.exists():
        st.image(str(figure))

    st.caption(
        "הגרפים המקוריים של המחקר מוצגים באנגלית "
        "כדי לשמור על התיעוד המקורי."
    )

st.divider()

st.caption(
    "פרויקט סיום בבינה מלאכותית | אלעד קיסר | "
    "סביבת סימולציה סינתטית"
)
