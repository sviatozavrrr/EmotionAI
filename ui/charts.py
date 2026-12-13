import plotly.graph_objects as go

from core.constants import (
    EMOTION_LABELS,
    EMOTION_COLORS
)


def create_emotion_chart(
    emotions: dict
) -> go.Figure:
    """Створення графіка оцінок мімічних виразів."""

    sorted_emotions = sorted(
        emotions.items(),
        key=lambda item: item[1],
        reverse=True
    )

    labels = []
    scores = []
    colors = []

    for emotion, score in sorted_emotions:

        labels.append(
            EMOTION_LABELS.get(
                emotion,
                emotion
            )
        )

        scores.append(float(score))

        # Перетворення BGR на RGB
        b, g, r = EMOTION_COLORS.get(
            emotion,
            (160, 160, 160)
        )

        colors.append(
            f"rgb({r}, {g}, {b})"
        )

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",

            marker=dict(
                color=colors,
                cornerradius=5
            ),

            text=[
                f"{score:.2f}%"
                for score in scores
            ],

            textposition="outside",
            cliponaxis=False,

            hovertemplate=(
                "%{y}: %{x:.2f}%"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        height=360,

        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",

        font=dict(
            color="#F1F5F9",
            size=13
        ),

        margin=dict(
            l=10,
            r=50,
            t=15,
            b=35
        ),

        xaxis=dict(
            range=[0, 100],
            ticksuffix="%",
            gridcolor="rgba(255,255,255,0.08)",
            fixedrange=True,
            zeroline=False
        ),

        yaxis=dict(
            autorange="reversed",
            fixedrange=True
        ),

        showlegend=False,
        bargap=0.35
    )

    return fig