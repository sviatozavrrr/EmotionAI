import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.detector_comparison import (
    create_summary_rows,
    create_detail_rows
)

from core.image_processor import draw_face_boxes

def render_comparison(
    image,
    comparison,
    filename: str,
    show_details: bool = False
):
    """Відображення результатів порівняння."""

    st.divider()

    st.subheader("2. Порівняння детекторів")

    results = comparison["results"]

    successful = [
        result
        for result in results
        if result["status"] == "success"
    ]

    # Загальні показники
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Успішних запусків",
            f"{len(successful)} / {len(results)}"
        )

    with col2:
        st.metric(
            "Загальний час",
            f"{comparison['total_time']:.3f} с"
        )

    with col3:

        if successful:

            fastest = min(
                successful,
                key=lambda item: item["processing_time"]
            )

            st.metric(
                "Найшвидший у цьому запуску",
                fastest["detector_name"]
            )

        else:
            st.metric(
                "Найшвидший",
                "—"
            )

    # Фотографії з результатами
    st.markdown("#### Результати детекції")

    columns = st.columns(len(results))

    for column, result in zip(
        columns,
        results
    ):

        with column:

            st.markdown(
                f"### {result['detector_name']}"
            )

            if result["status"] == "error":

                st.error(result["error"])

                continue

            annotated = draw_face_boxes(
                image,
                result["faces"]
            )

            st.image(
                annotated,
                channels="BGR",
                use_container_width=True
            )

            st.metric(
                "Виявлено облич",
                result["face_count"]
            )

            st.metric(
                "Час аналізу",
                f"{result['processing_time']:.3f} с"
            )

    st.divider()

    # Графік швидкодії
    st.markdown("#### Порівняння швидкодії")

    if successful:

        names = [
            item["detector_name"]
            for item in successful
        ]

        times = [
            item["processing_time"]
            for item in successful
        ]

        colors = [
            "#22C55E"
            if time == min(times)
            else "#818CF8"
            for time in times
        ]

        figure = go.Figure(
            go.Bar(
                x=names,
                y=times,
                marker_color=colors,

                text=[
                    f"{time:.3f} с"
                    for time in times
                ],

                textposition="outside",

                hovertemplate=(
                    "%{x}: %{y:.3f} с"
                    "<extra></extra>"
                )
            )
        )

        figure.update_layout(
            height=340,

            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",

            font=dict(
                color="#F1F5F9"
            ),

            yaxis=dict(
                title="Час аналізу, с",
                range=[
                    0,
                    max(max(times) * 1.2, 0.1)
                ],
                gridcolor="rgba(255,255,255,0.08)"
            ),

            margin=dict(
                l=20,
                r=20,
                t=25,
                b=20
            )
        )

        st.plotly_chart(
            figure,
            use_container_width=True,
            config={"displayModeBar": False},
            key="comparison_speed_chart"
        )

    else:

        st.warning(
            "Немає успішних запусків "
            "для побудови графіка."
        )

    # Таблиці
    summary_df = pd.DataFrame(
        create_summary_rows(comparison)
    )

    detail_df = pd.DataFrame(
        create_detail_rows(comparison)
    )

    st.markdown("#### Зведена таблиця")

    st.dataframe(
        summary_df,
        hide_index=True,
        use_container_width=True
    )

    with st.expander(
        "Детальні результати класифікації",
        expanded=True
    ):

        if detail_df.empty:

            st.info(
                "Облич для відображення немає."
            )

        else:

            st.dataframe(
                detail_df,
                hide_index=True,
                use_container_width=True
            )

    st.caption(
        "Номери облич присвоюються окремо "
        "для кожного детектора. Оцінки моделі "
        "не є показниками точності. "
        "Час включає детекцію та класифікацію "
        "і може включати ініціалізацію моделей."
    )

    # Експорт результатів
    st.divider()

    st.subheader("3. Експорт порівняння")

    summary_csv = summary_df.to_csv(
        index=False,
        sep=";"
    ).encode("utf-8-sig")

    detail_csv = detail_df.to_csv(
        index=False,
        sep=";"
    ).encode("utf-8-sig")

    json_data = json.dumps(
        comparison,
        ensure_ascii=False,
        indent=4
    ).encode("utf-8")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.download_button(
            "Зведення CSV",
            data=summary_csv,
            file_name=f"{filename}_summary.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:

        st.download_button(
            "Детальні результати CSV",
            data=detail_csv,
            file_name=f"{filename}_details.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=detail_df.empty
        )

    with col3:

        st.download_button(
            "Повний результат JSON",
            data=json_data,
            file_name=f"{filename}_comparison.json",
            mime="application/json",
            use_container_width=True
        )
    # ==========================================
    # ТЕХНІЧНА ІНФОРМАЦІЯ
    # ==========================================

    if show_details:

        st.divider()

        st.subheader("Технічна інформація")

        st.markdown("#### Параметри зображення")

        st.json({
            "width": comparison["image_width"],
            "height": comparison["image_height"],
            "total_time": comparison["total_time"],
            "detectors_count": len(results)
        })

        # Окремі технічні дані кожного детектора
        for result in results:

            detector_name = result["detector_name"]

            with st.expander(
                f"Технічні деталі — {detector_name}",
                expanded=False
            ):

                if result["status"] == "error":

                    st.error(result["error"])

                else:

                    st.write(
                        "Кількість облич:",
                        result["face_count"]
                    )

                    st.write(
                        "Час аналізу:",
                        f"{result['processing_time']:.4f} с"
                    )

                    for face in result["faces"]:

                        st.markdown(
                            f"**Обличчя №{face['id']}**"
                        )

                        st.json(face)

                        st.divider()

        # Повний результат усіх трьох детекторів
        with st.expander(
            "Повний результат порівняння (JSON)",
            expanded=False
        ):

            st.json(comparison)