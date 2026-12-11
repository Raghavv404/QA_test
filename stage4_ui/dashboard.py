"""Review pending inspections and record operator decisions."""

import argparse
from pathlib import Path
from threading import Lock

import streamlit as st

from pipeline.reviews import ReviewStore


@st.cache_resource
def inspection_engine(root: Path):
    from pipeline.inspect import Inspector

    return Inspector(root, Path("configs/default.yaml"), Path("outputs/phase2_cropped"), False), Lock()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/phase4"))
    args = parser.parse_args()
    store = ReviewStore(args.root)

    st.set_page_config(page_title="QA inspection review", layout="wide")
    st.title("QA inspection review")
    with st.form("inspect-image"):
        category = st.selectbox("Part type", ("metal_nut", "screw"),
                                format_func=lambda item: item.replace("_", " ").title())
        image = st.file_uploader("Image", type=["png", "jpg", "jpeg"])
        inspect = st.form_submit_button("Inspect image")
    if inspect:
        if image is None:
            st.warning("Choose an image to inspect.")
        else:
            try:
                with st.spinner("Inspecting image…"):
                    engine, lock = inspection_engine(store.root)
                    with lock:
                        result = engine.inspect(image.getvalue(), category)
                st.success(f"Inspection {result['id'][:8]} added to the review queue.")
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"Inspection could not be saved: {exc}")

    st.button("Refresh queue")
    pending = {item["id"]: item for item in store.list()}
    st.subheader(f"Pending reviews ({len(pending)})")
    if pending:
        selected = st.selectbox(
            "Inspection", list(pending),
            format_func=lambda key: f"{pending[key]['category']} · {key[:8]}",
        )
        item = pending[selected]
        st.write(item["reason"])
        for column, name, caption in zip(
            st.columns(3), ("original.png", "crop.png", "heatmap.png"),
            ("Original", "SAM2 crop", "PatchCore heatmap"),
        ):
            image = store.root / selected / name
            if image.is_file():
                column.image(str(image), caption=caption, use_container_width=True)
            else:
                column.caption(f"{caption} unavailable")
        if item["anomaly_score"] is not None:
            st.metric("PatchCore anomaly score", f"{item['anomaly_score']:.3f}")
        if item["classification"]:
            classification = item["classification"]
            st.write(f"Prediction **{classification['label']}** · "
                     f"Confidence **{classification['confidence']:.1%}**")
        with st.form(f"review-{selected}"):
            decision = st.radio("Operator decision", ("pass", "fail"), index=None, horizontal=True)
            submitted = st.form_submit_button("Record decision")
        if submitted:
            if decision is None:
                st.warning("Choose pass or fail.")
            elif store.decide(selected, decision):
                st.rerun()
            else:
                st.warning("This inspection has already been reviewed. Refresh the queue.")
    else:
        st.info("No inspections are waiting for review.")

    st.subheader("Review history")
    reviewed = store.list(reviewed=True)
    if reviewed:
        st.dataframe([
            {"Inspection": item["id"], "Category": item["category"],
             "Decision": item["operator_decision"], "Reviewed at": item["reviewed_at"]}
            for item in reviewed
        ], hide_index=True)


if __name__ == "__main__":
    main()
