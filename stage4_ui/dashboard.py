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
                st.session_state["selected_inspection"] = result["id"]
                st.success(f"Inspection {result['id'][:8]} added to the review queue.")
            except ImportError as exc:
                st.error(f"Could not load an inspection dependency: {exc}")
                st.caption("From the repository root, launch the dashboard with the project Python.")
                st.code("vevn/bin/python -m streamlit run stage4_ui/dashboard.py", language="bash")
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"Inspection could not be saved: {exc}")

    st.button("Refresh queue")
    pending = {item["id"]: item for item in store.list()}
    st.subheader(f"Pending reviews ({len(pending)})")
    if pending:
        if st.session_state.get("selected_inspection") not in pending:
            st.session_state["selected_inspection"] = next(iter(pending))
        selected = st.selectbox(
            "Inspection", list(pending),
            format_func=lambda key: f"{pending[key]['category']} · {key[:8]}",
            key="selected_inspection",
        )
        item = pending[selected]
        st.subheader("Inspection evidence")
        original, sam2, patchcore = st.columns(3)
        for column, title, filename in (
            (original, "Original image", "original.png"),
            (sam2, "SAM2 crop", "crop.png"),
            (patchcore, "PatchCore heatmap", "heatmap.png"),
        ):
            column.markdown(f"**{title}**")
            image = store.root / selected / filename
            if image.is_file():
                column.image(str(image), use_container_width=True)
            else:
                column.caption("Image unavailable")
        if item["anomaly_score"] is not None:
            patchcore.metric("Anomaly score", f"{item['anomaly_score']:.4f}")

            patchcore.caption("Red marks the strongest response within this crop.")
            if "raw_distance" in item:
                patchcore.caption(f"Raw distance {item['raw_distance']:.3f}")
        if item.get("crop_suspect"):
            sam2.warning("Check that the whole part is visible.")
        if item.get("mask_inverted"):
            sam2.caption("Background mask inverted.")
        st.write(item["reason"])
        geometry = item.get("geometry")
        if geometry:
            with st.expander("Size and shape", expanded=bool(geometry.get("violations") or geometry.get("borderline"))):
                if geometry.get("error"):
                    st.warning(f"Geometry check failed: {geometry['error']}")
                for violation in geometry.get("violations", []):
                    st.error(violation["message"])
                for close in geometry.get("borderline", []):
                    st.warning(close["message"])
                if geometry.get("features"):
                    if not geometry.get("spec"):
                        st.caption("No tolerance spec for this part type; measurements only.")
                    st.dataframe([{"Feature": name.replace("_", " "), "Value": value,
                                   "Unit": geometry["unit"]}
                                  for name, value in geometry["features"].items()],
                                 hide_index=True)
        with st.expander("Ollama classifier output", expanded=False):
            classification = item["classification"]
            if classification:
                st.write(f"Prediction **{classification['label']}** · "
                         f"Reported confidence **{classification['confidence']:.1%}**")
            else:
                st.caption("No classifier output for this inspection.")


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
