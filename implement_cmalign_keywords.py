#!/usr/bin/env python3
"""Finish ONLY the Streamlit UI update after the original patch partially succeeded.
Run from the root of your CMAlign checkout: python finish_cmalign_keywords_ui.py
"""
from pathlib import Path
import ast

path = Path('UI/app.py')
ui = path.read_text(encoding='utf-8')

# Replace the UI renderer using actual Python function anchors, not comment spacing.
start = ui.index('def display_rag_results(text):')
end = ui.index('\n\nAPI_URL = ', start)
renderer = '''def display_rag_results(text):
    st.subheader("Image Description")
    st.write(text.get("image_description", ""))

    visual = text.get("visual_keywords", [])
    st.markdown("**Visual Keywords**")
    st.write(", ".join(visual) if visual else "None extracted")

    st.subheader("Investigative Findings")
    findings = text.get("investigative_findings", [])
    if not findings:
        st.info("No applicable knowledge entries identified.")

    risk_colors = {
        "Low": "green", "Medium": "orange",
        "High": "red", "Not assessable": "gray",
    }
    for finding in findings:
        with st.container(border=True):
            st.markdown(f"**{finding['vr_id']} — {finding['vr_title']}**")
            st.markdown("**Observation**")
            st.write(finding["observation"])
            st.markdown("**Significance**")
            st.write(finding["significance"])
            col1, col2 = st.columns(2)
            risk = finding["risk"]
            color = risk_colors.get(risk, "gray")
            col1.markdown(f"**Risk:** :{color}[{risk}]")
            col2.markdown(f"**Confidence:** {finding['confidence']}")

    investigative = text.get("investigative_keywords", [])
    st.markdown("**Investigative Keywords**")
    st.write(", ".join(investigative) if investigative else "None extracted")
'''
ui = ui[:start] + renderer + ui[end:]

# Actual stable anchor in the existing UI: old single-image conditional.
start = ui.index('                    if "results" not in data:')
end = ui.index('                except requests.HTTPError as exc:', start)
result_renderer = '''                    # Unified response schema for single images, batches and ZIP files.
                    results = data["results"]
                    st.markdown("### Processing complete")
                    st.write(
                        f"Processed: **{data.get('count', len(results))}**  "
                        f"| Successful: **{data.get('successful', 0)}**  "
                        f"| Failed: **{data.get('failed', 0)}**"
                    )
                    st.divider()
                    for index, result in enumerate(results, start=1):
                        filename = result.get("in_filename", f"Image {index}")
                        st.markdown(f"#### {index}. {filename}")
                        if result.get("status") == "success":
                            display_rag_results(result["description"]["text"])
                        else:
                            st.error(result.get("error", "Unknown processing error"))

'''
ui = ui[:start] + result_renderer + ui[end:]
# Remove obsolete descriptive comments retained above the old conditional.
old_comment = '''                    # ======================================
                    # SINGLE IMAGE RESPONSE
                    #
                    # Keep compatibility with the original
                    # API response.
                    # ======================================

'''
ui = ui.replace(old_comment, '')
ast.parse(ui, filename=str(path))
path.write_text(ui, encoding='utf-8')
print('Updated: UI/app.py')
print('Streamlit UI syntax validation passed.')
print('Note: The other four files were already updated by the original script.')