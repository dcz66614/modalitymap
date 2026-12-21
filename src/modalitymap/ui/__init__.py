"""Streamlit + Plotly user interface (P060, T009).

``charts`` holds pure report-dict-to-Figure builders (no Streamlit
import, unit-testable), ``components`` the Streamlit rendering
helpers, and ``app`` the single-page entry point
(``streamlit run src/modalitymap/ui/app.py``). Nothing is re-exported
here, so importing the package has no UI side effects.
"""

__all__: list[str] = []
