"""Gridlytics theme: all CSS in one place, injected once per run by inject_theme() (called at the top of app.py main()).

Design piece 1 = fonts only. Barlow Condensed 700 italic (title, headings, big numbers), Titillium Web 400/600/700 (question and
answer text), Barlow 400/500/600 (other UI text), Geist Mono 400/500 (code, tables, model ids, pills), loaded with one Google Fonts
@import (display=swap) and every family has a fallback stack, so the app still works offline. st.dataframe tables are drawn on a
canvas that takes its font from Streamlit's theme settings, not CSS, so they keep their font."""
import streamlit as st

# Order inside CSS (later rules win). No /* */ comments or blank lines in the string: app_check guards its shape.
#   - layout and colours: kerb, stat bar, flags, sticky result box
#   - fonts (design piece 1): 1 Barlow for UI text (named elements only, never * or bare span, so icons keep their icon font);
#     2 Titillium Web for the question and answer; 3 back to Barlow for UI text inside a chat message (trace, captions, option
#     buttons); 4 Barlow Condensed 700 italic for headings and big numbers; 5 Geist Mono for code, HTML tables, model ids, pills;
#     last, the icon font guard
#   - "team radio" panel (design piece 2): only messages with the user avatar. The caption is a ::before on the message content,
#     so no HTML is needed. The waveform is a percent-encoded inline SVG
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:ital,wght@1,700&family=Barlow:wght@400;500;600&family=Geist+Mono:wght@400;500&family=Titillium+Web:wght@400;600;700&display=swap');
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li, .gl-answer,
[class*="st-key-ans_"] p, [class*="st-key-ans_"] li, [class*="st-key-expl_"] p, [class*="st-key-expl_"] li {
  font-size: 1.02rem; line-height: 1.5;}
[class*="st-key-ans_"], [class*="st-key-expl_"] {margin-bottom: 1.2rem;}
.block-container {padding-top: 3rem;}
[data-testid="stHeading"] h1 {font-size: 1.7rem; color: #15151E;
  letter-spacing: 0.03em; padding: 0; margin: 0;}
.gl-kerb {height: 7px; margin: 0.15rem 0 0.45rem 0; border-radius: 2px;
  background: repeating-linear-gradient(90deg, #E10600 0 16px, #FFFFFF 16px 32px); box-shadow: inset 0 0 0 1px #15151E22;}
.gl-statbar {background: #15151E; color: #FFFFFF; border-radius: 4px; padding: 0.3rem 0.8rem; margin-bottom: 0.5rem;
  display: flex; flex-wrap: wrap; gap: 0.2rem 1.2rem; align-items: center; font-size: 0.85rem;}
.gl-statbar .gl-tag {color: #ECEDEF; opacity: 0.75; margin-right: auto;}
.gl-pill {display: inline-flex; align-items: center; gap: 0.4rem;}
.gl-dot {width: 0.62rem; height: 0.62rem; border-radius: 50%; display: inline-block;}
.gl-dot-green {background: #1E9E57;} .gl-dot-yellow {background: #F5C400;} .gl-dot-red {background: #E10600;}
.st-key-resultbox, div:has(> .st-key-resultbox) {position: sticky; top: 3.6rem; align-self: flex-start;}
.gl-key {font-size: 0.78rem; color: #6B6B76;}
.gl-flag {border-left: 6px solid; padding: 0.45rem 0.8rem; margin: 0.2rem 0 0.5rem 0; border-radius: 3px;}
.gl-yellow {border-color: #F5C400; background: #FFF8D6;}
.gl-blue {border-color: #1C6DD0; background: #E6F0FB;}
.gl-red {border-color: #E10600; background: #FDE7E6;}
.gl-green {border-color: #1E9E57; background: #E7F6EE;}
.gl-model {color: #15151E;}
.gl-meta {color: #6B6B76; font-size: 0.85rem;}
:root {--gl-display: "Barlow Condensed", "Arial Narrow", sans-serif; --gl-answer: "Titillium Web", "Segoe UI", sans-serif;
  --gl-ui: "Barlow", "Segoe UI", sans-serif; --gl-mono: "Geist Mono", ui-monospace, Consolas, monospace;}
[data-testid="stApp"], [data-testid="stSidebar"], [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"],
[data-testid="stWidgetLabel"], [data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button,
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label, [data-testid="stSelectbox"] input,
[data-testid="stSelectboxVirtualDropdown"], [data-testid="stNumberInputField"], [data-testid="stChatInputTextArea"],
[data-testid="stTabs"] button, [data-testid="stExpander"] summary, [data-testid="stTooltipContent"],
.gl-flag, .gl-statbar, .gl-meta {font-family: var(--gl-ui);}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li, .gl-answer,
[class*="st-key-ans_"] p, [class*="st-key-ans_"] li, [class*="st-key-expl_"] p, [class*="st-key-expl_"] li,
[data-testid="stChatMessage"] .gl-flag {font-family: var(--gl-answer);}
[data-testid="stChatMessage"] [data-testid="stExpander"] p, [data-testid="stChatMessage"] [data-testid="stExpander"] li,
[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] p, [data-testid="stChatMessage"] [data-testid="stWidgetLabel"] p,
[data-testid="stChatMessage"] [data-testid="stButton"] p {font-family: var(--gl-ui);}
[data-testid="stHeading"] h1, [data-testid="stHeading"] h2, [data-testid="stHeading"] h3,
[data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2, [data-testid="stMarkdownContainer"] h3,
.gl-bignum {font-family: var(--gl-display); font-weight: 700; font-style: italic;}
.gl-bignum {font-size: 3rem; line-height: 1.1;}
[data-testid="stApp"] code, [data-testid="stApp"] pre, [data-testid="stTable"] table,
[data-testid="stMarkdownContainer"] table, .gl-model, .gl-pill, .gl-key {font-family: var(--gl-mono); font-weight: 400;}
.gl-model {font-weight: 500;}
[data-testid="stIconMaterial"], span[class*="material"] {font-family: "Material Symbols Rounded";}
[data-testid="stChatMessage"]:has(> [data-testid="stChatMessageAvatarUser"]) {background-color: #15151E; color: #FFFFFF;
  border-left: 4px solid #E10600; border-radius: 0; padding: 0.5rem 120px 1.1rem 1rem;
  clip-path: polygon(0 0, 100% 0, calc(100% - 18px) 100%, 0 100%);
  background-image: url("data:image/svg+xml,%3Csvg%20xmlns=%27http://www.w3.org/2000/svg%27%20width=%2770%27%20height=%2718%27%20viewBox=%270%200%2070%2018%27%3E%3Cg%20fill=%27%23E10600%27%20opacity=%270.9%27%3E%3Crect%20x=%271%27%20y=%276%27%20width=%274%27%20height=%276%27%20rx=%271%27/%3E%3Crect%20x=%279%27%20y=%273%27%20width=%274%27%20height=%2712%27%20rx=%271%27/%3E%3Crect%20x=%2717%27%20y=%270%27%20width=%274%27%20height=%2718%27%20rx=%271%27/%3E%3Crect%20x=%2725%27%20y=%274.5%27%20width=%274%27%20height=%279%27%20rx=%271%27/%3E%3Crect%20x=%2733%27%20y=%271.5%27%20width=%274%27%20height=%2715%27%20rx=%271%27/%3E%3Crect%20x=%2741%27%20y=%270%27%20width=%274%27%20height=%2718%27%20rx=%271%27/%3E%3Crect%20x=%2749%27%20y=%275.5%27%20width=%274%27%20height=%277%27%20rx=%271%27/%3E%3Crect%20x=%2757%27%20y=%272.5%27%20width=%274%27%20height=%2713%27%20rx=%271%27/%3E%3Crect%20x=%2765%27%20y=%276.5%27%20width=%274%27%20height=%275%27%20rx=%271%27/%3E%3C/g%3E%3C/svg%3E"); background-repeat: no-repeat;
  background-size: 70px 18px; background-position: right 34px center;}
[data-testid="stChatMessage"]:has(> [data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageAvatarUser"] {background-color: #2A2A36;}
[data-testid="stChatMessage"]:has(> [data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"]::before {content: "Team radio"; display: block;
  font-family: var(--gl-ui); font-weight: 500; font-size: 0.75rem; color: #9A9AA5; margin-bottom: 0.2rem;}
[data-testid="stChatMessage"]:has(> [data-testid="stChatMessageAvatarUser"]) .gl-answer {color: #FFFFFF; font-weight: 600; font-size: 1.15rem;}
[data-testid="stColumn"]:has(.gl-badge) {background: #FFFFFF; border: 1px solid #E4E4EA; padding: 1rem 1.1rem;
  clip-path: polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 0 100%);}
[data-testid="stColumn"]:has(.gl-badge-A) {border-left: 4px solid #E10600;}
[data-testid="stColumn"]:has(.gl-badge-B) {border-left: 4px solid #15151E;}
.gl-badge {display: inline-flex; align-items: center; justify-content: center; width: 24px; height: 24px; border-radius: 50%;
  margin-right: 0.5rem; vertical-align: middle; color: #FFFFFF; font-family: var(--gl-display); font-weight: 700; font-style: italic; font-size: 0.95rem; line-height: 1;}
.gl-badge-A {background: #E10600;}
.gl-badge-B {background: #15151E;}
[data-testid="stSidebar"] {position: relative; background-color: #15151E;
  background-image: repeating-linear-gradient(45deg, #1B1B25 0 1px, transparent 1px 4px), repeating-linear-gradient(-45deg, #1B1B25 0 1px, transparent 1px 4px);}
[data-testid="stSidebar"] [data-testid="stSidebarContent"], [data-testid="stSidebar"] [data-testid="stSidebarHeader"] {background: transparent;}
[data-testid="stSidebar"]::after {content: ""; position: absolute; top: 0; right: 0; bottom: 0; width: 8px; pointer-events: none;
  background: repeating-linear-gradient(to bottom, #E10600 0 14px, #FFFFFF 14px 28px);}
[data-testid="stSidebar"] [data-testid="stHeading"] h1, [data-testid="stSidebar"] [data-testid="stHeading"] h2,
[data-testid="stSidebar"] [data-testid="stHeading"] h3 {color: #FFFFFF;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p, [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p, [data-testid="stSidebar"] [data-testid="stRadio"] label,
[data-testid="stSidebar"] [data-testid="stRadio"] label p, [data-testid="stSidebar"] [data-testid="stCheckbox"] label {color: #E6E6EC;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"], [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color: #9A9AA5;}
[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {border-color: #9A9AA5;}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {background-color: #FFFFFF; color: #15151E; border: 1px solid #9A9AA5;}
[data-testid="stSidebar"] [data-testid="stButton"] button {background-color: #FFFFFF; color: #15151E; border: 1px solid #FFFFFF;}
[data-testid="stSidebar"] [data-testid="stButton"] button p {color: #15151E;}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover {border-color: #E10600; color: #E10600;}
[data-testid="stSidebar"] [data-testid="stButton"] button:hover p {color: #E10600;}
[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"] {color: #E6E6EC;}
</style>
"""




def inject_theme():
    st.markdown(CSS, unsafe_allow_html=True)
