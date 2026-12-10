"""Gridlytics theme: all CSS in one place, injected once per run by inject_theme() (called at the top of app.py main()).

Design piece 1 = fonts only. Barlow Condensed 700 italic (title, headings, big numbers), Titillium Web 400/600/700 (question and
answer text), Barlow 400/500/600 (other UI text), Geist Mono 400/500 (code, tables, model ids, pills), loaded with one Google Fonts
@import (display=swap) and every family has a fallback stack, so the app still works offline. st.dataframe tables are drawn on a
canvas that takes its font from Streamlit's theme settings, not CSS, so they keep their font."""
import streamlit as st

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
/* ---- fonts (design piece 1): font-family / font-weight / font-style only; sizes, colours and layout are set above ---- */
:root {--gl-display: "Barlow Condensed", "Arial Narrow", sans-serif; --gl-answer: "Titillium Web", "Segoe UI", sans-serif;
  --gl-ui: "Barlow", "Segoe UI", sans-serif; --gl-mono: "Geist Mono", ui-monospace, Consolas, monospace;}
/* 1. Barlow: all other UI text (named elements only, never * or bare span, so icon spans keep their icon font) */
[data-testid="stApp"], [data-testid="stSidebar"], [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"],
[data-testid="stWidgetLabel"], [data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button,
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label, [data-testid="stSelectbox"] input,
[data-testid="stSelectboxVirtualDropdown"], [data-testid="stNumberInputField"], [data-testid="stChatInputTextArea"],
[data-testid="stTabs"] button, [data-testid="stExpander"] summary, [data-testid="stTooltipContent"],
.gl-flag, .gl-statbar, .gl-meta {font-family: var(--gl-ui);}
/* 2. Titillium Web: the question and the assistant's answer text */
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li, .gl-answer,
[class*="st-key-ans_"] p, [class*="st-key-ans_"] li, [class*="st-key-expl_"] p, [class*="st-key-expl_"] li,
[data-testid="stChatMessage"] .gl-flag {font-family: var(--gl-answer);}
/* 3. back to Barlow for UI text that sits inside a chat message (trace, captions, option buttons) */
[data-testid="stChatMessage"] [data-testid="stExpander"] p, [data-testid="stChatMessage"] [data-testid="stExpander"] li,
[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] p, [data-testid="stChatMessage"] [data-testid="stWidgetLabel"] p,
[data-testid="stChatMessage"] [data-testid="stButton"] p {font-family: var(--gl-ui);}
/* 4. Barlow Condensed 700 italic: title, headings, big numbers */
[data-testid="stHeading"] h1, [data-testid="stHeading"] h2, [data-testid="stHeading"] h3,
[data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2, [data-testid="stMarkdownContainer"] h3,
.gl-bignum {font-family: var(--gl-display); font-weight: 700; font-style: italic;}
.gl-bignum {font-size: 3rem; line-height: 1.1;}
/* 5. Geist Mono: code, real HTML tables, model ids, pills */
[data-testid="stApp"] code, [data-testid="stApp"] pre, [data-testid="stTable"] table,
[data-testid="stMarkdownContainer"] table, .gl-model, .gl-pill, .gl-key {font-family: var(--gl-mono); font-weight: 400;}
.gl-model {font-weight: 500;}
/* icons keep their icon font */
[data-testid="stIconMaterial"], span[class*="material"] {font-family: "Material Symbols Rounded";}
</style>
"""


def inject_theme():
    st.markdown(CSS, unsafe_allow_html=True)
