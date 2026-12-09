"""Web-attack detection application for ISOM5160 Homework 3.

Loads a fine-tuned DistilBERT model from the Hugging Face Hub on CPU and
classifies HTTP requests, query strings, URL paths, or log entries into
human-readable verdicts with percentage confidence scores.
"""

import os
from typing import Any

import streamlit as st
from transformers import Pipeline, pipeline

# Module-level constants
STUDENT_ID: str = "21412672"
MODEL_HUB_ID: str = "pagesb/isom5160-hw3-web-attack-detector"

PATCH_VERSION: str = "Patch v1.0"
MAX_CHAR_INPUT: int = 4_000
MAX_TOKEN_LENGTH: int = 128

# Dictionary mapping model labels to non-technical user verdicts
LABEL_VERDICTS: dict[str, dict[str, str]] = {
    "PAYLOAD": {
        "headline": "Malicious Web-Attack Payload Detected",
        "advice": "Flag or block this request and route for security inspection.",
        "status": "danger",
    },
    "LABEL_1": {
        "headline": "Malicious Web-Attack Payload Detected",
        "advice": "Flag or block this request and route for security inspection.",
        "status": "danger",
    },
    "BENIGN": {
        "headline": "Benign Request / Normal Log Traffic",
        "advice": "Safe to allow normal request processing.",
        "status": "safe",
    },
    "LABEL_0": {
        "headline": "Benign Request / Normal Log Traffic",
        "advice": "Safe to allow normal request processing.",
        "status": "safe",
    },
}

EXAMPLE_REQUESTS: dict[str, str] = {
    "Type or paste custom input": "",
    "Example 1 — Benign HTTP GET request": (
        "GET /courses/isom5160?semester=fall2026 HTTP/1.1\n"
        "Host: portal.ust.hk\n"
        "Accept-Language: en-US,en;q=0.9"
    ),
    "Example 2 — SQL Injection attack payload": (
        "GET /login.php?username=admin'%20OR%201=1--&password=abc HTTP/1.1\n"
        "Host: shop.example.com"
    ),
    "Example 3 — Cross-Site Scripting (XSS) payload": (
        "GET /search?q=<script>alert(document.cookie)</script> HTTP/1.1\n"
        "Host: forum.example.com"
    ),
}


def resolve_hf_token() -> str | None:
    """Read optional HF_TOKEN strictly from Streamlit secrets or environment.

    Returns:
        Token string if configured, otherwise None.
    """
    try:
        if "HF_TOKEN" in st.secrets:
            secret_val = str(st.secrets["HF_TOKEN"]).strip()
            if secret_val:
                return secret_val
    except Exception:
        pass

    env_val = os.environ.get("HF_TOKEN", "").strip()
    return env_val or None


@st.cache_resource(show_spinner="Loading fine-tuned model from Hugging Face Hub...")
def load_attack_pipeline(hub_id: str) -> Pipeline:
    """Initialise CPU text-classification pipeline with required cloud settings.

    Args:
        hub_id: Exact Hugging Face Hub repository identifier.

    Returns:
        Loaded Hugging Face Pipeline running on CPU.
    """
    return pipeline(
        task="text-classification",
        model=hub_id,
        device="cpu",
        token=resolve_hf_token(),
        model_kwargs={"low_cpu_mem_usage": False},
    )


def clean_and_bound_text(raw_text: str) -> tuple[str, bool]:
    """Strip whitespace and cap overly long input strings without crashing.

    Args:
        raw_text: User-entered string from the Streamlit text area.

    Returns:
        Tuple of (bounded_text, was_truncated).
    """
    stripped = raw_text.strip()
    if len(stripped) > MAX_CHAR_INPUT:
        return stripped[:MAX_CHAR_INPUT], True
    return stripped, False


def classify_text(clf: Pipeline, bounded_text: str) -> dict[str, Any]:
    """Run inference and convert output into a human-readable dictionary.

    Args:
        clf: Loaded Hugging Face text-classification pipeline.
        bounded_text: Non-empty, length-bounded HTTP request or log string.

    Returns:
        Dictionary containing readable headline, advice, status, and confidence %.
    """
    output = clf(
        bounded_text,
        truncation=True,
        max_length=MAX_TOKEN_LENGTH,
    )[0]
    raw_label = str(output["label"]).upper()
    confidence_pct = float(output["score"]) * 100.0

    mapped = LABEL_VERDICTS.get(
        raw_label,
        {
            "headline": f"Predicted Class: {raw_label}",
            "advice": "Review this request manually.",
            "status": "neutral",
        },
    )
    return {
        "label": raw_label,
        "headline": mapped["headline"],
        "advice": mapped["advice"],
        "status": mapped["status"],
        "confidence_pct": confidence_pct,
    }


def display_prediction(verdict: dict[str, Any], analyzed_text: str) -> None:
    """Render readable verdict, confidence percentage, and truncated snippet.

    Args:
        verdict: Dictionary returned by classify_text().
        analyzed_text: Sanitized string inspected by the classifier.
    """
    st.subheader("Classification Result")
    pct_text = f"{verdict['confidence_pct']:.2f}%"

    if verdict["status"] == "danger":
        st.error(f"**Prediction:** {verdict['headline']}  \n**Confidence:** {pct_text}")
    elif verdict["status"] == "safe":
        st.success(f"**Prediction:** {verdict['headline']}  \n**Confidence:** {pct_text}")
    else:
        st.info(f"**Prediction:** {verdict['headline']}  \n**Confidence:** {pct_text}")

    st.write(f"**Suggested Action:** {verdict['advice']}")
    snippet = analyzed_text if len(analyzed_text) <= 180 else f"{analyzed_text[:180]}..."
    st.caption(f"Inspected input ({len(analyzed_text)} chars): `{snippet}`")


def main() -> None:
    """Entry point that prints patch version and renders the Streamlit UI."""
    print(f"=== ISOM5160 Web-Attack Detection App | {PATCH_VERSION} ===")

    st.set_page_config(page_title="Web-Attack Detector", layout="centered")
    st.title("Web-Attack Request & Log Detector")
    st.markdown(f"**Student ID:** `{STUDENT_ID}` | **Build:** `{PATCH_VERSION}`")
    st.info(
        "Note: This application is a teaching prototype, not a production security control."
    )
    st.caption(f"Model Repository: `{MODEL_HUB_ID}`")

    try:
        classifier = load_attack_pipeline(MODEL_HUB_ID)
    except Exception as exc:
        st.error(
            "Could not load the fine-tuned model from Hugging Face Hub. "
            "Check that the repository is public or HF_TOKEN is set in Streamlit secrets."
        )
        st.caption(f"Error type: {type(exc).__name__}")
        return

    chosen_example = st.selectbox(
        "Choose a sample HTTP request or enter your own:",
        options=list(EXAMPLE_REQUESTS.keys()),
    )

    raw_input = st.text_area(
        "Paste an HTTP request line, URL query string, header, or server log entry:",
        value=EXAMPLE_REQUESTS[chosen_example],
        height=150,
        placeholder="GET /index.html HTTP/1.1 ...",
    )

    if st.button("Classify Request", type="primary"):
        clean_text, truncated = clean_and_bound_text(raw_input)
        if not clean_text:
            st.warning("Input is empty. Please paste an HTTP request or log entry first.")
            return

        if truncated:
            st.info(
                f"Long input detected: truncated safely to the first "
                f"{MAX_CHAR_INPUT:,} characters before classification."
            )

        try:
            verdict = classify_text(classifier, clean_text)
            display_prediction(verdict, clean_text)
        except Exception as exc:
            st.error(f"Classification failed gracefully ({type(exc).__name__}).")


if __name__ == "__main__":
    main()

