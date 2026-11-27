import json
import os
from html import escape

import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


def get_api_url() -> str:
    environment_url = os.getenv("BACKEND_URL") or os.getenv("API_URL")
    if environment_url:
        return environment_url.rstrip("/")

    try:
        secrets_url = st.secrets.get("BACKEND_URL") or st.secrets.get("API_URL")
    except StreamlitSecretNotFoundError:
        secrets_url = None

    return (secrets_url or "http://localhost:8000").rstrip("/")


API_URL = get_api_url()


def api_post(path: str, *, headers: dict[str, str] | None = None, **kwargs):
    response = requests.post(f"{API_URL}{path}", headers=headers, timeout=300, **kwargs)
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"API error ({response.status_code}): {detail}")
    return response.json()


def render_authentication() -> None:
    st.title("ProofSense")
    st.caption("Verify claims against evidence in your documents.")
    mode = st.radio("Account", ["Log in", "Create account"], horizontal=True)
    with st.form("authentication"):
        username = st.text_input("Username", max_chars=64)
        password = st.text_input("Password", type="password", max_chars=256)
        submitted = st.form_submit_button(mode)

    if submitted:
        path = "/login" if mode == "Log in" else "/register"
        try:
            result = api_post(path, json={"username": username, "password": password})
            st.session_state.token = result["access_token"]
            st.session_state.username = result["username"]
            st.session_state.verification_result = None
            st.session_state.verification_history = []
            st.session_state.chat_history = []
            st.session_state.followup_transcript = []
            st.rerun()
        except (requests.RequestException, RuntimeError, KeyError) as exc:
            st.error(str(exc))


def render_chat() -> None:
    if st.session_state.get("clear_followup_question"):
        st.session_state.followup_question = ""
        del st.session_state["clear_followup_question"]

    headers = {"Authorization": f"Bearer {st.session_state.token}"}

    with st.sidebar:
        st.subheader(f"Signed in as {st.session_state.username}")
        if st.button("Logout"):
            st.session_state.clear()
            st.rerun()

        st.divider()
        st.subheader("Your evidence documents")
        uploads = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt", "docx", "csv"],
            accept_multiple_files=True,
        )
        if st.button("Index selected documents", disabled=not uploads):
            for upload in uploads or []:
                try:
                    with st.spinner(f"Indexing {upload.name}..."):
                        result = api_post(
                            "/ingest",
                            headers=headers,
                            files={
                                "file": (
                                    upload.name,
                                    upload.getvalue(),
                                    upload.type or "application/octet-stream",
                                )
                            },
                        )
                    st.success(
                        f"{result['filename']}: indexed {result['chunks']} text chunks."
                    )
                except (requests.RequestException, RuntimeError, KeyError) as exc:
                    st.error(f"{upload.name}: {exc}")

    st.title("ProofSense")
    st.caption("Evidence-based claim verification")
    claim_column, result_column = st.columns([1, 1.15], gap="large")

    with claim_column:
        st.subheader("Check a claim")
        claim = st.text_area(
            "Enter a claim to verify",
            height=180,
            placeholder="Write one clear, factual claim...",
        )
        if st.button("Verify Claim", type="primary", disabled=not claim.strip()):
            st.session_state.verification_result = None
            try:
                with st.status("Verifying claim...", expanded=True) as status:
                    status.write("Sending the claim for evidence-based verification.")
                    result = api_post(
                        "/verify",
                        headers=headers,
                        json={"claim": claim.strip()},
                    )
                    if not isinstance(result, dict):
                        raise RuntimeError(
                            "The verification service returned an invalid response."
                        )
                    verification_status = result.get("status")
                    if not isinstance(verification_status, str) or (
                        verification_status
                        not in {"Supported", "Contradicted", "Not Enough Info"}
                    ):
                        raise RuntimeError(
                            "The verification service returned an unknown verdict."
                        )
                    if not isinstance(result.get("reasoning"), str):
                        raise RuntimeError(
                            "The verification service did not return reasoning."
                        )
                    if not isinstance(result.get("quotes"), list) or not all(
                        isinstance(quote, str) for quote in result["quotes"]
                    ):
                        raise RuntimeError(
                            "The verification service returned invalid evidence quotes."
                        )
                    status.update(
                        label="Verification complete",
                        state="complete",
                        expanded=False,
                    )

                st.session_state.verification_result = result
                history = list(
                    st.session_state.get("verification_history", [])
                )
                history.append(
                    {
                        "claim": claim.strip(),
                        "status": verification_status,
                        "reasoning": result["reasoning"],
                        "quotes": result["quotes"],
                        "sources": result.get("sources", []),
                    }
                )
                st.session_state.verification_history = history[-3:]
                chat_history = list(st.session_state.get("chat_history", []))
                chat_history.extend(
                    [
                        {
                            "role": "user",
                            "content": f"Verify this claim: {claim.strip()}",
                        },
                        {
                            "role": "assistant",
                            "content": (
                                "Verification result and retrieved evidence:\n"
                                + json.dumps(
                                    {
                                        "status": verification_status,
                                        "reasoning": result["reasoning"],
                                        "quotes": result["quotes"],
                                        "sources": result.get("sources", []),
                                    },
                                    ensure_ascii=False,
                                )
                            ),
                        },
                    ]
                )
                st.session_state.chat_history = chat_history[-20:]
            except (requests.RequestException, RuntimeError, KeyError) as exc:
                st.error(str(exc))

    with result_column:
        st.subheader("Latest result")
        verification_result = st.session_state.get("verification_result")
        if verification_result is None:
            st.info("Your latest verification will appear here.")
        else:
            render_verification_result(verification_result)

        chat_history = st.session_state.get("chat_history", [])
        if chat_history:
            st.divider()
            st.markdown("#### Ask a follow-up")
            followup_question = st.text_input(
                "Question about the evidence",
                key="followup_question",
                placeholder="Ask how the evidence supports the verdict...",
            )
            if st.button(
                "Send Follow-up",
                disabled=not followup_question.strip(),
                key="send_followup",
            ):
                try:
                    with st.status("Answering from the evidence...", expanded=True) as status:
                        response = api_post(
                            "/followup",
                            headers=headers,
                            json={
                                "question": followup_question.strip(),
                                "chat_history": chat_history,
                            },
                        )
                        if not isinstance(response, dict) or not isinstance(
                            response.get("answer"), str
                        ):
                            raise RuntimeError(
                                "The follow-up service returned an invalid response."
                            )
                        answer = response["answer"]
                        status.update(
                            label="Follow-up answered",
                            state="complete",
                            expanded=False,
                        )

                    updated_history = list(chat_history)
                    updated_history.extend(
                        [
                            {
                                "role": "user",
                                "content": followup_question.strip(),
                            },
                            {"role": "assistant", "content": answer},
                        ]
                    )
                    st.session_state.chat_history = updated_history[-20:]
                    transcript = list(
                        st.session_state.get("followup_transcript", [])
                    )
                    transcript.append(
                        {"question": followup_question.strip(), "answer": answer}
                    )
                    st.session_state.followup_transcript = transcript[-10:]
                    st.session_state.clear_followup_question = True
                except (requests.RequestException, RuntimeError, KeyError) as exc:
                    st.error(str(exc))

            for turn in reversed(
                st.session_state.get("followup_transcript", [])
            ):
                with st.container(border=True):
                    st.markdown(f"**You asked:** {turn['question']}")
                    st.write(turn["answer"])

    st.divider()
    st.subheader("Recent checks")
    history = st.session_state.get("verification_history", [])
    if not history:
        st.caption("Your last three verified claims will appear here.")
    else:
        for item in reversed(history):
            with st.container(border=True):
                claim_column, verdict_column = st.columns([4, 1])
                claim_column.write(item["claim"])
                verdict_column.caption(item["status"])


def render_verification_result(result: object) -> None:
    if not isinstance(result, dict):
        st.error("The verification service returned an invalid response.")
        return

    status = result.get("status")
    verdict_styles = {
        "Supported": ("#dcfce7", "#166534", "✓"),
        "Contradicted": ("#fee2e2", "#991b1b", "×"),
        "Not Enough Info": ("#ffedd5", "#9a3412", "?"),
    }
    style = verdict_styles.get(status) if isinstance(status, str) else None
    if style is None:
        st.error(f"Unexpected verification status: {status}")
        return
    background, foreground, icon = style
    st.markdown(
        f"""
        <div style="background:{background}; color:{foreground};
                    border-left:6px solid {foreground}; border-radius:10px;
                    padding:1rem 1.25rem; margin-bottom:1rem;">
          <div style="font-size:.8rem; font-weight:600; text-transform:uppercase;">
            Verdict
          </div>
          <div style="font-size:1.75rem; font-weight:700;">
            {icon} {escape(status)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    reasoning = result.get("reasoning")
    if isinstance(reasoning, str):
        with st.container(border=True):
            st.markdown("#### Reasoning")
            st.write(reasoning)
    else:
        st.error("The verification response did not include reasoning.")

    quotes = result.get("quotes")
    with st.expander("View Evidence"):
        if isinstance(quotes, list) and all(isinstance(quote, str) for quote in quotes):
            if quotes:
                for quote in quotes:
                    with st.container(border=True):
                        st.text(quote)
            else:
                st.info("No exact evidence quotes were returned.")
        else:
            st.error("The verification response contained invalid evidence quotes.")

        sources = result.get("sources", [])
        if isinstance(sources, list) and sources:
            st.markdown("**Sources**")
            for source in sources:
                if isinstance(source, dict):
                    name = source.get("source", "Unknown")
                    page = source.get("page")
                    citation = f"{name} (Page {page})" if page is not None else str(name)
                    st.caption(citation)


st.set_page_config(page_title="ProofSense", page_icon="🔎", layout="wide")

if not st.session_state.get("token"):
    render_authentication()
else:
    render_chat()
