
import streamlit as st

from main import initialize_pipeline, process_question


# Page configuration
st.set_page_config(
    page_title="FinDoc AI",
    page_icon="📊",
    layout="wide"
)


# Initialize conversation state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# Initialize RAG pipeline only once
@st.cache_resource
def load_pipeline():
    return initialize_pipeline()


try:
    with st.spinner("Initializing FinDoc AI..."):
        pipeline = load_pipeline()

except Exception as e:
    st.error(f"FinDoc AI initialization failed: {e}")
    st.stop()


# Application title
st.title("📊 FinDoc AI")
st.subheader("Financial Document Assistant")

st.write(
    "Ask questions about Microsoft's 2025 annual report."
)
st.divider()

# Sidebar
with st.sidebar:

    st.title("📊 FinDoc AI")

    st.markdown("---")

    st.subheader("About")

    st.write(
        "FinDoc AI is a financial document assistant "
        "that uses Retrieval-Augmented Generation (RAG) "
        "to answer questions from financial reports."
    )

    st.markdown("---")

    st.subheader("Knowledge Base")

    st.write("**Document:**")
    st.write("Microsoft Annual Report 2025")

    st.write("**Capabilities:**")

    st.markdown(
        """
        - Hybrid Search
        - Cross-Encoder Reranking
        - Query Rewriting
        - Conversational Context
        - Source Attribution
        """
    )

    st.markdown("---")

    if st.button("🗑️ Clear Conversation", use_container_width=True):

        st.session_state.messages = []
        st.session_state.chat_history = []

        st.rerun()


# Suggested questions
selected_question = None

if not st.session_state.messages:

    st.markdown("### Try asking")

    suggestions = [
        "What was Microsoft's total revenue in 2025?",
        "What was Microsoft's net income in 2025?",
        "What was Microsoft's R&D expenditure in 2025?",
        "How much long-term debt did Microsoft have in 2025?"
    ]

    for question in suggestions:

        if st.button(question, use_container_width=True):
            selected_question = question


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Display previously stored sources
        if message.get("sources"):

            with st.expander("View Sources"):

                for source in message["sources"]:

                    st.markdown(
                        f"- **{source['source']}** "
                        f"| Page {source['page']}"
                    )


# Chat input
chat_input_query = st.chat_input(
    "Ask a question about Microsoft's 2025 annual report"
)

st.caption(
    "FinDoc AI answers questions using the Microsoft 2025 Annual Report. "
    "Responses may require verification against the original document."
)
# Use suggested question or manually entered question
user_query = selected_question or chat_input_query


if user_query:

    # Display user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_query
        }
    )

    with st.chat_message("user"):
        st.markdown(user_query)


    # Process question using RAG pipeline
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching financial documents and generating answer..."
        ):

            try:

                result = process_question(
                    user_query,
                    st.session_state.chat_history,
                    pipeline
                )

                sources = []


                # Handle irrelevant questions
                if result["status"] == "irrelevant":

                    assistant_response = (
                        "This question is outside the scope "
                        "of the available document."
                    )


                # Handle empty retrieval
                elif result["status"] == "no_results":

                    assistant_response = (
                        "I couldn't find relevant information "
                        "in the available document."
                    )


                # Handle successful answers
                else:

                    assistant_response = result["answer"]

                    sources = result["sources"]

                    # Update conversational history
                    st.session_state.chat_history.append(
                        (user_query, result["answer"])
                    )

                    st.session_state.chat_history = (
                        st.session_state.chat_history[-5:]
                    )


                # Display answer first
                st.markdown(assistant_response)


                # Display expandable sources
                if sources:

                    with st.expander("View Sources"):

                        for source in sources:

                            st.markdown(
                                f"- **{source['source']}** "
                                f"| Page {source['page']}"
                            )


            except Exception as e:

                assistant_response = (
                    f"Sorry, something went wrong: {e}"
                )

                sources = []

                st.error(assistant_response)


    # Save assistant response and sources
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": assistant_response,
            "sources": sources
        }
    )
    st.rerun()


st.markdown("---")

st.caption(
    "FinDoc AI | Built with Python, Streamlit, LangChain, "
    "ChromaDB, Hugging Face and Google Gemini"
)
