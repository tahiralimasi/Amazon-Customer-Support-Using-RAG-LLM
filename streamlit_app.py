import os
import streamlit as st
from dotenv import load_dotenv
from mistralai import Mistral
from mistralai.models.sdkerror import SDKError

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(
    page_title="Amazon Customer Support Chatbot",
    page_icon="🤖",
    layout="wide"
)

# ---------------------------------------------------
# LOAD ENVIRONMENT VARIABLES
# ---------------------------------------------------
load_dotenv()

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------
st.markdown("""
<style>
.main{
    padding-top:1rem;
}

.stChatMessage{
    border-radius:10px;
}

h1{
    text-align:center;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------
st.title("🤖 Amazon Customer Support Chatbot")
st.markdown(
    "### Ask questions about Amazon orders, shipping, refunds, payments and more."
)

# ---------------------------------------------------
# LOAD VECTOR DATABASE
# ---------------------------------------------------
@st.cache_resource
def load_vectorstore():

    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        "vectorstore",
        embedding,
        allow_dangerous_deserialization=True
    )

    return db


db = load_vectorstore()

# ---------------------------------------------------
# MISTRAL CLIENT
# ---------------------------------------------------
client = Mistral(
    api_key=os.getenv("MISTRAL_API_KEY")
)

# ---------------------------------------------------
# SESSION STATE
# ---------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------
with st.sidebar:

    st.title("⚙️ Settings")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")

    st.info(
        """
### I can help with:

- 📦 Orders
- 🚚 Shipping & Delivery
- 🔄 Returns & Replacements
- 💰 Refunds
- 💳 Payments
- 👤 Account Issues
- ⭐ Prime Membership
"""
    )

# ---------------------------------------------------
# DISPLAY CHAT HISTORY
# ---------------------------------------------------
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------------------------------------------
# USER INPUT
# ---------------------------------------------------
query = st.chat_input("Type your question here...")

# ---------------------------------------------------
# PROCESS USER QUERY
# ---------------------------------------------------
if query:

    # ----------------------------
    # DISPLAY USER MESSAGE
    # ----------------------------
    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):
        st.markdown(query)

    query_lower = query.lower().strip()

    # ---------------------------------------------------
    # GREETING DETECTION
    # ---------------------------------------------------
    greetings = [
        "hi",
        "hello",
        "hey",
        "hii",
        "helo",
        "good morning",
        "good afternoon",
        "good evening"
    ]

    if query_lower in greetings:

        answer = """
👋 Hello! Welcome to Amazon Customer Support.

I'm here to help you with:

📦 Orders
🚚 Shipping & Delivery
🔄 Returns & Replacements
💰 Refunds
💳 Payments & Billing
👤 Account Issues
⭐ Prime Membership

How can I assist you today?
"""

        with st.chat_message("assistant"):
            st.markdown(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        st.stop()

    # ---------------------------------------------------
    # DOMAIN CHECK (NO API CALL)
    # ---------------------------------------------------
    AMAZON_KEYWORDS = [

        "amazon",

        "order",
        "orders",

        "refund",
        "refunds",

        "return",
        "returns",

        "replace",
        "replacement",

        "shipping",
        "shipment",

        "delivery",

        "payment",
        "payments",

        "billing",

        "invoice",

        "cancel",
        "cancellation",

        "account",
        "login",

        "gift",
        "gift card",

        "prime",

        "track",
        "tracking"
    ]

    is_domain = any(
        keyword in query_lower
        for keyword in AMAZON_KEYWORDS
    )

    # ---------------------------------------------------
    # OUT OF DOMAIN
    # ---------------------------------------------------
    if not is_domain:

        answer = """
I'm sorry, but I can only assist with Amazon Customer Support related queries.

I can help you with:

• Order Status
• Returns & Replacements
• Refunds
• Shipping & Delivery
• Payments & Billing
• Prime Membership
• Account & Login Issues
• Gift Cards
• Order Cancellation

Please ask an Amazon Customer Support related question.
"""

        with st.chat_message("assistant"):
            st.markdown(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

        st.stop()

    # ---------------------------------------------------
    # FAISS SEARCH
    # ---------------------------------------------------
    results = db.similarity_search_with_score(
        query,
        k=3
    )

    use_rag = False
    context = ""
    source = ""

    THRESHOLD = 1.0

    if results:

        best_doc, score = results[0]

        print("Similarity Score:", score)

        if score < THRESHOLD:

            use_rag = True

            context = "\n\n".join(
                doc.page_content
                for doc, score in results
            )
    # ---------------------------------------------------
    # PROMPT
    # ---------------------------------------------------
    if use_rag:

        prompt = f"""
You are a professional Amazon Customer Support Assistant.

Answer ONLY from the provided context.

Rules:
- Use only the context.
- Do not make up information.
- If the answer is not present, say you don't have enough information.
- Keep the answer short, clear and helpful.

Context:
{context}

Question:
{query}
"""

    else:

        prompt = f"""
You are an Amazon Assistant.

Your task is to answer ONLY information related to Amazon.

Rules:

1. If the user's question contains the word "Amazon", answer ONLY the Amazon-related part.

2. Ignore every other topic, person, place, company, technology, or question in the same sentence.

3. Never explain or compare the non-Amazon topic.

4. If the question does NOT contain the word "Amazon", reply exactly:

Sorry, I can only answer Amazon-related questions.

Examples:

User: Amazon and Machine Learning
Assistant: [Answer only about Amazon.]

User: Amazon and Taj Mahal
Assistant: [Answer only about Amazon.]

User: Amazon vs Flipkart
Assistant: [Answer only about Amazon.]

User: Tell me about Amazon and Python
Assistant: [Answer only about Amazon.]

User: What is Taj Mahal?
Assistant: Sorry, I can only answer Amazon-related questions.

User: What is Flipkart?
Assistant: Sorry, I can only answer Amazon-related questions.

Question:
{query}
"""

    # ---------------------------------------------------
    # GENERATE RESPONSE
    # ---------------------------------------------------
    with st.spinner("Thinking..."):

        try:

            response = client.chat.complete(
                model="mistral-small-latest",
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            answer = response.choices[0].message.content

        except SDKError:

            answer = """
⚠️ Sorry, the AI service is currently busy.

Please wait a few moments and try again.
"""

        except Exception as e:

            answer = f"""
⚠️ Unexpected Error

{str(e)}
"""

    # ---------------------------------------------------
    # DISPLAY RESPONSE
    # ---------------------------------------------------
    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )