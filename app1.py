"""
Fix for pydantic ValidationError in ConversationChain:

Error seen:
  Got unexpected prompt input variables. The prompt expects ['history', 'input', 'system_prompt'], but got ['history'] as inputs from memory, and input as the normal input key.

Root cause:
  ConversationChain validates at init-time that all prompt variables are satisfied by
  (a) memory variables (usually 'history'), plus (b) the chain's input_key ('input'),
  plus any **partial variables** baked into the prompt. Passing `system_prompt` only at
  predict-time fails this init check.

Fix:
  1) Bake the `system_prompt` into the prompt via `.partial(system_prompt=...)` at chain build.
  2) Stop passing `system_prompt` to `.predict(...)` calls. The prompt only needs ['history','input'].
  3) Rebuild the chain if the persona/system prompt changes (so partial is refreshed).

Drop-in patch for your Pro Demo file.
"""

import os
import json
from typing import List, Dict

import streamlit as st
from streamlit_chat import message
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain.chains import ConversationChain
from langchain.memory import (
    ConversationBufferMemory,
    ConversationSummaryMemory,
    ConversationBufferWindowMemory,
)
from langchain.prompts import PromptTemplate
from langchain.callbacks.base import BaseCallbackHandler

class StreamHandler(BaseCallbackHandler):
    def __init__(self, container):
        self.container = container
        self.text = ""
        self.placeholder = container.empty()
    def on_llm_new_token(self, token: str, **kwargs):
        self.text += token
        self.placeholder.markdown(self.text)

load_dotenv()

st.set_page_config(page_title="ChatGPT Clone – Pro Demo (Patched)", page_icon="🛠️", layout="wide")
st.markdown("<h1 style='text-align:center'>How can I assist you?</h1>", unsafe_allow_html=True)

# ----------------------------
# Session state
# ----------------------------
if "messages" not in st.session_state:
    st.session_state.messages: List[Dict[str,str]] = []
if "conversation" not in st.session_state:
    st.session_state.conversation = None
if "api_key" not in st.session_state:
    st.session_state.api_key = os.getenv("OPENAI_API_KEY", "")
if "file_context" not in st.session_state:
    st.session_state.file_context = ""
if "_current_system_prompt" not in st.session_state:
    st.session_state._current_system_prompt = None

# ----------------------------
# Sidebar controls
# ----------------------------
st.sidebar.title("⚙️ Controls")
st.session_state.api_key = st.sidebar.text_input("OpenAI API Key", value=st.session_state.api_key, type="password")

MODEL_CHOICES = ["gpt-4o", "gpt-4o-mini"]
model_name = st.sidebar.selectbox("Model", MODEL_CHOICES, index=0)

temperature = st.sidebar.slider("Creativity (temperature)", 0.0, 1.5, 0.7, 0.1)
max_tokens = st.sidebar.slider("Max tokens (approx)", 256, 4096, 1024, 128)
streaming = st.sidebar.toggle("Stream tokens", value=True)

MEMORY_CHOICES = ["Buffer", "Summary", "Windowed"]
memory_mode = st.sidebar.selectbox("Memory mode", MEMORY_CHOICES, index=1)
window_k = st.sidebar.slider("Window size (for Windowed)", 1, 20, 6)

# Personas
PERSONA_PRESETS = {
    "Default Assistant": "You are a helpful, concise assistant.",
    "Product Marketer": "You are an expert product marketer. Use persuasive, benefit-led language and clear CTAs.",
    "Software Architect": "You are a veteran software architect. Favor clear RFC-style reasoning, trade-offs, and migration steps.",
    "Prompt Engineer": "You are an elite prompt engineer. Produce role+task+quality constraints, evaluation rubrics, and test prompts.",
    "SEO Strategist": "Provide keyword clusters, internal linking, schema suggestions, and snippet-friendly copy.",
    "Sales SDR": "Write concise outreach with personalization hooks, objection handling, and clear next steps.",
}
persona_name = st.sidebar.selectbox("Persona", list(PERSONA_PRESETS.keys()), index=0)
system_prompt = st.sidebar.text_area("System prompt (editable)", value=PERSONA_PRESETS[persona_name], height=140)

# ----------------------------
# Build chain (PATCHED)
# ----------------------------

def build_chain(api_key: str, system_prompt_value: str) -> ConversationChain:
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    llm = ChatOpenAI(model=model_name, temperature=temperature, max_tokens=max_tokens, streaming=streaming)

    if memory_mode == "Buffer":
        memory = ConversationBufferMemory(return_messages=True)
    elif memory_mode == "Windowed":
        memory = ConversationBufferWindowMemory(k=window_k, return_messages=True)
    else:
        memory = ConversationSummaryMemory(llm=llm, return_messages=True)

    # IMPORTANT: Make system_prompt a **partial** so the prompt only requires ['history','input']
    template = (
        "System: {system_prompt}\n"
        "{history}\n"
        "User: {input}\n"
        "Assistant:"
    )
    base_prompt = PromptTemplate(input_variables=["history", "input", "system_prompt"], template=template)
    prompt = base_prompt.partial(system_prompt=system_prompt_value)

    return ConversationChain(llm=llm, memory=memory, prompt=prompt, verbose=False)

# (Re)initialize chain if first run or system prompt changed
if st.session_state.conversation is None or st.session_state._current_system_prompt != system_prompt:
    st.session_state.conversation = build_chain(st.session_state.api_key, system_prompt)
    st.session_state._current_system_prompt = system_prompt

# ----------------------------
# Chat UI
# ----------------------------
response_container = st.container()
input_container = st.container()

with response_container:
    for i, m in enumerate(st.session_state.messages):
        message(m["content"], is_user=(m["role"] == "user"), key=f"m_{i}")

with input_container:
    with st.form(key="chat_form", clear_on_submit=True):
        user_text = st.text_area("Your message:", height=120, key="input_text")
        submitted = st.form_submit_button("Send")

    if submitted and user_text.strip():
        # Attach optional file context
        prepend = f"\n\n[Attached context]\n{st.session_state.file_context}\n\n" if st.session_state.file_context else ""
        final_input = user_text + prepend

        st.session_state.messages.append({"role": "user", "content": user_text})

        if streaming:
            stream_spot = st.empty()
            handler = StreamHandler(stream_spot)
            # swap in a streaming LLM but KEEP the same prompt (already partialed)
            llm_stream = ChatOpenAI(model=model_name, temperature=temperature, max_tokens=max_tokens, streaming=True, callbacks=[handler])
            st.session_state.conversation.llm = llm_stream
            reply = st.session_state.conversation.predict(input=final_input)  # <-- no system_prompt passed here
            assistant_text = handler.text or reply
        else:
            reply = st.session_state.conversation.predict(input=final_input)  # <-- no system_prompt passed here
            assistant_text = reply

        st.session_state.messages.append({"role": "assistant", "content": assistant_text})
        with response_container:
            message(user_text, is_user=True)
            message(assistant_text, is_user=False)
