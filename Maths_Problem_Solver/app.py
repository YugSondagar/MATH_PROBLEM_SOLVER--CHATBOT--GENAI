import streamlit as st
from langchain_groq import ChatGroq
from langchain.chains.llm_math.base import LLMMathChain,LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents.agent_types import AgentType
from langchain.agents import Tool,initialize_agent
from dotenv import load_dotenv
from langchain.callbacks import StreamlitCallbackHandler


st.set_page_config(page_title="Text to MAth Problem Solver")
st.title("Text to Math Problem Solver using Google Gemma 2")

groq_api_key = st.sidebar.text_input(label="Groq API Key",type="password")

if not groq_api_key:
    st.info("Please add your Groq API Key to Continue")
    st.stop()

llm = ChatGroq(model='gemma-2-9b-it',groq_api_key=groq_api_key)

wikipedia_wrapper = WikipediaAPIWrapper()
wikipedia_tool = Tool(
    name="wikipedia",
    func = wikipedia_wrapper.run,
    description="A tool for searching the Internet to find the various information on the topics mentioned"
) 

math_chain = LLMMathChain.from_llm(llm=llm)
calculator = Tool(
    name="Calculator",
    func = math_chain.run,
    description="A tool for answering math related questions. Only input mathematical expression needs to be provided"
)

prompt = """
You are a agent for solving users mathematical questions.Logically arrive at the solutions and provide detail explaination and display it point wise for the question below
Question: {question}
Answer: 

"""
prompt_template = PromptTemplate(
    input_variables=['question'],
    template=prompt
)

##Combine all the tools into chain
chain = LLMChain(llm=llm,prompt=prompt_template)

reasoning_tool = Tool(
    name="Reasoning",
    func=chain.run,
    description="A tool for answering logic-based and reasoning questions. "
)

##Initialize the agents
assistant_agent = initialize_agent(
    tools = [wikipedia_tool,calculator,reasoning_tool],
    llm = llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    handle_parsing_errors=True
) 

if "messages" not in st.session_state:
    st.session_state['messages'] = [
        {'role':"assistant","Content":"Hi,I'm a Math chatbot who can answer all your maths problem."}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg['role']).write(msg['content'])


question = st.text_area("Enter your question: ","Sarah bought 3 packs of pencils. Each pack has 12 pencils. She gave 5 pencils to her friend. How many pencils does she have left?")

if st.button("Find my answer"):
    if question:
        with st.spinner("Generate Response...."):
            st.session_state.messages.append({"role":"user","content":question})
            st.chat_message("user").write(question)

            st_cb = StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
            response = assistant_agent.run(st.session_state.messages,callbacks=[st_cb])

            st.session_state.messages.append({'role':'assitant','content':response})
            st.write('###  Response: ')
            st.success(response)
    else:
        st.warning('Please enter your question...')