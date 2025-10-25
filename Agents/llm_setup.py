import os
import logging
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from crewai import LLM

logger = logging.getLogger(__name__)

load_dotenv()
# Normalize env var names expected by third-party libs
GROQ_KEY = os.getenv("GROQ_KEY")
SERPER_KEY = os.getenv("SERPER_KEY")
GEMINI_KEY = os.getenv("GEMINI_KEY")

# LangChain Groq client expects GROQ_API_KEY; set it if only GROQ_KEY is provided
if not os.getenv("GROQ_API_KEY") and GROQ_KEY:
    os.environ["GROQ_API_KEY"] = GROQ_KEY
    logger.debug("Mapped GROQ_KEY -> GROQ_API_KEY")

# Serper tools typically read SERPER_API_KEY; map from SERPER_KEY if needed
if not os.getenv("SERPER_API_KEY") and SERPER_KEY:
    os.environ["SERPER_API_KEY"] = SERPER_KEY
    logger.debug("Mapped SERPER_KEY -> SERPER_API_KEY")

# CrewAI with Gemini expects GOOGLE_API_KEY; map from GEMINI_KEY if needed
if not os.getenv("GOOGLE_API_KEY") and GEMINI_KEY:
    os.environ["GOOGLE_API_KEY"] = GEMINI_KEY
    logger.debug("Mapped GEMINI_KEY -> GOOGLE_API_KEY")

# Initialize LLMs
logger.info("Initializing Groq Chat model (llama-3.3-70b-versatile)")
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    max_tokens=500,
    timeout=None,
    max_retries=2,
)

# IMPORTANT: Use CrewAI's generic LLM wrapper with provider='google' to avoid defaulting to OpenAI
if not os.getenv("GOOGLE_API_KEY"):
    logger.warning("GOOGLE_API_KEY is not set; CrewAI web tasks will fail if invoked.")

logger.info("Initializing CrewAI LLM for web tasks (model='gemini/gemini-1.5-flash-latest')")
crew_llm = LLM(
    model="gemini/gemini-1.5-flash-latest",
    api_key=os.getenv("GOOGLE_API_KEY"),
)