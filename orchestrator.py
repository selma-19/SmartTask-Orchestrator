import logging
from Agents.llm_setup import GEMINI_KEY
from Agents.process_query import process_query
from vector_db_setup import get_local_content, setup_vector_db
from logging_setup import configure_logging
from google import genai


logger = logging.getLogger(__name__)


def main():
    # Setup
    client = genai.Client(api_key=GEMINI_KEY)
    for m in client.models.list():
        print(m.name)

    configure_logging()
    pdf_path = "genai-principles.pdf"

    # Initialize vector database
    logger.info("Setting up vector database from '%s'", pdf_path)
    vector_db = setup_vector_db(pdf_path)

    # Get initial context from PDF for routing
    logger.info("Seeding local_context from vector DB for routing")
    local_context = get_local_content(vector_db, "")

    # Example usage
    query = "What is Agentic RAG?"
    logger.info("Starting end-to-end process for query: %s", query)
    result = process_query(query, vector_db, local_context)
    logger.info("Final answer ready (len=%d)", len(result) if isinstance(result, str) else -1)
    print("\nFinal Answer:\n" + str(result))


if __name__ == "__main__":
    main()