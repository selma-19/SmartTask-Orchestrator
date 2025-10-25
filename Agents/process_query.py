import logging
from Agents.decision_maker import check_local_knowledge
from Agents.llm_setup import llm
from Agents.web_search_agent import get_web_content
from vector_db_setup import get_local_content

logger = logging.getLogger(__name__)


def generate_final_answer(context, query):
    """Generate final answer using LLM"""
    logger.info("Generating final answer from selected context")
    messages = [
        (
            "system",
            "You are a helpful assistant. Use the provided context to answer the query accurately.",
        ),
        ("system", f"Context: {context}"),
        ("human", query),
    ]
    logger.debug("Final answer prompt prepared (messages=%d)", len(messages))
    response = llm.invoke(messages)
    return response.content


def process_query(query, vector_db, local_context):
    """Main function to process user query"""
    logger.info("Processing query: %s", query)

    # Step 1: Check if we can answer from local knowledge
    can_answer_locally = check_local_knowledge(query, local_context)
    logger.info("Can answer locally: %s", can_answer_locally)

    # Step 2: Get context either from local DB or web
    if can_answer_locally:
        context = get_local_content(vector_db, query)
        logger.info("Retrieved context from local documents")
    else:
        try:
            context = get_web_content(query)
            logger.info("Retrieved context from web scraping")
        except Exception as e:
            logger.exception("Web retrieval failed, falling back to local search: %s", e)
            context = get_local_content(vector_db, query)
            logger.info("Fallback: Retrieved context from local documents")

    # Step 3: Generate final answer
    answer = generate_final_answer(context, query)
    logger.info("Answer generated (chars=%d)", len(answer) if isinstance(answer, str) else -1)
    return answer