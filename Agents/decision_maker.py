import logging
from Agents.llm_setup import llm

logger = logging.getLogger(__name__)


def check_local_knowledge(query, context):
    """Router function to determine if we can answer from local knowledge"""
    logger.info("Routing decision: evaluating if local knowledge suffices")
    prompt = '''Role: Question-Answering Assistant
Task: Determine whether the system can answer the user's question based on the provided text.
Instructions:
    - Analyze the text and identify if it contains the necessary information to answer the user's question.
    - Provide a clear and concise response indicating whether the system can answer the question or not.
    - Your response should include only a single word. Nothing else, no other text, information, header/footer. 
Output Format:
    - Answer: Yes/No
Study the below examples and based on that, respond to the last question. 
Examples:
    Input: 
        Text: The capital of France is Paris.
        User Question: What is the capital of France?
    Expected Output:
        Answer: Yes
    Input: 
        Text: The population of the United States is over 330 million.
        User Question: What is the population of China?
    Expected Output:
        Answer: No
    Input:
        User Question: {query}
        Text: {text}
'''
    formatted_prompt = prompt.format(text=context, query=query)
    logger.debug("Router prompt prepared (chars=%d)", len(formatted_prompt))
    response = llm.invoke(formatted_prompt)
    decision = response.content.strip().lower() == "yes"
    logger.info("Router decision: %s", "Yes" if decision else "No")
    return decision