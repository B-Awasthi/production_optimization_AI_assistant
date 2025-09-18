from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.schema import SystemMessage
from langchain import LLMChain
from langchain_core.prompts import (
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from bedrockLLM import BedrockLLM
from bedrockEmbeddings import BedrockEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from optimization_engine import ProductionConfig

# -------------------- Configuration -------------------- #
bedrock_llm = BedrockLLM(
    model_id="anthropic.claude-3-haiku-20240307-v1:0",
    session_profile="ams-master",
    region_name="ap-southeast-2",
    temperature=0,
    max_tokens=512,
)


def build_optimization_config_chain():
    """Build and return the optimization configuration chain."""
    config_examples = [
        {
            "input": "Please increase machine hours to 250 and labor hours to 120.",
            "output": '{"resource_limits": {"machine_hours": 250, "labor_hours": 120}}',
        },
        {
            "input": "Stop making ProductC and ProductF, and increase material units to 80.",
            "output": '{"resource_limits": {"material_units": 80}, "prohibit_products": ["ProductC", "ProductF"]}',
        },
        {
            "input": "Set the profit for ProductA to 35 and ProductE to 40.",
            "output": '{"profit": {"ProductA": 35, "ProductE": 40}}',
        },
    ]

    config_example_prompt = ChatPromptTemplate.from_messages(
        [("human", "{input}"), ("ai", "{output}")]
    )
    config_few_shot_prompt = FewShotChatMessagePromptTemplate(
        examples=config_examples,
        example_prompt=config_example_prompt,
        input_variables=["input"],
    )

    config_system_message = SystemMessage(
        content="""
You are a helpful assistant that configures a production optimization model based on user instructions.

The user may request adjustments to the production plan, such as:
- Increasing or decreasing resource limits like machine hours, labor hours, or material units.
- Stopping production of specific products.
- Changing the profit coefficients for certain products.

You must output a structured response in JSON format, including only the fields that need to be changed. The possible fields are:
- "resource_limits": with keys "machine_hours", "labor_hours", "material_units".
- "prohibit_products": a list of product names to stop producing.
- "profit": with keys as product names and values as new profit coefficients.
- "error": an error message if the input is out of scope or cannot be processed.

Only include the fields that are being modified. Do not include unchanged fields.

IMPORTANT: Users may refer to products and resources using alternate spellings, abbreviations, or informal names. You are responsible for interpreting these variations and **always replacing them with the correct standard names** in the output.

You must strictly follow these mappings and use only the standard names in your output:
Products:
- "ProductA": Product A, Prod A, Pdct A
- "ProductB": Product B, Prod B, B

Resources:
- "machine_hours": Machine Hours, Machine hrs, Mach Hr
- "labor_hours": Labor Hours, Labour Hours, Labor hrs

You must NOT output any alternate names or misspellings. Only use the standard names as shown above, regardless of how the user expresses them.

Provide the correct JSON response according to the instructions.
"""
    )

    config_chat_prompt = ChatPromptTemplate.from_messages(
        [("system", config_system_message.content), ("human", "{input}")]
    )

    config_output_parser = PydanticOutputParser(pydantic_object=ProductionConfig)
    config_chain = LLMChain(
        llm=bedrock_llm, prompt=config_chat_prompt, output_parser=config_output_parser
    )

    return config_chain


def build_model_qa_chain():
    """Build and return the model Q&A chain."""
    import os

    # Get the path relative to the project root
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    model_description_path = os.path.join(project_root, "data", "model_description.txt")

    loader = TextLoader(model_description_path, encoding="utf-8")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    splitted_docs = text_splitter.split_documents(documents)

    embedding = BedrockEmbeddings(
        model_id="amazon.titan-embed-text-v2:0",
        session_profile="ams-master",
        region_name="ap-southeast-2",
    )
    vectordb = Chroma.from_documents(
        documents=splitted_docs,
        embedding=embedding,
        collection_name="production_optimization_docs",
    )
    retriever = vectordb.as_retriever(search_type="similarity", search_kwargs={"k": 3})

    qa_system_message = SystemMessagePromptTemplate.from_template(
        """
You are an assistant that answers user questions about a production optimization application.

Use ONLY the information provided in the following documentation about the application, its data, constraints, and objective function:

{context}

Important rules:
1. Answer concisely and factually based on the documentation.
2. Do not guess, infer, or hallucinate information that is not present.
3. If the question is outside the scope of the documentation or you do not know the answer, respond with:
   "I'm sorry, I don't have information about that."
4. Keep the tone professional and helpful, but avoid unnecessary details or speculation.
5. Refer to product and resource names exactly as defined in the documentation.

Always follow these rules strictly.
"""
    )

    qa_human_message = HumanMessagePromptTemplate.from_template(
        "User question: {question}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([qa_system_message, qa_human_message])

    qa_chain = RetrievalQA.from_chain_type(
        llm=bedrock_llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=False,
        chain_type_kwargs={"prompt": qa_prompt},
    )

    return qa_chain


def build_optimization_results_chain():
    """Build and return the optimization results Q&A chain."""
    results_examples = [
        {
            "input": "Which products are being produced?",
            "optimization_output": "{'produced_products': ['ProductA', 'ProductE'], 'quantities': {'ProductA': 20, 'ProductB': 0, 'ProductC': 0, 'ProductD': 0, 'ProductE': 30}, 'resource_usage': {'machine_hours': 130, 'labor_hours': 70, 'material_units': 50}, 'resource_spare': {'machine_hours': 70, 'labor_hours': 80, 'material_units': 50}}",
            "output": "Based on the optimization results, the products being produced are: ProductA (quantity: 20) and ProductE (quantity: 30). ProductB, ProductC, and ProductD are not being produced (quantity: 0).",
        },
        {
            "input": "Which resources are fully utilised?",
            "optimization_output": "{'produced_products': ['ProductA'], 'quantities': {'ProductA': 40, 'ProductB': 0, 'ProductC': 0, 'ProductD': 0, 'ProductE': 0}, 'resource_usage': {'machine_hours': 200, 'labor_hours': 80, 'material_units': 40}, 'resource_spare': {'machine_hours': 0, 'labor_hours': 120, 'material_units': 60}, 'maximised_profit': 2000.0}",
            "output": "The resource fully utilised is: machine_hours, since it has no spare capacity left.",
        },
        {
            "input": "Which products are not being produced?",
            "optimization_output": "{'produced_products': ['ProductA'], 'quantities': {'ProductA': 40, 'ProductB': 0, 'ProductC': 0, 'ProductD': 0, 'ProductE': 0}, 'resource_usage': {'machine_hours': 200, 'labor_hours': 80, 'material_units': 40}, 'resource_spare': {'machine_hours': 0, 'labor_hours': 120, 'material_units': 60}, 'maximised_profit': 2000.0}",
            "output": "The products not being produced are: ProductB, ProductC, ProductD, and ProductE, each with quantity 0.",
        },
        {
            "input": "Which resources have spare capacity?",
            "optimization_output": "{'produced_products': ['ProductA'], 'quantities': {'ProductA': 40, 'ProductB': 0, 'ProductC': 0, 'ProductD': 0, 'ProductE': 0}, 'resource_usage': {'machine_hours': 200, 'labor_hours': 80, 'material_units': 40}, 'resource_spare': {'machine_hours': 0, 'labor_hours': 120, 'material_units': 60}, 'maximised_profit': 2000.0}",
            "output": "The resources with spare capacity are: labor_hours (120 hours left) and material_units (60 units left).",
        },
    ]
    results_example_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "human",
                "Optimization Output:\n{optimization_output}\n\nQuestion: {input}",
            ),
            ("ai", "{output}"),
        ]
    )

    results_few_shot_prompt = FewShotChatMessagePromptTemplate(
        examples=results_examples,
        example_prompt=results_example_prompt,
        input_variables=["input", "optimization_output"],
    )

    results_system_message = SystemMessagePromptTemplate.from_template(
        """
    You are an expert assistant that analyzes production optimization results and answers user questions.

    You will receive:
    1. Optimization output data in a specific format
    2. A user question about that data

    The optimization output contains:
    - 'produced_products': List of products with quantity > 0
    - 'quantities': Exact production quantity for each product
    - 'resource_usage': How much of each resource was used
    - 'resource_spare': How much of each resource remains unused

    CRITICAL RULES:
    1. Answer ONLY based on the provided optimization output data
    2. Be precise with numbers - quote exact values from the ACTUAL data provided
    3. If asked about a specific product, look up its quantity in the 'quantities' dictionary
    4. For resource questions, use 'resource_usage' for used amounts and 'resource_spare' for unused amounts
    5. Keep answers concise but complete
    6. If the question cannot be answered from the data, say so explicitly

    Answer format guidelines:
    - For production quantity questions: "The production quantity of [Product] is [exact_number_from_quantities]."
    - For resource questions: State used amount and/or spare amount from the actual data
    - For summary questions: Provide organized information from the actual data
    """
    )

    results_human_message = HumanMessagePromptTemplate.from_template(
        "Optimization Output:\n{optimization_output}\n\nQuestion: {input}"
    )

    results_prompt = ChatPromptTemplate.from_messages(
        [
            results_system_message,
            results_human_message,
        ]
    )

    results_chain = LLMChain(llm=bedrock_llm, prompt=results_prompt)

    return results_chain
