from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain import LLMChain
from langchain.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from bedrockLLM import BedrockLLM
from optimization_engine import (
    RouterOutput,
    base_data,
    apply_production_config,
    build_and_solve_model,
)
from chain_builders import (
    build_optimization_config_chain,
    build_model_qa_chain,
    build_optimization_results_chain,
)
import json

# -------------------- Configuration -------------------- #
bedrock_llm = BedrockLLM(
    model_id="anthropic.claude-3-haiku-20240307-v1:0",
    session_profile="ams-master",
    region_name="ap-southeast-2",
    temperature=0,
    max_tokens=512,
)

# Global variable to store latest optimization output
latest_optimization_output = None


# -------------------- Tool Definition -------------------- #
@tool
def optimize_production(scenario_data: dict) -> dict:
    """
    Run the production optimization model with the given scenario data.

    Args:
        scenario_data: Dictionary containing resource limits, products, and profit coefficients

    Returns:
        Dictionary containing optimization results including production quantities,
        resource usage, and total profit
    """
    try:
        solution = build_and_solve_model(scenario_data)
        return solution
    except Exception as e:
        return {"error": f"Optimization failed: {str(e)}"}


# Bind the tool to the LLM
llm_with_tools = bedrock_llm.bind_tools([optimize_production])


# Initialize with default optimization result
def initialize_default_optimization():
    global latest_optimization_output
    if latest_optimization_output is None:
        try:
            solution = build_and_solve_model(base_data)
            latest_optimization_output = solution
            print("Initialized with default optimization result")
        except Exception as e:
            print(f"Failed to initialize default optimization: {e}")
            latest_optimization_output = None


# Initialize on module load
initialize_default_optimization()


def build_router_chain():
    """Build and return the router chain."""
    router_examples = [
        {
            "input": "Increase labor hours to 200",
            "output": '{"destination": "optimization_config", "next_inputs": "Increase labor hours to 200"}',
        },
        {
            "input": "Stop ProductA and ProductB",
            "output": '{"destination": "optimization_config", "next_inputs": "Stop ProductA and ProductB"}',
        },
        {
            "input": "Change profit of ProductC to 40",
            "output": '{"destination": "optimization_config", "next_inputs": "Change profit of ProductC to 40"}',
        },
        {
            "input": "What products are available in the model?",
            "output": '{"destination": "model_qa", "next_inputs": "What products are available in the model?"}',
        },
        {
            "input": "What are the current resource constraints?",
            "output": '{"destination": "model_qa", "next_inputs": "What are the current resource constraints?"}',
        },
        {
            "input": "How does the optimization model work?",
            "output": '{"destination": "model_qa", "next_inputs": "How does the optimization model work?"}',
        },
        {
            "input": "Which products are being produced?",
            "output": '{"destination": "optimization_results", "next_inputs": "Which products are being produced?"}',
        },
        {
            "input": "How much machine hours are left unused?",
            "output": '{"destination": "optimization_results", "next_inputs": "How much machine hours are left unused?"}',
        },
        {
            "input": "What is the production quantity of ProductA?",
            "output": '{"destination": "optimization_results", "next_inputs": "What is the production quantity of ProductA?"}',
        },
        {
            "input": "Which resources are fully utilized?",
            "output": '{"destination": "optimization_results", "next_inputs": "Which resources are fully utilized?"}',
        },
        {
            "input": "Hello, how are you?",
            "output": '{"destination": "DEFAULT", "next_inputs": "Hello, how are you?"}',
        },
        {
            "input": "What's the weather today?",
            "output": '{"destination": "DEFAULT", "next_inputs": "What\'s the weather today?"}',
        },
    ]

    router_example_prompt = ChatPromptTemplate.from_messages(
        [("human", "{input}"), ("ai", "{output}")]
    )
    router_few_shot_prompt = FewShotChatMessagePromptTemplate(
        examples=router_examples,
        example_prompt=router_example_prompt,
        input_variables=["input"],
    )

    router_output_parser = PydanticOutputParser(pydantic_object=RouterOutput)

    router_chat_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a routing assistant that directs user questions to the correct destination.

DESTINATIONS:
- optimization_config: For requests to CHANGE model parameters (resources, products, profits)
- model_qa: For questions ASKING about model information (what exists, current values, how it works)
- optimization_results: For questions about OPTIMIZATION OUTPUT (produced quantities, resource usage, spare capacity)
- DEFAULT: For questions unrelated to production optimization

RULES:
1. If user wants to MODIFY/CHANGE something → optimization_config
2. If user wants to KNOW about model setup/structure → model_qa
3. If user asks about PRODUCTION OUTPUT/RESULTS → optimization_results
4. If unrelated to production optimization → DEFAULT

CRITICAL: You must respond with ONLY valid JSON. Do not include any explanatory text, comments, or additional words.
The JSON format must be exactly: {{"destination": "destination_name", "next_inputs": "original_input_text"}}

{format_instructions}""",
            ),
            router_few_shot_prompt,
            ("human", "{input}"),
        ]
    )

    router_chat_prompt = router_chat_prompt.partial(
        format_instructions=router_output_parser.get_format_instructions()
    )

    router_chain = LLMChain(
        llm=bedrock_llm, prompt=router_chat_prompt, output_parser=router_output_parser
    )

    return router_chain


def build_default_chain():
    """Build and return the default chain for out-of-scope questions."""
    default_prompt = PromptTemplate(
        template="I can only help with:\n1. Changing optimization parameters (resources, products, profits)\n2. Answering questions about the production model\n3. Analyzing optimization results\n\nYour question seems unrelated. Please ask about production optimization.\n\nInput: {input}",
        input_variables=["input"],
    )
    default_chain = LLMChain(llm=bedrock_llm, prompt=default_prompt)
    return default_chain


def route_question(question: str):
    """Route question to appropriate destination chain and return both result and destination"""
    try:
        global latest_optimization_output

        # Build chains
        router_chain = build_router_chain()
        config_chain = build_optimization_config_chain()
        qa_chain = build_model_qa_chain()
        results_chain = build_optimization_results_chain()
        default_chain = build_default_chain()

        # Destination chains mapping
        destination_chains = {
            "optimization_config": config_chain,
            "model_qa": qa_chain,
            "optimization_results": results_chain,
        }

        # Get routing decision
        router_result = router_chain.invoke({"input": question})
        router_output = router_result["text"]
        destination = router_output.destination
        next_inputs = router_output.next_inputs

        print(f"Router decision: {destination}")

        # Route to appropriate chain
        if destination == "optimization_config":
            result = destination_chains["optimization_config"].run(input=next_inputs)
            # Run optimization immediately after config change using LangChain tools
            try:
                config_result = config_chain.run(input=question)
                if not (hasattr(config_result, "error") and config_result.error):
                    # Display the parsed configuration to show user how their input was interpreted
                    config_display = "Configuration interpreted as:\n"
                    if config_result.resource_limits:
                        config_display += (
                            f"Resource limits: {config_result.resource_limits}\n"
                        )
                    if config_result.prohibit_products:
                        config_display += (
                            f"Prohibited products: {config_result.prohibit_products}\n"
                        )
                    if config_result.profit:
                        config_display += f"Profit changes: {config_result.profit}\n"
                    print(config_display)

                    scenario_data = apply_production_config(base_data, config_result)

                    # Use LangChain tool pattern to run optimization
                    messages = [
                        SystemMessage(
                            content="You are an optimization assistant. Use the optimize_production tool to solve the optimization problem."
                        ),
                        HumanMessage(
                            content=f"Please optimize production with this scenario data: {scenario_data}"
                        ),
                    ]

                    response = llm_with_tools.invoke(messages)

                    # print(f"DEBUG: LLM Response type: {type(response)}")
                    # print(
                    #     f"DEBUG: Response has tool_calls: {hasattr(response, 'tool_calls')}"
                    # )
                    # if hasattr(response, "tool_calls"):
                    #     print(
                    #         f"DEBUG: Tool calls length: {len(response.tool_calls) if response.tool_calls else 0}"
                    #     )

                    # Check if the LLM used the tool and extract the result
                    if hasattr(response, "tool_calls") and response.tool_calls:
                        print("✅ SUCCESS: Tool called via LangChain tool mechanism")
                        # Get the result from the tool call
                        tool_result = response.tool_calls[0].get("result", {})
                        solution = tool_result
                    else:
                        # If no tool was called, try to parse the response or fallback
                        if "TOOL_CALL:" in response.content:
                            print(
                                "⚠️  PARSING: Tool call found in response content, parsing manually"
                            )
                            # Tool was called but result is in content - extract tool name and args
                            try:
                                tool_call_part = response.content.split("TOOL_CALL:")[
                                    -1
                                ].strip()
                                tool_parts = tool_call_part.split(" ", 1)
                                if (
                                    len(tool_parts) > 1
                                    and tool_parts[0] == "optimize_production"
                                ):
                                    tool_args = json.loads(tool_parts[1])
                                    # Call the tool directly with the parsed arguments
                                    print(
                                        f"🔧 MANUAL: Calling tool with parsed args: {tool_args}"
                                    )
                                    solution = optimize_production.run(tool_args)
                                else:
                                    # Fallback to direct function call
                                    print(
                                        "❌ FALLBACK: Tool parsing failed, using direct function call"
                                    )
                                    solution = build_and_solve_model(scenario_data)
                            except Exception as parse_error:
                                print(
                                    f"❌ FALLBACK: Error parsing tool call: {parse_error}"
                                )
                                solution = build_and_solve_model(scenario_data)
                        else:
                            # Fallback to direct function call
                            print(
                                "❌ FALLBACK: No tool call detected, using direct function call"
                            )
                            print(
                                f"DEBUG: Response content: {response.content[:200]}..."
                            )
                            solution = build_and_solve_model(scenario_data)

                    print("Optimization solution:", solution)
                    # Update latest optimization output
                    latest_optimization_output = solution
                    # Display the parsed config and optimization result to the user
                    if solution and "error" not in solution:
                        result = f"{config_display}\nConfiguration updated successfully.\n\nComplete Solution:\n{solution}"
                    else:
                        result = f"{config_display}\nConfiguration updated, but no solution generated."
                else:
                    result = "Error: Unable to apply configuration changes."
            except Exception as e:
                print(f"Error in optimization: {e}")
                result = "Error occurred while processing configuration changes."

        elif destination == "model_qa":
            result = destination_chains["model_qa"].invoke({"query": next_inputs})
        elif destination == "optimization_results":
            if latest_optimization_output is None:
                # Try to initialize with default optimization
                initialize_default_optimization()

            if latest_optimization_output is None:
                result = "No optimization results available. Please run an optimization by changing a model parameter first (e.g., 'Set profit for ProductA to 35')."
            else:
                print(f"DEBUG: Passing optimization_output to results_chain:")
                print(f"DEBUG: {str(latest_optimization_output)}")
                try:
                    result = destination_chains["optimization_results"].run(
                        input=next_inputs,
                        optimization_output=str(latest_optimization_output),
                    )
                    print(f"DEBUG: Results chain output: {result}")
                except Exception as e:
                    print(f"ERROR in optimization_results chain: {e}")
                    result = f"Error analyzing optimization results: {str(e)}. Please try rephrasing your question."
        else:  # DEFAULT
            result = default_chain.run(input=next_inputs)

        return result, destination

    except Exception as e:
        print(f"Router error: {e}")
        return "Sorry, I couldn't process your request. Please try again.", "DEFAULT"
