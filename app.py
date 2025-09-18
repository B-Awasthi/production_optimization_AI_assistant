import streamlit as st
import sys
import os
import time
from datetime import datetime

# Add the src directory to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from src.router import route_question

# Page configuration
st.set_page_config(
    page_title="Production Optimization AI Assistant",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom CSS for beautiful styling
st.markdown(
    """
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        max-width: 800px;
        margin-left: auto;
        margin-right: auto;
    }
    
    .main-header h1 {
        color: white;
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }
    
    .main-header p {
        color: white;
        margin: 0.5rem 0 0 0;
        font-size: 1.2rem;
        opacity: 0.9;
    }
    
    .category-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 4px solid #667eea;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease;
    }
    
    .category-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.15);
    }
    
    .category-title {
        color: #333;
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }
    
    .category-desc {
        color: #666;
        font-size: 0.9rem;
        line-height: 1.4;
    }
    
    .example-question {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        cursor: pointer;
        transition: all 0.2s ease;
        font-size: 0.95rem;
    }
    
    .example-question:hover {
        background: #e3f2fd;
        border-color: #667eea;
        transform: translateX(5px);
    }
    
    .output-container {
        background: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        min-height: 300px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
    }
    
    .success-output {
        background: linear-gradient(135deg, #e8f5e8 0%, #f0f9f0 100%);
        border-left: 5px solid #4caf50;
    }
    
    .error-output {
        background: linear-gradient(135deg, #ffeaea 0%, #fff0f0 100%);
        border-left: 5px solid #f44336;
    }
    
    .feedback-container {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 1rem;
        margin-top: 1rem;
        padding: 1rem;
        background: #f8f9fa;
        border-radius: 8px;
    }
    
    .feedback-button {
        background: none;
        border: none;
        font-size: 1.5rem;
        cursor: pointer;
        padding: 0.5rem;
        border-radius: 50%;
        transition: all 0.2s ease;
    }
    
    .feedback-button:hover {
        transform: scale(1.2);
    }
    
    .thumbs-up:hover {
        background: #e8f5e8;
    }
    
    .thumbs-down:hover {
        background: #ffeaea;
    }
    
    .model-formulation {
        background: linear-gradient(135deg, #fff3e0 0%, #ffe0b3 100%);
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 5px solid #ff9800;
    }
    
    .stTextInput > div > div > input {
        border-radius: 25px;
        border: 2px solid #e0e0e0;
        padding: 0.75rem 1rem;
        font-size: 1rem;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.2);
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(102, 126, 234, 0.3);
    }
</style>
""",
    unsafe_allow_html=True,
)

# Initialize session state
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []

if "feedback_data" not in st.session_state:
    st.session_state.feedback_data = []

if "selected_question" not in st.session_state:
    st.session_state.selected_question = ""


def main():
    # Header Section
    st.markdown(
        """
    <div class="main-header">
        <h1>🏭 Production Optimization AI Assistant</h1>
        <p>Intelligent Decision Support for Manufacturing Operations</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # First Row: Model Formulation and Three Categories side by side
    col1, col2 = st.columns([1, 1])

    with col1:
        # Model Formulation Section with Mathematical Model
        with st.expander("📊 What is this Application About?", expanded=False):
            st.markdown(
                """
            <div class="model-formulation">
                <p><strong>Model Formulation:</strong></p>
                <ul>
                    <li><strong>Objective:</strong> Maximize total profit from production planning</li>
                    <li><strong>Decision Variables:</strong> Production quantities for each product (A, B, C, D, E)</li>
                    <li><strong>Constraints:</strong> Machine hours (200), Labor hours (150), Material units (100)</li>
                    <li><strong>Products:</strong> 5 different products with varying profit margins and resource consumption</li>
                    <li><strong>AI Integration:</strong> Natural language interface for dynamic model modification and analysis</li>
                </ul>
            </div>
            """,
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                <p style="color: #2E8B57; font-weight: 500; font-size: 1.1rem; line-height: 1.5; margin-top: 1rem;">
                This system enables real-time optimization decisions through conversational AI, allowing stakeholders to explore scenarios and adjust parameters naturally.
                </p>
                """,
                unsafe_allow_html=True,
            )

    with col2:
        # Three Categories Section
        with st.expander("🎯 Three Main Question Categories", expanded=False):
            categories = [
                {
                    "title": "🔧 Change Model Specification",
                    "description": "Modify constraints, profit coefficients, or disable products. Example: 'Increase labor hours to 200 and stop ProductB'",
                    "icon": "🔧",
                },
                {
                    "title": "❓ Model Question & Answer",
                    "description": "Get information about model structure, products, or constraints. Example: 'What products are available in the model?'",
                    "icon": "❓",
                },
                {
                    "title": "📈 Query Model Results",
                    "description": "Analyze optimization outcomes and resource utilization. Example: 'How much machine hours are left unused?'",
                    "icon": "📈",
                },
            ]

            for category in categories:
                st.markdown(
                    f"""
                <div class="category-card">
                    <div class="category-title">{category['icon']} {category['title']}</div>
                    <div class="category-desc">{category['description']}</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

    # Second Row: Example Questions (full width, reduced to 3 questions)
    st.markdown("---")
    st.markdown("### 💡 Try These Example Questions")

    # Create 2 rows of 3 columns each for the 6 example questions
    # st.markdown("**Row 1:**")
    ex_col1, ex_col2, ex_col3 = st.columns(3)

    example_questions = [
        "Set profit for ProductE to 80",
        "What are the current resource constraints?",
        "Which products are being produced?",
        "Which resources are fully utilized?",
        "How much machine hours are left unused?",
        "Increase labor hours to 200 and stop ProductB",
    ]

    # Handle example question selection with session state - Row 1
    with ex_col1:
        if st.button(
            f"📝 {example_questions[0]}",
            key="example_0",
            help="Click to use this example",
        ):
            st.session_state.selected_question = example_questions[0]

    with ex_col2:
        if st.button(
            f"📝 {example_questions[1]}",
            key="example_1",
            help="Click to use this example",
        ):
            st.session_state.selected_question = example_questions[1]

    with ex_col3:
        if st.button(
            f"📝 {example_questions[2]}",
            key="example_2",
            help="Click to use this example",
        ):
            st.session_state.selected_question = example_questions[2]

    # Row 2
    # st.markdown("**Row 2:**")
    ex_col4, ex_col5, ex_col6 = st.columns(3)

    with ex_col4:
        if st.button(
            f"📝 {example_questions[3]}",
            key="example_3",
            help="Click to use this example",
        ):
            st.session_state.selected_question = example_questions[3]

    with ex_col5:
        if st.button(
            f"📝 {example_questions[4]}",
            key="example_4",
            help="Click to use this example",
        ):
            st.session_state.selected_question = example_questions[4]

    with ex_col6:
        if st.button(
            f"📝 {example_questions[5]}",
            key="example_5",
            help="Click to use this example",
        ):
            st.session_state.selected_question = example_questions[5]

    # Third Row: User Input Section
    st.markdown("---")
    st.markdown("### 💬 Ask Your Question")

    # Use selected example or allow manual input
    user_input = st.text_input(
        "Enter your question here:",
        value=st.session_state.selected_question,
        placeholder="Type your question about the production optimization model...",
        key="user_question_input",
    )

    submit_button = st.button("🚀 Submit Question", type="primary")

    # Process the question
    if submit_button and user_input:
        # Clear the selected question now that we're processing it
        st.session_state.selected_question = ""

        with st.spinner("🤔 Processing your question..."):
            try:
                result, destination = route_question(user_input)

                # Store in conversation history
                timestamp = datetime.now().strftime("%H:%M:%S")
                conversation_entry = {
                    "timestamp": timestamp,
                    "question": user_input,
                    "result": result,
                    "destination": destination,
                    "feedback": None,
                }
                st.session_state.conversation_history.append(conversation_entry)

            except Exception as e:
                st.error(f"❌ Error processing question: {str(e)}")
                # Store error in conversation history too
                timestamp = datetime.now().strftime("%H:%M:%S")
                conversation_entry = {
                    "timestamp": timestamp,
                    "question": user_input,
                    "result": f"Error: {str(e)}",
                    "destination": "error",
                    "feedback": None,
                }
                st.session_state.conversation_history.append(conversation_entry)

    # Fourth Row: Output Section (Full Width)
    st.markdown("---")

    if st.session_state.conversation_history:
        # Display the latest conversation
        latest = st.session_state.conversation_history[-1]

        # Determine output styling based on destination
        if latest["destination"] in [
            "optimization_config",
            "model_qa",
            "optimization_results",
        ]:
            output_class = "output-container success-output"
        elif latest["destination"] == "error":
            output_class = "output-container error-output"
        else:
            output_class = "output-container"

        # Format the result based on destination with clean, focused display
        if latest["destination"] == "optimization_config":
            if isinstance(latest["result"], dict):
                st.subheader("📊 Optimization Solution")
                st.json(latest["result"])
            else:
                # Format the text result nicely
                result_text = latest["result"]
                if "Complete Solution:" in result_text:
                    # Split and format the solution display
                    parts = result_text.split("Complete Solution:")
                    if len(parts) > 1:
                        # Show configuration messages under Optimization Solution
                        st.subheader("📊 Optimization Solution")
                        config_message = parts[0].strip()
                        if config_message:
                            # st.success("✅ Configuration Updated & Optimization Complete")
                            st.info(config_message)

                        # Format the solution JSON prettily
                        solution_text = parts[1].strip()
                        try:
                            import json

                            # Try to parse as JSON and reformat with pretty printing
                            solution_dict = json.loads(solution_text)

                            # Create a more attractive display
                            st.markdown("**🎯 Optimal Production Plan:**")

                            # Display production quantities in a nice format
                            if "production" in solution_dict:
                                prod_col1, prod_col2 = st.columns(2)
                                production = solution_dict["production"]
                                prod_items = list(production.items())

                                with prod_col1:
                                    for i in range(0, len(prod_items), 2):
                                        product, quantity = prod_items[i]
                                        if quantity > 0:
                                            st.metric(
                                                f"🏭 {product}", f"{quantity} units"
                                            )
                                        else:
                                            st.metric(f"⏸️ {product}", "0 units")

                                with prod_col2:
                                    for i in range(1, len(prod_items), 2):
                                        if i < len(prod_items):
                                            product, quantity = prod_items[i]
                                            if quantity > 0:
                                                st.metric(
                                                    f"🏭 {product}", f"{quantity} units"
                                                )
                                            else:
                                                st.metric(f"⏸️ {product}", "0 units")

                            # Display other solution details
                            st.markdown("**💰 Financial & Resource Summary:**")
                            summary_col1, summary_col2 = st.columns(2)

                            with summary_col1:
                                if "total_profit" in solution_dict:
                                    st.metric(
                                        "💵 Total Profit",
                                        f"${solution_dict['total_profit']:,.2f}",
                                    )
                                if (
                                    "resource_usage" in solution_dict
                                    and "machine_hours"
                                    in solution_dict["resource_usage"]
                                ):
                                    st.metric(
                                        "⚙️ Machine Hours Used",
                                        f"{solution_dict['resource_usage']['machine_hours']}",
                                    )

                            with summary_col2:
                                if "resource_usage" in solution_dict:
                                    if "labor_hours" in solution_dict["resource_usage"]:
                                        st.metric(
                                            "👷 Labor Hours Used",
                                            f"{solution_dict['resource_usage']['labor_hours']}",
                                        )
                                    if (
                                        "material_units"
                                        in solution_dict["resource_usage"]
                                    ):
                                        st.metric(
                                            "📦 Material Units Used",
                                            f"{solution_dict['resource_usage']['material_units']}",
                                        )

                            # Show full JSON in an expandable section for technical users
                            with st.expander(
                                "🔍 View Complete Technical Details", expanded=False
                            ):
                                st.json(solution_dict)

                        except Exception as e:
                            # If not valid JSON, display as formatted text with better wrapping
                            st.markdown("**📋 Solution Details:**")
                            # Format the text for better readability
                            formatted_text = (
                                solution_text.replace(", ", ",\n")
                                .replace("{", "{\n  ")
                                .replace("}", "\n}")
                            )
                            st.code(formatted_text, language="json")
                else:
                    st.subheader("📊 Optimization Solution")
                    st.success("✅ Configuration Updated & Optimization Complete")
                    st.write(result_text)

        elif latest["destination"] == "model_qa":
            st.info("🤖 Model Information")
            if isinstance(latest["result"], dict) and "result" in latest["result"]:
                st.write(latest["result"]["result"].strip())
            else:
                st.write(latest["result"])

        elif latest["destination"] == "optimization_results":
            st.info("� Analysis Results")
            st.write(latest["result"])

        elif latest["destination"] == "error":
            st.error("❌ Error")
            st.write(latest["result"])

        else:
            st.warning("� Response")
            st.write(latest["result"])

        # Feedback Section (only show for non-error responses)
        # if latest["destination"] != "error":
        #     st.markdown("### 👍👎 Rate This Response")

        #     feedback_col1, feedback_col2, feedback_col3 = st.columns([1, 1, 3])

        #     with feedback_col1:
        #         if st.button("👍", key="thumbs_up", help="This response was helpful"):
        #             latest["feedback"] = "positive"
        #             st.session_state.feedback_data.append(
        #                 {
        #                     "timestamp": latest["timestamp"],
        #                     "question": latest["question"],
        #                     "feedback": "positive",
        #                 }
        #             )
        #             st.success("Thank you for the positive feedback!")

        #     with feedback_col2:
        #         if st.button(
        #             "👎", key="thumbs_down", help="This response needs improvement"
        #         ):
        #             latest["feedback"] = "negative"
        #             st.session_state.feedback_data.append(
        #                 {
        #                     "timestamp": latest["timestamp"],
        #                     "question": latest["question"],
        #                     "feedback": "negative",
        #                 }
        #             )
        #             st.warning("Thank you for the feedback. We'll work on improving!")

        #     with feedback_col3:
        #         if latest["feedback"]:
        #             if latest["feedback"] == "positive":
        #                 st.success("✅ You rated this response positively")
        #             else:
        #                 st.warning("⚠️ You rated this response negatively")

    else:
        st.markdown(
            """
        <div class="output-container">
            <p style="text-align: center; color: #666; font-size: 1.1rem; margin: 2rem 0;">
                🚀 Welcome! Ask a question above to see the results here.
            </p>
            <p style="text-align: center; color: #888;">
                Try one of the example questions to get started!
            </p>
        </div>
        """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
