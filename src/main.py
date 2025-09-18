from router import route_question

# -------------------- Main Execution -------------------- #
if __name__ == "__main__":
    test_inputs = [
        "Increase labor hours to 200 and stop ProductB",
        # "Can we stop production of a specific product temporarily?",
        "What are the current resource constraints?",
        "How are you doing?",
        "Set profit for ProductE to 80",
        "What products are available in the model?",
        "Inc. Labor hrs to 200 and stop B and increase profit cofficeint of Pdct A to 50.",
        "Which products are being produced?",
        "How much machine hours are left unused?",
        "What is the production quantity of ProductE?",
        "Which resources are fully utilized?",
    ]

    for user_input in test_inputs:
        print(f"\n{'='*50}")
        print(f"User input: {user_input}")
        print(f"{'='*50}")

        try:
            result, destination = route_question(user_input)

            # Display results based on destination
            if destination == "optimization_config":
                print("Configuration updated and optimization completed.")
            elif destination == "model_qa":
                # Extract just the result content from the dictionary
                if isinstance(result, dict) and "result" in result:
                    print("Model Q&A Response:", result["result"].strip())
                else:
                    print("Model Q&A Response:", result)
            elif destination == "optimization_results":
                print("Optimization Results Analysis:", result)
            else:
                print("Default Response:", result)

        except Exception as e:
            print(f"Error: {e}")
