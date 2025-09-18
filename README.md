
# Production Optimization AI Assistant

This project showcases the integration of advanced Large Language Models (LLMs) with a simple production optimization problem. While the underlying optimization is straightforward, the true innovation lies in leveraging AWS Bedrock LLMs to create a natural language interface for configuring, querying, and analyzing the model. The system demonstrates how conversational AI can make even basic optimization accessible and interactive for all users, regardless of technical background.

## 🏭 Overview

The highlight of this project is its use of LLMs to bridge the gap between complex optimization tools and end-users. By combining Google OR-Tools CP-SAT solver with state-of-the-art LLMs, the assistant enables real-time, natural language-driven production planning. Users can intuitively interact with the model, modify parameters, and interpret results—all through conversation, not code.

**Key Technologies:**
- **Optimization Engine**: Google OR-Tools CP-SAT solver for linear programming
- **AI Integration**: AWS Bedrock with Anthropic Claude models
- **Web Interface**: Streamlit for interactive user experience
- **LangChain**: Tool binding and chain orchestration

## 📁 Project Structure

```
production-optimization/
├── app.py                        # Main Streamlit web application
├── src/
│   ├── __init__.py               # Package initialization
│   ├── optimization_engine.py    # Core optimization logic using OR-Tools 
building chains
│   ├── chain_builders.py         # LangChain chain builders for different query types
│   ├── router.py                 # Intelligent routing logic with tool binding
│   ├── bedrockLLM.py            # Custom AWS Bedrock LLM implementation
│   ├── bedrockEmbeddings.py     # AWS Bedrock embeddings integration
│   └── main.py                  # CLI entry point (alternative to web app)
├── data/
│   └── model_description.txt     # Model documentation for Q&A system
├── requirements.txt              # Python dependencies
├── DEMO_GUIDE.md                # Application demonstration guide
└── README.md                    # This file
```

## ✨ Features

### 🔧 Production Optimization
- **Mathematical Model**: Linear programming formulation with multiple constraints
- **Solver**: Google OR-Tools CP-SAT for efficient optimization
- **Real-time Updates**: Dynamic parameter modification and instant re-optimization
- **Multi-Product Planning**: Supports 5 different products with varying resource requirements

### 🤖 AI-Powered Interface
- **Natural Language Processing**: Conversational interaction with optimization model
- **Intelligent Routing**: Automatic categorization of user queries
- **Tool Integration**: LangChain tool binding for seamless function calls
- **Multi-Modal Responses**: Text, metrics, and JSON formatting

### 📊 Three Main Capabilities
1. **Change Model Specification**: Modify constraints, profit coefficients, or disable products
2. **Model Question & Answer**: Get information about model structure and current configuration
3. **Query Model Results**: Analyze optimization outcomes and resource utilization

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher

### Installation Steps

1. **Clone the repository:**
```bash
git clone <repository-url>
cd production-optimization
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```


## 🖥️ Running the Application

### Web Application (Recommended)
Launch the interactive Streamlit web interface:


```bash
streamlit run app.py
```

> **Note:** Running the model requires access to AWS and Bedrock LLMs. Ensure your environment is configured with the necessary credentials and permissions to use AWS Bedrock services.

## 🎯 Usage Examples

### Example Questions You Can Ask:

**Configuration Changes:**
- "Set profit for ProductE to 80"
- "Increase labor hours to 200 and stop ProductB"
- "Change machine hours constraint to 250"

**Model Information:**
- "What products are available in the model?"
- "What are the current resource constraints?"
- "How does the optimization model work?"

**Results Analysis:**
- "Which products are being produced?"
- "How much machine hours are left unused?"
- "Which resources are fully utilized?"

## 🔧 Technical Architecture

### Optimization Model
- **Objective**: Maximize total profit from production planning
- **Decision Variables**: Production quantities for each product (A, B, C, D, E)
- **Constraints**: Machine hours (200), Labor hours (150), Material units (100)
- **Solver**: Google OR-Tools CP-SAT for robust linear programming solutions

### AI Integration
- **LLM**: AWS Bedrock with Anthropic Claude 3 Haiku
- **Framework**: LangChain for tool orchestration and chain management
- **Routing**: Intelligent query classification and response routing
- **Tools**: Custom tool binding for seamless optimization function calls

## 📈 Model Formulation

**Mathematical Model:**
```
Maximize: Z = Σ(cᵢ × xᵢ) for i = A,B,C,D,E

Subject to:
- Σ(mᵢ × xᵢ) ≤ 200  (Machine hours constraint)
- Σ(lᵢ × xᵢ) ≤ 150  (Labor hours constraint)  
- Σ(rᵢ × xᵢ) ≤ 100  (Material units constraint)
- xᵢ ≥ 0            (Non-negativity constraint)

Where:
- cᵢ = profit coefficient for product i
- mᵢ = machine hours required per unit of product i
- lᵢ = labor hours required per unit of product i
- rᵢ = material units required per unit of product i
- xᵢ = production quantity of product i
```

## 🛠️ Development

### Key Components
- `optimization_engine.py`: Core OR-Tools implementation and model building
- `router.py`: LangChain routing with tool binding capabilities
- `bedrockLLM.py`: Custom AWS Bedrock integration with tool support
- `chain_builders.py`: Specialized chains for different query types
- `app.py`: Streamlit web interface with interactive components