# Financial Analysis Agent Crew 🤖📊

A multi-agent AI system that collaborates to generate comprehensive stock analysis reports. Each agent has a distinct role, just like a real financial research department.

## 🎯 Features

- **Multi-Agent Architecture**: Three specialized agents working together
- **Complete Analysis Pipeline**: From market research to final report
- **Technical Analysis**: Over 20+ indicators and signals
- **Professional Charts**: Price, candlestick, and technical charts
- **Market Intelligence**: Latest news and sentiment
- **Investment Recommendations**: Actionable buy/sell/hold advice
- **Multiple Output Formats**: Markdown and HTML reports

## 🤖 Agents

1. **Alex Market** - Senior Market Research Analyst
   - Gathers news and market intelligence
   - Analyzes market trends
   - Assesses social sentiment

2. **Dana Quant** - Senior Quantitative Analyst
   - Performs technical analysis
   - Calculates financial metrics
   - Generates trading signals
   - Creates professional charts

3. **Rachel Writer** - Chief Investment Report Writer
   - Synthesizes all research
   - Creates executive summaries
   - Generates professional reports
   - Formulates recommendations

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Git

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd financial_agent_crew

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up HuggingFace API token (optional, for enhanced analysis)
export HUGGINGFACE_API_TOKEN="your_token_here"