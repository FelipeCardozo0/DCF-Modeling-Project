# DCF Modeling Project

A professional-grade Python project for **Discounted Cash Flow (DCF) valuation** and **3-statement financial modeling**. This comprehensive toolkit provides investment banking-quality financial analysis with clean abstractions, robust data pipelines, and automated Excel reporting.

## 🚀 Features

### Core Functionality

- **📊 Data Fetching**: Multi-source financial data retrieval (Yahoo Finance, Alpha Vantage, placeholder data)
- **🧹 Data Cleaning**: Intelligent standardization and quality validation of financial statements
- **🔗 3-Statement Linking**: Excel-style linked financial model with automatic consistency checks
- **📈 Financial Projections**: Assumption-driven forecasting with customizable growth scenarios
- **💰 DCF Valuation**: Professional DCF engine with WACC calculation and terminal value modeling
- **📋 Excel Export**: Formatted multi-tab workbooks with professional styling
- **🎯 Sensitivity Analysis**: One-way, two-way, scenario, and Monte Carlo analysis
- **📊 Visualizations**: Interactive charts and comprehensive dashboards

### Advanced Features

- **🎲 Monte Carlo Simulation**: Risk analysis with configurable parameter distributions
- **📊 Scenario Modeling**: Bull/Bear/Recession scenarios with probability weighting
- **🔍 Data Quality Scoring**: Automated assessment of financial data completeness
- **⚡ Performance Optimization**: Efficient calculations with optional parallel processing
- **🔧 Configurable Pipeline**: YAML-based configuration for all assumptions and settings

## 📁 Project Structure

```
DCF_Modeling_Project/
│
├── data/                     # Data storage
│   └── raw/                  # Raw API data and CSVs
│
├── src/                      # Source code
│   ├── __init__.py           # Package initialization
│   ├── data_fetch.py         # Financial data fetching
│   ├── data_clean.py         # Data cleaning and standardization
│   ├── statement_linker.py   # 3-statement model linking
│   ├── projections.py        # Financial projections engine
│   ├── dcf.py                # DCF valuation calculations
│   ├── excel_export.py       # Excel workbook generation
│   ├── sensitivity.py        # Sensitivity and scenario analysis
│   └── visualize.py          # Charts and dashboards
│
├── tests/                    # Unit tests
│   └── test_dcf.py          # DCF calculation tests
│
├── notebooks/                # Jupyter notebooks
│   └── exploration.ipynb    # Analysis sandbox
│
├── config/                   # Configuration files
│   └── settings.yaml        # Default assumptions and API keys
│
├── main.py                   # Main pipeline entry point
├── requirements.txt          # Python dependencies
└── README.md                # This file
```

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. **Clone or download the project**

   ```bash
   git clone <repository-url>
   cd DCF_Modeling_Project
   ```

2. **Create virtual environment (recommended)**

   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure API keys (optional)**
   - Edit `config/settings.yaml`
   - Add your Alpha Vantage API key for premium data
   - Or set environment variable: `ALPHA_VANTAGE_API_KEY=your_key_here`

## 🚀 Quick Start

### Basic Usage

Run a complete DCF analysis for any public company:

```bash
# Basic analysis with default settings
python main.py --ticker AAPL

# Custom analysis with more historical data
python main.py --ticker MSFT --years 7

# Analysis with custom configuration
python main.py --ticker GOOGL --config config/custom_settings.yaml

# Disable certain features for faster execution
python main.py --ticker TSLA --no-charts --no-sensitivity
```

### Command Line Options

```bash
python main.py --help
```

**Available options:**

- `--ticker, -t`: Stock ticker symbol (required)
- `--years, -y`: Number of historical years (default: 5)
- `--config, -c`: Path to configuration file
- `--output, -o`: Output directory (default: output)
- `--verbose, -v`: Enable verbose logging
- `--no-charts`: Disable chart generation
- `--no-excel`: Disable Excel export
- `--no-sensitivity`: Disable sensitivity analysis

### Example Output

After running the analysis, you'll find:

```
output/
├── DCF_Model.xlsx           # Complete Excel model
├── charts/                  # Interactive visualizations
│   ├── comprehensive_dashboard.html
│   ├── historical_analysis.html
│   ├── dcf_waterfall.html
│   └── sensitivity_heatmap.html
├── reports/                 # Text reports
│   ├── dcf_valuation_report.txt
│   ├── sensitivity_report.txt
│   └── projection_summary.txt
└── raw_data/               # Original data files
```

## 📊 Usage Examples

### Python API Usage

```python
from src.data_fetch import DataFetcher
from src.data_clean import DataCleaner
from src.statement_linker import StatementLinker
from src.projections import ProjectionEngine, ProjectionAssumptions
from src.dcf import DCFValuation, DCFAssumptions

# 1. Fetch and clean data
fetcher = DataFetcher(data_source="yfinance")
raw_data = fetcher.fetch_company_data("AAPL", years=5)

cleaner = DataCleaner()
clean_data = cleaner.clean_financial_data(raw_data)

# 2. Create linked model
linker = StatementLinker()
historical_data = linker.create_linked_model(clean_data)

# 3. Generate projections
proj_assumptions = ProjectionAssumptions(
    revenue_growth_rates=[0.08, 0.06, 0.05, 0.04, 0.03],
    operating_margin=[0.28, 0.28, 0.27, 0.27, 0.26]
)

projection_engine = ProjectionEngine()
projections = projection_engine.project_statements(historical_data, proj_assumptions)

# 4. Perform DCF valuation
dcf_assumptions = DCFAssumptions(
    risk_free_rate=0.025,
    beta=1.2,
    terminal_growth_rate=0.025
)

dcf_engine = DCFValuation()
dcf_results = dcf_engine.calculate_dcf_valuation(projections, dcf_assumptions)

print(f"Share Price: ${dcf_results.share_price:.2f}")
print(f"Enterprise Value: ${dcf_results.enterprise_value:,.0f}")
```

### Custom Assumptions

Modify `config/settings.yaml` to customize assumptions:

```yaml
# DCF assumptions
dcf_assumptions:
  risk_free_rate: 0.030 # 3.0% risk-free rate
  market_risk_premium: 0.065 # 6.5% equity risk premium
  beta: 1.5 # Company beta
  terminal_growth_rate: 0.025 # 2.5% terminal growth

# Projection assumptions
projection_assumptions:
  revenue_growth_rates: [0.10, 0.08, 0.06, 0.05, 0.04]
  operating_margin: [0.30, 0.30, 0.29, 0.28, 0.27]
  capex_percent: [0.05, 0.05, 0.04, 0.04, 0.04]
```

## 🧪 Testing

Run the comprehensive test suite:

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python tests/test_dcf.py

# Run with coverage report
python -m pytest tests/ --cov=src --cov-report=html
```

### Test Coverage

The project includes extensive unit tests covering:

- ✅ DCF mathematical accuracy
- ✅ WACC calculation correctness
- ✅ NPV and terminal value formulas
- ✅ Sensitivity analysis algorithms
- ✅ Data validation and edge cases
- ✅ Statement linking integrity

## 📋 Configuration

### Settings File Structure

The `config/settings.yaml` file controls all aspects of the analysis:

```yaml
# API Configuration
api:
  default_source: "yfinance" # or "alpha_vantage", "placeholder"
  alpha_vantage:
    api_key: null # Your API key here

# DCF Assumptions
dcf_assumptions:
  risk_free_rate: 0.025
  market_risk_premium: 0.06
  beta: 1.2
  terminal_growth_rate: 0.025

# Projection Assumptions
projection_assumptions:
  projection_years: 5
  revenue_growth_rates: [0.05, 0.04, 0.03, 0.03, 0.02]
  operating_margin: [0.25, 0.25, 0.24, 0.24, 0.23]

# Sensitivity Analysis
sensitivity:
  monte_carlo:
    num_simulations: 1000
    parameter_distributions:
      wacc:
        distribution: "normal"
        mean: 0.10
        std: 0.015
```

### Environment Variables

Set these environment variables for enhanced functionality:

```bash
# API Keys
export ALPHA_VANTAGE_API_KEY="your_api_key_here"

# Logging
export DCF_LOG_LEVEL="INFO"  # DEBUG, INFO, WARNING, ERROR

# Performance
export DCF_USE_PARALLEL="true"
export DCF_MAX_WORKERS="4"
```

## 📊 Output Formats

### Excel Workbook

The generated Excel file contains multiple professionally formatted tabs:

1. **Executive Summary** - Key metrics and valuation results
2. **Assumptions** - All input assumptions and parameters
3. **Historical** - Historical financial statements (3-5 years)
4. **Projections** - Forecasted financial statements
5. **DCF Valuation** - Complete DCF calculation breakdown
6. **Sensitivity** - Sensitivity analysis tables and scenarios
7. **Charts** - Key financial metrics and trends

### Interactive Charts

HTML-based interactive visualizations include:

- **Historical Analysis** - Revenue, margins, cash flow trends
- **Projection Comparison** - Historical vs. projected metrics
- **DCF Waterfall** - Valuation component breakdown
- **Sensitivity Heatmap** - Two-way sensitivity analysis
- **Monte Carlo Distribution** - Risk analysis results
- **Comprehensive Dashboard** - All-in-one financial overview

### Text Reports

Detailed text reports provide:

- **DCF Valuation Report** - Complete valuation breakdown
- **Sensitivity Report** - Risk analysis summary
- **Data Quality Report** - Data completeness assessment
- **Projection Summary** - Key projection metrics

## 🔧 Customization

### Adding New Data Sources

Extend the `DataFetcher` class in `src/data_fetch.py`:

```python
def _fetch_custom_source_data(self, ticker: str, years: int) -> FinancialData:
    # Implement your custom data source
    # Return FinancialData object
    pass
```

### Custom Valuation Models

Extend the `DCFValuation` class for specialized calculations:

```python
class CustomDCFValuation(DCFValuation):
    def calculate_sector_specific_dcf(self, projections, assumptions):
        # Implement sector-specific adjustments
        pass
```

### New Chart Types

Add visualizations in `src/visualize.py`:

```python
def create_custom_analysis_chart(self, data, output_path):
    # Create custom Plotly visualization
    pass
```

## 🐛 Troubleshooting

### Common Issues

**1. API Rate Limits**

```
Error: API rate limit exceeded
Solution: Use placeholder data or get premium API key
```

**2. Missing Dependencies**

```
Error: ModuleNotFoundError: No module named 'yfinance'
Solution: pip install -r requirements.txt
```

**3. Data Quality Issues**

```
Warning: Data quality score below threshold
Solution: Check data sources or adjust quality settings in config
```

**4. Excel Export Errors**

```
Error: Permission denied when writing Excel file
Solution: Close Excel file if open, check file permissions
```

### Debug Mode

Enable debug logging for detailed troubleshooting:

```bash
python main.py --ticker AAPL --verbose
```

Or set in configuration:

```yaml
logging:
  level: "DEBUG"
```

## 🤝 Contributing

### Development Setup

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Install development dependencies: `pip install -r requirements.txt`
4. Make changes and add tests
5. Run tests: `python -m pytest tests/`
6. Submit a pull request

### Code Style

The project follows these standards:

- **PEP 8** for Python code style
- **Type hints** for all function parameters and returns
- **Docstrings** for all classes and methods
- **Unit tests** for all new functionality

### Testing Guidelines

- Write tests for all new features
- Maintain >90% code coverage
- Include edge cases and error handling tests
- Use descriptive test names and docstrings

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Yahoo Finance** for providing free financial data API
- **Alpha Vantage** for premium financial data services
- **Plotly** for interactive visualization capabilities
- **OpenPyXL** for Excel file manipulation
- **Pandas** for powerful data analysis tools

## 📞 Support

For questions, issues, or feature requests:

1. **Check the documentation** in this README
2. **Search existing issues** in the repository
3. **Create a new issue** with detailed description
4. **Join discussions** in the project community

## 🔮 Future Enhancements

Planned features for future releases:

- **🤖 Machine Learning Projections** - AI-powered forecasting
- **🌐 Real-time Data Integration** - Live market data feeds
- **📱 Web Dashboard** - Browser-based analysis interface
- **🔄 Automated Updates** - Scheduled model refreshes
- **🏢 Multi-company Analysis** - Comparative valuation tools
- **📊 Alternative Valuation Models** - DDM, Asset-based, Market multiples

---

**Built with ❤️ for financial professionals and investment analysts**

_This project provides institutional-quality financial modeling capabilities in an open-source Python framework._
