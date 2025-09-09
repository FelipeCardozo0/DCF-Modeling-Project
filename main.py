#!/usr/bin/env python3
"""
DCF Modeling Project - Main Pipeline

This is the main entry point that orchestrates the entire DCF modeling process:
1. Data fetching and cleaning
2. 3-statement model linking
3. Financial projections
4. DCF valuation
5. Sensitivity analysis
6. Excel export and visualization

Usage:
    python main.py --ticker AAPL --years 5
    python main.py --config config/custom_settings.yaml
    python main.py --help
"""

from src.visualize import Visualizer
from src.excel_export import ExcelExporter
from src.sensitivity import SensitivityAnalysis, create_standard_scenarios
from src.dcf import DCFValuation, DCFAssumptions
from src.projections import ProjectionEngine, ProjectionAssumptions
from src.statement_linker import StatementLinker
from src.data_clean import DataCleaner
from src.data_fetch import DataFetcher
import argparse
import logging
import sys
import os
from pathlib import Path
from typing import Dict, Any, Optional
import yaml
from datetime import datetime

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))


# Configure logging

def setup_logging(config: Dict[str, Any]) -> None:
    """Setup logging configuration"""

    log_config = config.get('logging', {})
    log_level = getattr(logging, log_config.get('level', 'INFO').upper())
    log_format = log_config.get(
        'format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Create logs directory if it doesn't exist
    log_file = log_config.get('file_output', 'logs/dcf_modeling.log')
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    # Configure logging
    handlers = []

    # File handler
    if log_file:
        handlers.append(logging.FileHandler(log_file))

    # Console handler
    if log_config.get('console_output', True):
        handlers.append(logging.StreamHandler())

    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=handlers
    )


def load_config(config_path: str = "config/settings.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""

    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        print(f"Configuration file not found: {config_path}")
        print("Using default configuration...")
        return {}
    except yaml.YAMLError as e:
        print(f"Error parsing configuration file: {e}")
        print("Using default configuration...")
        return {}


def create_projection_assumptions_from_config(config: Dict[str, Any]) -> ProjectionAssumptions:
    """Create ProjectionAssumptions from configuration"""

    proj_config = config.get('projection_assumptions', {})

    return ProjectionAssumptions(
        revenue_growth_rates=proj_config.get(
            'revenue_growth_rates', [0.05, 0.04, 0.03, 0.03, 0.02]),
        gross_margin=proj_config.get(
            'gross_margin', [0.65, 0.65, 0.64, 0.64, 0.63]),
        operating_margin=proj_config.get(
            'operating_margin', [0.25, 0.25, 0.24, 0.24, 0.23]),
        tax_rate=proj_config.get('tax_rate', [0.21, 0.21, 0.21, 0.21, 0.21]),
        capex_percent=proj_config.get(
            'capex_percent', [0.04, 0.04, 0.04, 0.04, 0.04]),
        rd_percent=proj_config.get(
            'rd_percent', [0.12, 0.12, 0.11, 0.11, 0.10]),
        accounts_receivable_days=proj_config.get(
            'accounts_receivable_days', [45, 45, 44, 44, 43]),
        inventory_days=proj_config.get('inventory_days', [30, 30, 29, 29, 28]),
        accounts_payable_days=proj_config.get(
            'accounts_payable_days', [35, 35, 36, 36, 37]),
        target_debt_to_equity=proj_config.get('target_debt_to_equity', 0.3),
        dividend_payout_ratio=proj_config.get(
            'dividend_payout_ratio', [0.25, 0.25, 0.25, 0.25, 0.25]),
        depreciation_percent=proj_config.get(
            'depreciation_percent', [0.05, 0.05, 0.05, 0.05, 0.05]),
        share_buyback_percent=proj_config.get(
            'share_buyback_percent', [0.02, 0.02, 0.02, 0.02, 0.02]),
        terminal_growth_rate=proj_config.get('terminal_growth_rate', 0.025),
        projection_years=proj_config.get('projection_years', 5)
    )


def create_dcf_assumptions_from_config(config: Dict[str, Any]) -> DCFAssumptions:
    """Create DCFAssumptions from configuration"""

    dcf_config = config.get('dcf_assumptions', {})

    return DCFAssumptions(
        risk_free_rate=dcf_config.get('risk_free_rate', 0.025),
        market_risk_premium=dcf_config.get('market_risk_premium', 0.06),
        beta=dcf_config.get('beta', 1.2),
        cost_of_debt=dcf_config.get('cost_of_debt', 0.04),
        tax_rate=dcf_config.get('tax_rate', 0.21),
        target_debt_ratio=dcf_config.get('target_debt_ratio', 0.20),
        terminal_growth_rate=dcf_config.get('terminal_growth_rate', 0.025),
        cash_adjustment=dcf_config.get('cash_adjustment', 0.0),
        debt_adjustment=dcf_config.get('debt_adjustment', 0.0),
        minority_interest=dcf_config.get('minority_interest', 0.0)
    )


def run_dcf_pipeline(ticker: str, years: int, config: Dict[str, Any],
                     output_dir: str = "output") -> Dict[str, Any]:
    """
    Run the complete DCF modeling pipeline

    Args:
        ticker: Stock ticker symbol
        years: Number of historical years to fetch
        config: Configuration dictionary
        output_dir: Output directory for results

    Returns:
        Dictionary containing all results
    """

    logger = logging.getLogger(__name__)
    logger.info(f"Starting DCF modeling pipeline for {ticker}")

    # Create output directories
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/charts", exist_ok=True)
    os.makedirs(f"{output_dir}/reports", exist_ok=True)

    results = {}

    try:
        # Step 1: Data Fetching
        logger.info("Step 1: Fetching financial data")
        api_config = config.get('api', {})
        data_source = api_config.get('default_source', 'placeholder')
        api_key = api_config.get('alpha_vantage', {}).get('api_key')

        fetcher = DataFetcher(api_key=api_key, data_source=data_source)
        raw_data = fetcher.fetch_company_data(ticker, years=years)

        # Save raw data
        fetcher.save_raw_data(raw_data, f"{output_dir}/raw_data")
        results['raw_data'] = raw_data

        # Step 2: Data Cleaning
        logger.info("Step 2: Cleaning and standardizing data")
        cleaner = DataCleaner()
        clean_data = cleaner.clean_financial_data(
            raw_data, data_source=data_source)

        # Export cleaning report
        cleaner.export_cleaning_report(
            clean_data, f"{output_dir}/reports/cleaning_report.txt")
        results['clean_data'] = clean_data

        # Data quality check
        min_quality = config.get('data_quality', {}).get(
            'min_quality_score', 0.7)
        if clean_data.data_quality_score < min_quality:
            logger.warning(
                f"Data quality score ({clean_data.data_quality_score:.2%}) below threshold ({min_quality:.2%})")

        # Step 3: Statement Linking
        logger.info("Step 3: Creating 3-statement linked model")
        linker = StatementLinker()
        historical_data = linker.create_linked_model(clean_data)

        # Generate linking report
        linker.generate_linking_report(
            historical_data, f"{output_dir}/reports/linking_report.txt")

        # Validate model integrity
        integrity_passed = linker.validate_model_integrity(historical_data)
        if not integrity_passed:
            logger.warning("Statement linking integrity checks failed")

        results['historical_data'] = historical_data

        # Step 4: Financial Projections
        logger.info("Step 4: Generating financial projections")
        projection_assumptions = create_projection_assumptions_from_config(
            config)
        projection_engine = ProjectionEngine()
        projections = projection_engine.project_statements(
            historical_data, projection_assumptions)

        # Generate projection summary
        projection_engine.generate_projection_summary(
            projections, f"{output_dir}/reports/projection_summary.txt")
        results['projections'] = projections

        # Step 5: DCF Valuation
        logger.info("Step 5: Performing DCF valuation")
        dcf_assumptions = create_dcf_assumptions_from_config(config)
        dcf_engine = DCFValuation()
        dcf_results = dcf_engine.calculate_dcf_valuation(
            projections, dcf_assumptions)

        # Generate DCF report
        dcf_engine.generate_dcf_report(
            dcf_results, f"{output_dir}/reports/dcf_valuation_report.txt")
        results['dcf_results'] = dcf_results

        # Step 6: Sensitivity Analysis (if enabled)
        sensitivity_results = {}
        if config.get('features', {}).get('enable_sensitivity_analysis', True):
            logger.info("Step 6: Performing sensitivity analysis")
            sensitivity_analyzer = SensitivityAnalysis()

            # One-way sensitivity
            sens_config = config.get('sensitivity', {})
            wacc_sensitivity = sensitivity_analyzer.one_way_sensitivity(
                projections, dcf_assumptions, 'wacc',
                sens_config.get('wacc_range', [0.08, 0.09, 0.10, 0.11, 0.12])
            )
            sensitivity_results['one_way'] = {'wacc': wacc_sensitivity}

            # Two-way sensitivity
            two_way_results = sensitivity_analyzer.two_way_sensitivity(
                projections, dcf_assumptions,
                'wacc', sens_config.get('wacc_range', [0.08, 0.10, 0.12]),
                'terminal_growth_rate', sens_config.get(
                    'terminal_growth_range', [0.015, 0.025, 0.035])
            )
            sensitivity_results['two_way'] = {
                'wacc_vs_terminal_growth': two_way_results}

            # Scenario analysis
            scenarios = create_standard_scenarios()
            scenario_results = sensitivity_analyzer.scenario_analysis(
                projections, dcf_assumptions, scenarios)
            sensitivity_results['scenarios'] = scenario_results

            # Monte Carlo simulation (if enabled)
            if config.get('features', {}).get('enable_monte_carlo', True):
                mc_config = sens_config.get('monte_carlo', {})
                parameter_distributions = mc_config.get('parameter_distributions', {
                    'wacc': {'distribution': 'normal', 'mean': 0.10, 'std': 0.015, 'min_value': 0.05, 'max_value': 0.20}
                })

                mc_results = sensitivity_analyzer.monte_carlo_simulation(
                    projections, dcf_assumptions, parameter_distributions,
                    num_simulations=mc_config.get('num_simulations', 1000),
                    random_seed=mc_config.get('random_seed', 42)
                )
                sensitivity_results['monte_carlo'] = mc_results

            # Generate sensitivity report
            sensitivity_analyzer.generate_sensitivity_report(
                sensitivity_results, f"{output_dir}/reports/sensitivity_report.txt"
            )

            results['sensitivity_results'] = sensitivity_results

        # Step 7: Excel Export (if enabled)
        if config.get('features', {}).get('enable_excel_export', True):
            logger.info("Step 7: Exporting to Excel")
            exporter = ExcelExporter()
            excel_path = f"{output_dir}/{config.get('output', {}).get('excel_output', 'DCF_Model.xlsx')}"
            exporter.export_full_model(
                historical_data, projections, dcf_results, excel_path)

        # Step 8: Chart Generation (if enabled)
        if config.get('features', {}).get('enable_chart_generation', True):
            logger.info("Step 8: Generating visualizations")
            chart_style = config.get('output', {}).get(
                'chart_style', 'professional')
            visualizer = Visualizer(style=chart_style)

            charts_dir = f"{output_dir}/charts"
            visualizer.export_all_charts(
                historical_data, projections, dcf_results,
                sensitivity_results if 'sensitivity_results' in results else None,
                charts_dir
            )

        # Summary
        logger.info("DCF modeling pipeline completed successfully")
        logger.info(f"Results saved to: {output_dir}")
        logger.info(f"Share price valuation: ${dcf_results.share_price:.2f}")
        logger.info(f"Enterprise value: ${dcf_results.enterprise_value:,.0f}")

        return results

    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}", exc_info=True)
        raise


def print_summary(results: Dict[str, Any]) -> None:
    """Print executive summary of results"""

    print("\n" + "="*60)
    print("DCF MODELING RESULTS SUMMARY")
    print("="*60)

    if 'dcf_results' in results:
        dcf_results = results['dcf_results']
        print(f"Company: {dcf_results.ticker}")
        print(
            f"Valuation Date: {dcf_results.valuation_date.strftime('%Y-%m-%d')}")
        print(f"Currency: {dcf_results.currency}")
        print()

        print("VALUATION RESULTS:")
        print(f"  Share Price: ${dcf_results.share_price:.2f}")
        print(f"  Enterprise Value: ${dcf_results.enterprise_value:,.0f}")
        print(f"  Equity Value: ${dcf_results.equity_value:,.0f}")
        print(f"  WACC: {dcf_results.wacc:.2%}")
        print()

        print("DCF COMPONENTS:")
        print(f"  PV of Forecast FCF: ${dcf_results.pv_forecast_fcf:,.0f}")
        print(f"  PV of Terminal Value: ${dcf_results.pv_terminal_value:,.0f}")
        print(
            f"  Terminal Value %: {dcf_results.pv_terminal_value/dcf_results.enterprise_value:.1%}")
        print()

    if 'clean_data' in results:
        clean_data = results['clean_data']
        print("DATA QUALITY:")
        print(f"  Data Quality Score: {clean_data.data_quality_score:.1%}")
        print(f"  Cleaning Notes: {len(clean_data.cleaning_notes)} items")
        print()

    if 'sensitivity_results' in results and 'monte_carlo' in results['sensitivity_results']:
        mc_results = results['sensitivity_results']['monte_carlo']
        print("MONTE CARLO SIMULATION:")
        print(f"  Mean Price: ${mc_results.mean_price:.2f}")
        print(
            f"  95% Confidence Interval: ${mc_results.percentiles[5]:.2f} - ${mc_results.percentiles[95]:.2f}")
        print(
            f"  Probability Above Base: {mc_results.probability_above_base:.1%}")
        print()

    print("="*60)


def main():
    """Main entry point"""

    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description='DCF Modeling Project - Professional Financial Valuation')
    parser.add_argument('--ticker', '-t', type=str, required=True,
                        help='Stock ticker symbol (e.g., AAPL, MSFT)')
    parser.add_argument('--years', '-y', type=int, default=5,
                        help='Number of historical years to fetch (default: 5)')
    parser.add_argument('--config', '-c', type=str, default='config/settings.yaml',
                        help='Path to configuration file (default: config/settings.yaml)')
    parser.add_argument('--output', '-o', type=str, default='output',
                        help='Output directory for results (default: output)')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Enable verbose logging')
    parser.add_argument('--no-charts', action='store_true',
                        help='Disable chart generation')
    parser.add_argument('--no-excel', action='store_true',
                        help='Disable Excel export')
    parser.add_argument('--no-sensitivity', action='store_true',
                        help='Disable sensitivity analysis')

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Override config with command line arguments
    if args.verbose:
        config.setdefault('logging', {})['level'] = 'DEBUG'

    if args.no_charts:
        config.setdefault('features', {})['enable_chart_generation'] = False

    if args.no_excel:
        config.setdefault('features', {})['enable_excel_export'] = False

    if args.no_sensitivity:
        config.setdefault('features', {})[
            'enable_sensitivity_analysis'] = False

    # Setup logging
    setup_logging(config)

    # Run pipeline
    try:
        results = run_dcf_pipeline(
            args.ticker, args.years, config, args.output)
        print_summary(results)

        print(f"\n✅ DCF modeling completed successfully!")
        print(f"📁 Results saved to: {args.output}")
        print(
            f"📊 Excel model: {args.output}/{config.get('output', {}).get('excel_output', 'DCF_Model.xlsx')}")
        print(f"📈 Charts: {args.output}/charts/")
        print(f"📄 Reports: {args.output}/reports/")

    except KeyboardInterrupt:
        print("\n❌ Process interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
