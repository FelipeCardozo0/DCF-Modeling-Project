"""
Sensitivity Analysis Module

Performs comprehensive sensitivity analysis on DCF valuations and financial projections.
Includes scenario analysis, Monte Carlo simulations, and stress testing.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from datetime import datetime
from dataclasses import dataclass, field
import scipy.stats as stats
from itertools import product

from .projections import ProjectedStatements, ProjectionAssumptions
from .dcf import DCFResults, DCFAssumptions, DCFValuation

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ScenarioDefinition:
    """Definition of a scenario with modified assumptions"""
    name: str
    description: str
    projection_modifications: Dict[str, Any] = field(default_factory=dict)
    dcf_modifications: Dict[str, Any] = field(default_factory=dict)
    probability: Optional[float] = None


@dataclass
class SensitivityResults:
    """Results from sensitivity analysis"""
    base_case_price: float
    parameter_name: str
    parameter_values: List[float]
    resulting_prices: List[float]
    price_changes: List[float]  # Absolute change from base case
    price_changes_pct: List[float]  # Percentage change from base case
    elasticity: float  # Price elasticity to parameter changes


@dataclass
class TwoWaySensitivityResults:
    """Results from two-way sensitivity analysis"""
    base_case_price: float
    param1_name: str
    param1_values: List[float]
    param2_name: str
    param2_values: List[float]
    price_matrix: np.ndarray  # 2D array of prices
    sensitivity_df: pd.DataFrame  # DataFrame version for easy viewing


@dataclass
class MonteCarloResults:
    """Results from Monte Carlo simulation"""
    base_case_price: float
    simulation_prices: List[float]
    mean_price: float
    median_price: float
    std_price: float
    percentiles: Dict[int, float]  # e.g., {5: 45.2, 95: 67.8}
    probability_above_base: float
    var_95: float  # Value at Risk (95% confidence)
    scenario_parameters: pd.DataFrame  # Parameters used in each scenario


class SensitivityAnalysis:
    """
    Comprehensive sensitivity analysis for DCF valuations.
    Supports one-way, two-way, scenario, and Monte Carlo analysis.
    """

    def __init__(self):
        """Initialize sensitivity analysis engine"""
        self.dcf_engine = DCFValuation()

    def one_way_sensitivity(self, base_projections: ProjectedStatements,
                            base_dcf_assumptions: DCFAssumptions,
                            parameter_name: str,
                            parameter_range: List[float],
                            parameter_type: str = 'dcf') -> SensitivityResults:
        """
        Perform one-way sensitivity analysis on a single parameter

        Args:
            base_projections: Base case projections
            base_dcf_assumptions: Base case DCF assumptions
            parameter_name: Name of parameter to vary
            parameter_range: List of values to test for the parameter
            parameter_type: 'dcf' for DCF assumptions, 'projection' for projection assumptions

        Returns:
            SensitivityResults with analysis results
        """
        logger.info(
            f"Performing one-way sensitivity analysis on {parameter_name}")

        # Calculate base case
        base_dcf_results = self.dcf_engine.calculate_dcf_valuation(
            base_projections, base_dcf_assumptions)
        base_price = base_dcf_results.share_price

        resulting_prices = []

        for param_value in parameter_range:
            try:
                if parameter_type == 'dcf':
                    # Modify DCF assumptions
                    modified_dcf_assumptions = self._modify_dcf_assumptions(
                        base_dcf_assumptions, parameter_name, param_value
                    )
                    dcf_results = self.dcf_engine.calculate_dcf_valuation(
                        base_projections, modified_dcf_assumptions
                    )
                    resulting_prices.append(dcf_results.share_price)

                elif parameter_type == 'projection':
                    # Modify projection assumptions and recalculate projections
                    modified_proj_assumptions = self._modify_projection_assumptions(
                        base_projections.assumptions, parameter_name, param_value
                    )
                    # Note: In a full implementation, you'd need to recalculate projections
                    # For now, we'll estimate the impact
                    estimated_price = self._estimate_projection_impact(
                        base_price, parameter_name, param_value, base_projections.assumptions
                    )
                    resulting_prices.append(estimated_price)

            except Exception as e:
                logger.warning(
                    f"Failed to calculate sensitivity for {parameter_name}={param_value}: {e}")
                resulting_prices.append(np.nan)

        # Calculate changes and elasticity
        price_changes = [price - base_price for price in resulting_prices]
        price_changes_pct = [(price / base_price - 1) *
                             100 for price in resulting_prices]

        # Calculate elasticity (% change in price / % change in parameter)
        if len(parameter_range) >= 2:
            param_change_pct = (
                parameter_range[-1] / parameter_range[0] - 1) * 100
            price_change_pct_range = price_changes_pct[-1] - \
                price_changes_pct[0]
            elasticity = price_change_pct_range / \
                param_change_pct if param_change_pct != 0 else 0
        else:
            elasticity = 0

        return SensitivityResults(
            base_case_price=base_price,
            parameter_name=parameter_name,
            parameter_values=parameter_range,
            resulting_prices=resulting_prices,
            price_changes=price_changes,
            price_changes_pct=price_changes_pct,
            elasticity=elasticity
        )

    def two_way_sensitivity(self, base_projections: ProjectedStatements,
                            base_dcf_assumptions: DCFAssumptions,
                            param1_name: str, param1_range: List[float],
                            param2_name: str, param2_range: List[float],
                            param1_type: str = 'dcf', param2_type: str = 'dcf') -> TwoWaySensitivityResults:
        """
        Perform two-way sensitivity analysis (e.g., WACC vs Terminal Growth)

        Args:
            base_projections: Base case projections
            base_dcf_assumptions: Base case DCF assumptions
            param1_name: First parameter name
            param1_range: Range of values for first parameter
            param2_name: Second parameter name
            param2_range: Range of values for second parameter
            param1_type: Type of first parameter ('dcf' or 'projection')
            param2_type: Type of second parameter ('dcf' or 'projection')

        Returns:
            TwoWaySensitivityResults with 2D sensitivity matrix
        """
        logger.info(
            f"Performing two-way sensitivity: {param1_name} vs {param2_name}")

        # Calculate base case
        base_dcf_results = self.dcf_engine.calculate_dcf_valuation(
            base_projections, base_dcf_assumptions)
        base_price = base_dcf_results.share_price

        # Initialize results matrix
        price_matrix = np.zeros((len(param1_range), len(param2_range)))

        for i, param1_value in enumerate(param1_range):
            for j, param2_value in enumerate(param2_range):
                try:
                    # Start with base assumptions
                    modified_dcf_assumptions = base_dcf_assumptions
                    modified_projections = base_projections

                    # Apply first parameter modification
                    if param1_type == 'dcf':
                        modified_dcf_assumptions = self._modify_dcf_assumptions(
                            modified_dcf_assumptions, param1_name, param1_value
                        )
                    else:
                        # For projection parameters, we'll estimate impact
                        pass

                    # Apply second parameter modification
                    if param2_type == 'dcf':
                        modified_dcf_assumptions = self._modify_dcf_assumptions(
                            modified_dcf_assumptions, param2_name, param2_value
                        )
                    else:
                        # For projection parameters, we'll estimate impact
                        pass

                    # Calculate DCF with modified assumptions
                    dcf_results = self.dcf_engine.calculate_dcf_valuation(
                        modified_projections, modified_dcf_assumptions
                    )
                    price_matrix[i, j] = dcf_results.share_price

                except Exception as e:
                    logger.warning(
                        f"Failed calculation for {param1_name}={param1_value}, {param2_name}={param2_value}: {e}")
                    price_matrix[i, j] = np.nan

        # Create DataFrame for easy viewing
        sensitivity_df = pd.DataFrame(
            price_matrix,
            index=[f"{param1_value:.2%}" if 'rate' in param1_name.lower() else f"{param1_value:.2f}"
                   for param1_value in param1_range],
            columns=[f"{param2_value:.2%}" if 'rate' in param2_name.lower() else f"{param2_value:.2f}"
                     for param2_value in param2_range]
        )

        return TwoWaySensitivityResults(
            base_case_price=base_price,
            param1_name=param1_name,
            param1_values=param1_range,
            param2_name=param2_name,
            param2_values=param2_range,
            price_matrix=price_matrix,
            sensitivity_df=sensitivity_df
        )

    def scenario_analysis(self, base_projections: ProjectedStatements,
                          base_dcf_assumptions: DCFAssumptions,
                          scenarios: List[ScenarioDefinition]) -> pd.DataFrame:
        """
        Perform scenario analysis with predefined scenarios

        Args:
            base_projections: Base case projections
            base_dcf_assumptions: Base case DCF assumptions
            scenarios: List of scenario definitions

        Returns:
            DataFrame with scenario results
        """
        logger.info(
            f"Performing scenario analysis with {len(scenarios)} scenarios")

        # Calculate base case
        base_dcf_results = self.dcf_engine.calculate_dcf_valuation(
            base_projections, base_dcf_assumptions)

        results = []

        # Add base case
        results.append({
            'scenario': 'Base Case',
            'description': 'Base case assumptions',
            'share_price': base_dcf_results.share_price,
            'enterprise_value': base_dcf_results.enterprise_value,
            'wacc': base_dcf_results.wacc,
            'terminal_growth': base_dcf_results.dcf_assumptions.terminal_growth_rate,
            'price_vs_base': 0.0,
            'price_vs_base_pct': 0.0,
            'probability': None
        })

        for scenario in scenarios:
            try:
                # Apply scenario modifications
                modified_dcf_assumptions = base_dcf_assumptions

                # Apply DCF modifications
                for param_name, param_value in scenario.dcf_modifications.items():
                    modified_dcf_assumptions = self._modify_dcf_assumptions(
                        modified_dcf_assumptions, param_name, param_value
                    )

                # Calculate scenario results
                scenario_results = self.dcf_engine.calculate_dcf_valuation(
                    base_projections, modified_dcf_assumptions
                )

                price_vs_base = scenario_results.share_price - base_dcf_results.share_price
                price_vs_base_pct = (
                    scenario_results.share_price / base_dcf_results.share_price - 1) * 100

                results.append({
                    'scenario': scenario.name,
                    'description': scenario.description,
                    'share_price': scenario_results.share_price,
                    'enterprise_value': scenario_results.enterprise_value,
                    'wacc': scenario_results.wacc,
                    'terminal_growth': scenario_results.dcf_assumptions.terminal_growth_rate,
                    'price_vs_base': price_vs_base,
                    'price_vs_base_pct': price_vs_base_pct,
                    'probability': scenario.probability
                })

            except Exception as e:
                logger.error(
                    f"Failed to calculate scenario '{scenario.name}': {e}")
                continue

        return pd.DataFrame(results)

    def monte_carlo_simulation(self, base_projections: ProjectedStatements,
                               base_dcf_assumptions: DCFAssumptions,
                               parameter_distributions: Dict[str, Dict[str, float]],
                               num_simulations: int = 1000,
                               random_seed: Optional[int] = None) -> MonteCarloResults:
        """
        Perform Monte Carlo simulation on DCF valuation

        Args:
            base_projections: Base case projections
            base_dcf_assumptions: Base case DCF assumptions
            parameter_distributions: Dictionary defining parameter distributions
                e.g., {'wacc': {'distribution': 'normal', 'mean': 0.10, 'std': 0.02}}
            num_simulations: Number of Monte Carlo iterations
            random_seed: Random seed for reproducibility

        Returns:
            MonteCarloResults with simulation statistics
        """
        logger.info(
            f"Running Monte Carlo simulation with {num_simulations} iterations")

        if random_seed:
            np.random.seed(random_seed)

        # Calculate base case
        base_dcf_results = self.dcf_engine.calculate_dcf_valuation(
            base_projections, base_dcf_assumptions)
        base_price = base_dcf_results.share_price

        simulation_prices = []
        scenario_parameters = []

        for i in range(num_simulations):
            try:
                # Generate random parameters
                modified_dcf_assumptions = base_dcf_assumptions
                sim_params = {'iteration': i + 1}

                for param_name, distribution_params in parameter_distributions.items():
                    dist_type = distribution_params.get(
                        'distribution', 'normal')

                    if dist_type == 'normal':
                        mean = distribution_params['mean']
                        std = distribution_params['std']
                        random_value = np.random.normal(mean, std)
                    elif dist_type == 'uniform':
                        low = distribution_params['low']
                        high = distribution_params['high']
                        random_value = np.random.uniform(low, high)
                    elif dist_type == 'triangular':
                        low = distribution_params['low']
                        mode = distribution_params['mode']
                        high = distribution_params['high']
                        random_value = np.random.triangular(low, mode, high)
                    else:
                        logger.warning(
                            f"Unknown distribution type: {dist_type}")
                        continue

                    # Apply bounds if specified
                    if 'min_value' in distribution_params:
                        random_value = max(
                            random_value, distribution_params['min_value'])
                    if 'max_value' in distribution_params:
                        random_value = min(
                            random_value, distribution_params['max_value'])

                    # Modify assumptions
                    modified_dcf_assumptions = self._modify_dcf_assumptions(
                        modified_dcf_assumptions, param_name, random_value
                    )
                    sim_params[param_name] = random_value

                # Calculate DCF for this iteration
                dcf_results = self.dcf_engine.calculate_dcf_valuation(
                    base_projections, modified_dcf_assumptions
                )

                simulation_prices.append(dcf_results.share_price)
                sim_params['share_price'] = dcf_results.share_price
                scenario_parameters.append(sim_params)

            except Exception as e:
                logger.warning(f"Simulation iteration {i+1} failed: {e}")
                continue

        # Calculate statistics
        simulation_prices = np.array(simulation_prices)
        mean_price = np.mean(simulation_prices)
        median_price = np.median(simulation_prices)
        std_price = np.std(simulation_prices)

        # Calculate percentiles
        percentiles = {}
        for p in [5, 10, 25, 75, 90, 95]:
            percentiles[p] = np.percentile(simulation_prices, p)

        # Probability of exceeding base case
        probability_above_base = np.sum(
            simulation_prices > base_price) / len(simulation_prices)

        # Value at Risk (95% confidence - 5th percentile)
        var_95 = percentiles[5]

        return MonteCarloResults(
            base_case_price=base_price,
            simulation_prices=simulation_prices.tolist(),
            mean_price=mean_price,
            median_price=median_price,
            std_price=std_price,
            percentiles=percentiles,
            probability_above_base=probability_above_base,
            var_95=var_95,
            scenario_parameters=pd.DataFrame(scenario_parameters)
        )

    def stress_test_analysis(self, base_projections: ProjectedStatements,
                             base_dcf_assumptions: DCFAssumptions,
                             stress_scenarios: Dict[str, Dict[str, float]]) -> pd.DataFrame:
        """
        Perform stress testing with extreme scenarios

        Args:
            base_projections: Base case projections
            base_dcf_assumptions: Base case DCF assumptions
            stress_scenarios: Dictionary of stress test scenarios
                e.g., {'recession': {'revenue_growth': -0.20, 'wacc': 0.15}}

        Returns:
            DataFrame with stress test results
        """
        logger.info(
            f"Performing stress test analysis with {len(stress_scenarios)} scenarios")

        # Calculate base case
        base_dcf_results = self.dcf_engine.calculate_dcf_valuation(
            base_projections, base_dcf_assumptions)

        results = []

        # Add base case
        results.append({
            'scenario': 'Base Case',
            'share_price': base_dcf_results.share_price,
            'price_change': 0.0,
            'price_change_pct': 0.0,
            'downside_risk': 0.0
        })

        for scenario_name, modifications in stress_scenarios.items():
            try:
                # Apply stress modifications
                modified_dcf_assumptions = base_dcf_assumptions

                for param_name, param_value in modifications.items():
                    if param_name in ['wacc', 'terminal_growth_rate', 'beta', 'risk_free_rate', 'cost_of_debt']:
                        modified_dcf_assumptions = self._modify_dcf_assumptions(
                            modified_dcf_assumptions, param_name, param_value
                        )

                # Calculate stress scenario
                stress_results = self.dcf_engine.calculate_dcf_valuation(
                    base_projections, modified_dcf_assumptions
                )

                price_change = stress_results.share_price - base_dcf_results.share_price
                price_change_pct = (
                    stress_results.share_price / base_dcf_results.share_price - 1) * 100
                # Only negative changes
                downside_risk = max(0, -price_change_pct)

                results.append({
                    'scenario': scenario_name,
                    'share_price': stress_results.share_price,
                    'price_change': price_change,
                    'price_change_pct': price_change_pct,
                    'downside_risk': downside_risk
                })

            except Exception as e:
                logger.error(
                    f"Failed to calculate stress scenario '{scenario_name}': {e}")
                continue

        return pd.DataFrame(results)

    def _modify_dcf_assumptions(self, base_assumptions: DCFAssumptions,
                                param_name: str, param_value: float) -> DCFAssumptions:
        """Create modified DCF assumptions with new parameter value"""

        # Create a copy of base assumptions
        modified = DCFAssumptions(
            risk_free_rate=base_assumptions.risk_free_rate,
            market_risk_premium=base_assumptions.market_risk_premium,
            beta=base_assumptions.beta,
            cost_of_debt=base_assumptions.cost_of_debt,
            tax_rate=base_assumptions.tax_rate,
            target_debt_ratio=base_assumptions.target_debt_ratio,
            terminal_growth_rate=base_assumptions.terminal_growth_rate,
            terminal_fcf_margin=base_assumptions.terminal_fcf_margin,
            cash_adjustment=base_assumptions.cash_adjustment,
            debt_adjustment=base_assumptions.debt_adjustment,
            minority_interest=base_assumptions.minority_interest,
            shares_outstanding=base_assumptions.shares_outstanding
        )

        # Modify the specific parameter
        if hasattr(modified, param_name):
            setattr(modified, param_name, param_value)
        else:
            logger.warning(
                f"Parameter {param_name} not found in DCF assumptions")

        return modified

    def _modify_projection_assumptions(self, base_assumptions: ProjectionAssumptions,
                                       param_name: str, param_value: float) -> ProjectionAssumptions:
        """Create modified projection assumptions with new parameter value"""

        # This would create a modified ProjectionAssumptions object
        # For now, we'll return the base assumptions
        # In a full implementation, you'd copy and modify the specific parameter
        return base_assumptions

    def _estimate_projection_impact(self, base_price: float, param_name: str,
                                    param_value: float, base_assumptions: ProjectionAssumptions) -> float:
        """Estimate the impact of projection parameter changes on valuation"""

        # Simple estimation logic - in practice, you'd recalculate projections
        if 'growth' in param_name.lower():
            # Revenue growth impact
            base_growth = np.mean(base_assumptions.revenue_growth_rates)
            growth_impact = (param_value - base_growth) * \
                5  # Simplified multiplier
            return base_price * (1 + growth_impact)

        elif 'margin' in param_name.lower():
            # Margin impact
            base_margin = np.mean(base_assumptions.operating_margin)
            margin_impact = (param_value - base_margin) * \
                10  # Simplified multiplier
            return base_price * (1 + margin_impact)

        else:
            # Default: assume 1% price change per 1% parameter change
            return base_price * (1 + param_value * 0.01)

    def generate_sensitivity_report(self, results: Dict[str, Any],
                                    output_path: str = "data/sensitivity_report.txt") -> None:
        """Generate comprehensive sensitivity analysis report"""

        report_lines = [
            "Sensitivity Analysis Report",
            "=" * 50,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            ""
        ]

        # One-way sensitivity results
        if 'one_way' in results:
            report_lines.extend([
                "ONE-WAY SENSITIVITY ANALYSIS",
                "-" * 35
            ])

            for param_name, sensitivity_result in results['one_way'].items():
                report_lines.extend([
                    f"\nParameter: {param_name}",
                    f"Base Case Price: ${sensitivity_result.base_case_price:.2f}",
                    f"Price Elasticity: {sensitivity_result.elasticity:.2f}",
                    f"Price Range: ${min(sensitivity_result.resulting_prices):.2f} - ${max(sensitivity_result.resulting_prices):.2f}",
                    ""
                ])

        # Two-way sensitivity results
        if 'two_way' in results:
            report_lines.extend([
                "TWO-WAY SENSITIVITY ANALYSIS",
                "-" * 35
            ])

            for analysis_name, two_way_result in results['two_way'].items():
                report_lines.extend([
                    f"\nAnalysis: {analysis_name}",
                    f"Parameters: {two_way_result.param1_name} vs {two_way_result.param2_name}",
                    f"Base Case Price: ${two_way_result.base_case_price:.2f}",
                    f"Price Range: ${np.nanmin(two_way_result.price_matrix):.2f} - ${np.nanmax(two_way_result.price_matrix):.2f}",
                    ""
                ])

        # Monte Carlo results
        if 'monte_carlo' in results:
            mc_result = results['monte_carlo']
            report_lines.extend([
                "MONTE CARLO SIMULATION",
                "-" * 30,
                f"Base Case Price: ${mc_result.base_case_price:.2f}",
                f"Mean Price: ${mc_result.mean_price:.2f}",
                f"Median Price: ${mc_result.median_price:.2f}",
                f"Standard Deviation: ${mc_result.std_price:.2f}",
                f"95% Confidence Interval: ${mc_result.percentiles[5]:.2f} - ${mc_result.percentiles[95]:.2f}",
                f"Probability Above Base: {mc_result.probability_above_base:.1%}",
                f"Value at Risk (95%): ${mc_result.var_95:.2f}",
                ""
            ])

        # Scenario analysis results
        if 'scenarios' in results:
            scenario_df = results['scenarios']
            report_lines.extend([
                "SCENARIO ANALYSIS",
                "-" * 25
            ])

            for _, row in scenario_df.iterrows():
                report_lines.extend([
                    f"\nScenario: {row['scenario']}",
                    f"Share Price: ${row['share_price']:.2f}",
                    f"vs Base: {row['price_vs_base_pct']:+.1f}%",
                    f"Description: {row['description']}"
                ])

        with open(output_path, 'w') as f:
            f.write('\n'.join(report_lines))

        logger.info(f"Sensitivity analysis report saved to {output_path}")


# Predefined scenario definitions
def create_standard_scenarios() -> List[ScenarioDefinition]:
    """Create standard scenario definitions for analysis"""

    scenarios = [
        ScenarioDefinition(
            name="Bull Case",
            description="Optimistic assumptions with higher growth and lower discount rate",
            dcf_modifications={
                'terminal_growth_rate': 0.035,
                'beta': 1.0,
                'market_risk_premium': 0.05
            },
            probability=0.25
        ),

        ScenarioDefinition(
            name="Bear Case",
            description="Conservative assumptions with lower growth and higher discount rate",
            dcf_modifications={
                'terminal_growth_rate': 0.015,
                'beta': 1.5,
                'market_risk_premium': 0.07
            },
            probability=0.25
        ),

        ScenarioDefinition(
            name="Recession",
            description="Economic downturn with high discount rates",
            dcf_modifications={
                'risk_free_rate': 0.015,
                'market_risk_premium': 0.08,
                'beta': 1.8,
                'terminal_growth_rate': 0.010
            },
            probability=0.15
        ),

        ScenarioDefinition(
            name="High Inflation",
            description="High inflation environment",
            dcf_modifications={
                'risk_free_rate': 0.045,
                'terminal_growth_rate': 0.040,
                'cost_of_debt': 0.06
            },
            probability=0.20
        )
    ]

    return scenarios


# Example usage and testing
def main():
    """Example usage of SensitivityAnalysis"""

    from .data_fetch import DataFetcher
    from .data_clean import DataCleaner
    from .statement_linker import StatementLinker
    from .projections import ProjectionEngine, ProjectionAssumptions
    from .dcf import DCFValuation, DCFAssumptions

    # Create sample data pipeline
    fetcher = DataFetcher(data_source="placeholder")
    raw_data = fetcher.fetch_company_data("AMZN", years=3)

    cleaner = DataCleaner()
    clean_data = cleaner.clean_financial_data(raw_data)

    linker = StatementLinker()
    historical_data = linker.create_linked_model(clean_data)

    # Create projections
    projection_assumptions = ProjectionAssumptions()
    projection_engine = ProjectionEngine()
    projections = projection_engine.project_statements(
        historical_data, projection_assumptions)

    # DCF assumptions
    dcf_assumptions = DCFAssumptions()

    # Initialize sensitivity analysis
    sensitivity_analyzer = SensitivityAnalysis()

    # One-way sensitivity analysis
    print("Running one-way sensitivity analysis...")
    wacc_sensitivity = sensitivity_analyzer.one_way_sensitivity(
        projections, dcf_assumptions, 'wacc',
        [0.08, 0.09, 0.10, 0.11, 0.12], 'dcf'
    )

    print(f"WACC sensitivity elasticity: {wacc_sensitivity.elasticity:.2f}")

    # Two-way sensitivity analysis
    print("Running two-way sensitivity analysis...")
    two_way_results = sensitivity_analyzer.two_way_sensitivity(
        projections, dcf_assumptions,
        'wacc', [0.08, 0.10, 0.12],
        'terminal_growth_rate', [0.015, 0.025, 0.035]
    )

    print("Two-way sensitivity results:")
    print(two_way_results.sensitivity_df)

    # Scenario analysis
    print("Running scenario analysis...")
    scenarios = create_standard_scenarios()
    scenario_results = sensitivity_analyzer.scenario_analysis(
        projections, dcf_assumptions, scenarios
    )

    print("Scenario analysis results:")
    print(scenario_results[['scenario', 'share_price', 'price_vs_base_pct']])

    # Monte Carlo simulation
    print("Running Monte Carlo simulation...")
    parameter_distributions = {
        'wacc': {'distribution': 'normal', 'mean': 0.10, 'std': 0.015, 'min_value': 0.05, 'max_value': 0.20},
        'terminal_growth_rate': {'distribution': 'triangular', 'low': 0.015, 'mode': 0.025, 'high': 0.035},
        'beta': {'distribution': 'normal', 'mean': 1.2, 'std': 0.3, 'min_value': 0.5, 'max_value': 2.5}
    }

    mc_results = sensitivity_analyzer.monte_carlo_simulation(
        projections, dcf_assumptions, parameter_distributions,
        num_simulations=1000, random_seed=42
    )

    print(f"Monte Carlo results:")
    print(f"Mean price: ${mc_results.mean_price:.2f}")
    print(
        f"95% Confidence interval: ${mc_results.percentiles[5]:.2f} - ${mc_results.percentiles[95]:.2f}")
    print(f"Probability above base: {mc_results.probability_above_base:.1%}")


if __name__ == "__main__":
    main()
