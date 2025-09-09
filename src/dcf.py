"""
DCF Valuation Module

Implements discounted cash flow valuation with WACC calculation,
terminal value computation, and comprehensive sensitivity analysis.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
import logging
from datetime import datetime
from .projections import ProjectedStatements, ProjectionAssumptions

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class DCFAssumptions:
    """Container for DCF-specific assumptions"""

    # WACC components
    risk_free_rate: float = 0.025  # 10-year Treasury
    market_risk_premium: float = 0.06  # Historical equity risk premium
    beta: float = 1.2  # Company beta

    # Debt assumptions
    cost_of_debt: float = 0.04  # Pre-tax cost of debt
    tax_rate: float = 0.21  # Corporate tax rate
    target_debt_ratio: float = 0.20  # Target debt-to-value ratio

    # Terminal value assumptions
    terminal_growth_rate: float = 0.025  # Long-term GDP growth
    # If None, use last projected year
    terminal_fcf_margin: Optional[float] = None

    # Valuation adjustments
    cash_adjustment: float = 0.0  # Excess cash to add
    debt_adjustment: float = 0.0  # Net debt to subtract
    minority_interest: float = 0.0  # Minority interest to subtract

    # Shares outstanding
    shares_outstanding: Optional[float] = None  # If None, use from projections


@dataclass
class DCFResults:
    """Container for DCF valuation results"""

    # Core valuation metrics
    enterprise_value: float
    equity_value: float
    share_price: float
    shares_outstanding: float

    # DCF components
    pv_forecast_fcf: float  # Present value of forecast free cash flows
    terminal_value: float  # Terminal value
    pv_terminal_value: float  # Present value of terminal value

    # WACC calculation
    wacc: float
    cost_of_equity: float
    after_tax_cost_of_debt: float

    # Supporting data
    forecast_fcf: pd.Series  # Forecast free cash flows
    discount_factors: pd.Series  # Discount factors for each year
    pv_fcf_by_year: pd.Series  # Present value of FCF by year

    # Assumptions used
    dcf_assumptions: DCFAssumptions
    projection_assumptions: ProjectionAssumptions

    # Metadata
    ticker: str
    currency: str
    valuation_date: datetime
    calculation_notes: List[str]


class DCFValuation:
    """
    Implements comprehensive DCF valuation methodology.
    Calculates WACC, discounts free cash flows, and computes terminal value.
    """

    def __init__(self):
        """Initialize DCF valuation engine"""
        pass

    def calculate_dcf_valuation(self, projections: ProjectedStatements,
                                dcf_assumptions: DCFAssumptions) -> DCFResults:
        """
        Perform complete DCF valuation

        Args:
            projections: Projected financial statements
            dcf_assumptions: DCF-specific assumptions

        Returns:
            DCFResults with complete valuation metrics
        """
        logger.info(f"Calculating DCF valuation for {projections.ticker}")

        calculation_notes = []

        # Extract free cash flows from projections
        forecast_fcf = self._extract_free_cash_flows(
            projections, calculation_notes)

        # Calculate WACC
        wacc, cost_of_equity, after_tax_cost_of_debt = self._calculate_wacc(
            dcf_assumptions, calculation_notes
        )

        # Calculate discount factors
        discount_factors = self._calculate_discount_factors(
            forecast_fcf.index, wacc, calculation_notes)

        # Calculate present value of forecast FCFs
        pv_fcf_by_year = forecast_fcf * discount_factors
        pv_forecast_fcf = pv_fcf_by_year.sum()

        # Calculate terminal value
        terminal_value, pv_terminal_value = self._calculate_terminal_value(
            projections, dcf_assumptions, wacc, len(
                forecast_fcf), calculation_notes
        )

        # Calculate enterprise value
        enterprise_value = pv_forecast_fcf + pv_terminal_value

        # Calculate equity value and share price
        equity_value, share_price, shares_outstanding = self._calculate_equity_value(
            enterprise_value, projections, dcf_assumptions, calculation_notes
        )

        calculation_notes.append(
            f"DCF valuation completed: ${share_price:.2f} per share")

        return DCFResults(
            enterprise_value=enterprise_value,
            equity_value=equity_value,
            share_price=share_price,
            shares_outstanding=shares_outstanding,
            pv_forecast_fcf=pv_forecast_fcf,
            terminal_value=terminal_value,
            pv_terminal_value=pv_terminal_value,
            wacc=wacc,
            cost_of_equity=cost_of_equity,
            after_tax_cost_of_debt=after_tax_cost_of_debt,
            forecast_fcf=forecast_fcf,
            discount_factors=discount_factors,
            pv_fcf_by_year=pv_fcf_by_year,
            dcf_assumptions=dcf_assumptions,
            projection_assumptions=projections.assumptions,
            ticker=projections.ticker,
            currency=projections.currency,
            valuation_date=datetime.now(),
            calculation_notes=calculation_notes
        )

    def _extract_free_cash_flows(self, projections: ProjectedStatements,
                                 notes: List[str]) -> pd.Series:
        """Extract free cash flows from projected statements"""

        if 'Free Cash Flow' in projections.cash_flow.columns:
            fcf = projections.cash_flow['Free Cash Flow']
            notes.append(
                f"Extracted {len(fcf)} years of projected free cash flows")
        else:
            # Calculate FCF = Operating Cash Flow - Capital Expenditures
            if all(col in projections.cash_flow.columns for col in ['Operating Cash Flow', 'Capital Expenditures']):
                ocf = projections.cash_flow['Operating Cash Flow']
                # Should be negative
                capex = projections.cash_flow['Capital Expenditures']
                fcf = ocf + capex  # Adding because capex is negative
                notes.append(
                    "Calculated FCF from Operating Cash Flow and CapEx")
            else:
                # Fallback: estimate from net income and assumptions
                net_income = projections.income_statement['Net Income']
                depreciation = projections.income_statement.get(
                    'Depreciation And Amortization', 0)
                revenue = projections.income_statement['Total Revenue']

                # Simple FCF estimate
                estimated_capex = revenue * 0.04  # 4% of revenue
                fcf = net_income + depreciation - estimated_capex
                notes.append(
                    "Estimated FCF from net income, depreciation, and assumed CapEx")

        # Ensure FCF is a Series with proper index
        if isinstance(fcf, pd.DataFrame):
            fcf = fcf.iloc[:, 0]  # Take first column if DataFrame

        # Create year-based index for easier handling
        try:
            fcf.index = [date.year if hasattr(
                date, 'year') else date for date in fcf.index]
        except (AttributeError, TypeError):
            # Index might already be years (integers)
            pass

        return fcf

    def _calculate_wacc(self, assumptions: DCFAssumptions, notes: List[str]) -> Tuple[float, float, float]:
        """Calculate Weighted Average Cost of Capital (WACC)"""

        # Cost of Equity = Risk-free rate + Beta * Market risk premium
        cost_of_equity = assumptions.risk_free_rate + \
            (assumptions.beta * assumptions.market_risk_premium)

        # After-tax cost of debt = Pre-tax cost of debt * (1 - Tax rate)
        after_tax_cost_of_debt = assumptions.cost_of_debt * \
            (1 - assumptions.tax_rate)

        # WACC = (E/V * Cost of Equity) + (D/V * After-tax Cost of Debt)
        # Where E/V = Equity weight, D/V = Debt weight
        equity_weight = 1 - assumptions.target_debt_ratio
        debt_weight = assumptions.target_debt_ratio

        wacc = (equity_weight * cost_of_equity) + \
            (debt_weight * after_tax_cost_of_debt)

        notes.append(f"Calculated WACC: {wacc:.2%}")
        notes.append(f"  Cost of Equity: {cost_of_equity:.2%}")
        notes.append(f"  After-tax Cost of Debt: {after_tax_cost_of_debt:.2%}")
        notes.append(f"  Debt/Value ratio: {debt_weight:.1%}")

        return wacc, cost_of_equity, after_tax_cost_of_debt

    def _calculate_discount_factors(self, fcf_years: pd.Index, wacc: float,
                                    notes: List[str]) -> pd.Series:
        """Calculate discount factors for each projection year"""

        # Discount factors: 1 / (1 + WACC)^year
        # Assume mid-year discounting (0.5, 1.5, 2.5, etc.)
        years_from_now = np.arange(0.5, len(fcf_years) + 0.5, 1.0)
        discount_factors = 1 / (1 + wacc) ** years_from_now

        discount_series = pd.Series(discount_factors, index=fcf_years)
        notes.append(f"Calculated discount factors using mid-year convention")

        return discount_series

    def _calculate_terminal_value(self, projections: ProjectedStatements,
                                  assumptions: DCFAssumptions, wacc: float,
                                  forecast_years: int, notes: List[str]) -> Tuple[float, float]:
        """Calculate terminal value using perpetual growth model"""

        # Get final year FCF
        final_year_fcf = projections.cash_flow['Free Cash Flow'].iloc[-1]

        # Apply terminal growth rate
        terminal_fcf = final_year_fcf * (1 + assumptions.terminal_growth_rate)

        # Terminal value = Terminal FCF / (WACC - Terminal growth rate)
        terminal_value = terminal_fcf / \
            (wacc - assumptions.terminal_growth_rate)

        # Discount terminal value to present value
        terminal_discount_factor = 1 / \
            (1 + wacc) ** (forecast_years + 0.5)  # Mid-year convention
        pv_terminal_value = terminal_value * terminal_discount_factor

        notes.append(f"Terminal value: {terminal_value:,.0f}")
        notes.append(f"PV of terminal value: {pv_terminal_value:,.0f}")
        notes.append(
            f"Terminal growth rate: {assumptions.terminal_growth_rate:.1%}")
        notes.append(f"Terminal FCF: {terminal_fcf:,.0f}")

        return terminal_value, pv_terminal_value

    def _calculate_equity_value(self, enterprise_value: float, projections: ProjectedStatements,
                                assumptions: DCFAssumptions, notes: List[str]) -> Tuple[float, float, float]:
        """Calculate equity value and share price from enterprise value"""

        # Start with enterprise value
        equity_value = enterprise_value

        # Add excess cash
        if assumptions.cash_adjustment != 0:
            equity_value += assumptions.cash_adjustment
            notes.append(
                f"Added excess cash: {assumptions.cash_adjustment:,.0f}")

        # Subtract net debt
        if assumptions.debt_adjustment != 0:
            equity_value -= assumptions.debt_adjustment
            notes.append(
                f"Subtracted net debt: {assumptions.debt_adjustment:,.0f}")

        # Subtract minority interest
        if assumptions.minority_interest != 0:
            equity_value -= assumptions.minority_interest
            notes.append(
                f"Subtracted minority interest: {assumptions.minority_interest:,.0f}")

        # Get shares outstanding
        if assumptions.shares_outstanding is not None:
            shares_outstanding = assumptions.shares_outstanding
            notes.append(
                f"Used provided shares outstanding: {shares_outstanding:,.0f}")
        else:
            # Use from projections (latest year)
            shares_col = 'Weighted Average Shares Outstanding'
            if shares_col in projections.income_statement.columns:
                shares_outstanding = projections.income_statement[shares_col].iloc[-1]
                notes.append(
                    f"Used projected shares outstanding: {shares_outstanding:,.0f}")
            else:
                # Default assumption
                shares_outstanding = 1_000_000  # 1 million shares
                notes.append(
                    f"Used default shares outstanding: {shares_outstanding:,.0f}")

        # Calculate share price
        share_price = equity_value / shares_outstanding

        notes.append(f"Enterprise value: {enterprise_value:,.0f}")
        notes.append(f"Equity value: {equity_value:,.0f}")
        notes.append(f"Share price: ${share_price:.2f}")

        return equity_value, share_price, shares_outstanding

    def sensitivity_analysis(self, projections: ProjectedStatements,
                             base_assumptions: DCFAssumptions,
                             sensitivity_ranges: Dict[str, List[float]]) -> pd.DataFrame:
        """
        Perform sensitivity analysis on key DCF assumptions

        Args:
            projections: Base projected statements
            base_assumptions: Base DCF assumptions
            sensitivity_ranges: Dict with parameter names and ranges to test

        Returns:
            DataFrame with sensitivity results
        """
        logger.info("Performing DCF sensitivity analysis")

        results = []

        for param_name, param_values in sensitivity_ranges.items():
            for param_value in param_values:
                # Create modified assumptions
                modified_assumptions = DCFAssumptions(
                    risk_free_rate=base_assumptions.risk_free_rate,
                    market_risk_premium=base_assumptions.market_risk_premium,
                    beta=base_assumptions.beta,
                    cost_of_debt=base_assumptions.cost_of_debt,
                    tax_rate=base_assumptions.tax_rate,
                    target_debt_ratio=base_assumptions.target_debt_ratio,
                    terminal_growth_rate=base_assumptions.terminal_growth_rate,
                    cash_adjustment=base_assumptions.cash_adjustment,
                    debt_adjustment=base_assumptions.debt_adjustment,
                    minority_interest=base_assumptions.minority_interest,
                    shares_outstanding=base_assumptions.shares_outstanding
                )

                # Modify the specific parameter
                setattr(modified_assumptions, param_name, param_value)

                # Calculate DCF with modified assumptions
                dcf_result = self.calculate_dcf_valuation(
                    projections, modified_assumptions)

                results.append({
                    'parameter': param_name,
                    'value': param_value,
                    'share_price': dcf_result.share_price,
                    'enterprise_value': dcf_result.enterprise_value,
                    'wacc': dcf_result.wacc
                })

        return pd.DataFrame(results)

    def two_way_sensitivity(self, projections: ProjectedStatements,
                            base_assumptions: DCFAssumptions,
                            param1: str, param1_range: List[float],
                            param2: str, param2_range: List[float]) -> pd.DataFrame:
        """
        Perform two-way sensitivity analysis (e.g., WACC vs Terminal Growth)

        Returns:
            DataFrame with param1 as index, param2 as columns, share prices as values
        """
        logger.info(f"Performing two-way sensitivity: {param1} vs {param2}")

        results = np.zeros((len(param1_range), len(param2_range)))

        for i, val1 in enumerate(param1_range):
            for j, val2 in enumerate(param2_range):
                # Create modified assumptions
                modified_assumptions = DCFAssumptions(
                    risk_free_rate=base_assumptions.risk_free_rate,
                    market_risk_premium=base_assumptions.market_risk_premium,
                    beta=base_assumptions.beta,
                    cost_of_debt=base_assumptions.cost_of_debt,
                    tax_rate=base_assumptions.tax_rate,
                    target_debt_ratio=base_assumptions.target_debt_ratio,
                    terminal_growth_rate=base_assumptions.terminal_growth_rate,
                    cash_adjustment=base_assumptions.cash_adjustment,
                    debt_adjustment=base_assumptions.debt_adjustment,
                    minority_interest=base_assumptions.minority_interest,
                    shares_outstanding=base_assumptions.shares_outstanding
                )

                # Modify parameters
                setattr(modified_assumptions, param1, val1)
                setattr(modified_assumptions, param2, val2)

                # Calculate DCF
                dcf_result = self.calculate_dcf_valuation(
                    projections, modified_assumptions)
                results[i, j] = dcf_result.share_price

        # Create DataFrame with proper labels
        sensitivity_df = pd.DataFrame(
            results,
            index=[f"{param1}={val:.2%}" if param1.endswith(
                'rate') else f"{param1}={val:.2f}" for val in param1_range],
            columns=[f"{param2}={val:.2%}" if param2.endswith(
                'rate') else f"{param2}={val:.2f}" for val in param2_range]
        )

        return sensitivity_df

    def monte_carlo_simulation(self, projections: ProjectedStatements,
                               base_assumptions: DCFAssumptions,
                               parameter_distributions: Dict[str, Dict[str, float]],
                               num_simulations: int = 1000) -> pd.DataFrame:
        """
        Perform Monte Carlo simulation on DCF valuation

        Args:
            projections: Base projections
            base_assumptions: Base assumptions
            parameter_distributions: Dict with parameter names and distribution parameters
                e.g., {'wacc': {'mean': 0.10, 'std': 0.02}, 'terminal_growth_rate': {'mean': 0.025, 'std': 0.005}}
            num_simulations: Number of Monte Carlo iterations

        Returns:
            DataFrame with simulation results
        """
        logger.info(
            f"Running Monte Carlo simulation with {num_simulations} iterations")

        results = []

        for i in range(num_simulations):
            # Create modified assumptions with random parameters
            modified_assumptions = DCFAssumptions(
                risk_free_rate=base_assumptions.risk_free_rate,
                market_risk_premium=base_assumptions.market_risk_premium,
                beta=base_assumptions.beta,
                cost_of_debt=base_assumptions.cost_of_debt,
                tax_rate=base_assumptions.tax_rate,
                target_debt_ratio=base_assumptions.target_debt_ratio,
                terminal_growth_rate=base_assumptions.terminal_growth_rate,
                cash_adjustment=base_assumptions.cash_adjustment,
                debt_adjustment=base_assumptions.debt_adjustment,
                minority_interest=base_assumptions.minority_interest,
                shares_outstanding=base_assumptions.shares_outstanding
            )

            # Apply random variations
            for param_name, distribution in parameter_distributions.items():
                if 'mean' in distribution and 'std' in distribution:
                    # Normal distribution
                    random_value = np.random.normal(
                        distribution['mean'], distribution['std'])
                    setattr(modified_assumptions, param_name, random_value)

            # Calculate DCF
            try:
                dcf_result = self.calculate_dcf_valuation(
                    projections, modified_assumptions)
                results.append({
                    'iteration': i + 1,
                    'share_price': dcf_result.share_price,
                    'enterprise_value': dcf_result.enterprise_value,
                    'wacc': dcf_result.wacc,
                    'terminal_growth_rate': modified_assumptions.terminal_growth_rate
                })
            except Exception as e:
                logger.warning(f"Simulation {i+1} failed: {str(e)}")
                continue

        return pd.DataFrame(results)

    def generate_dcf_report(self, dcf_results: DCFResults,
                            output_path: str = "data/dcf_valuation_report.txt") -> None:
        """Generate comprehensive DCF valuation report"""

        report_lines = [
            f"DCF Valuation Report for {dcf_results.ticker}",
            "=" * 60,
            f"Valuation Date: {dcf_results.valuation_date.strftime('%Y-%m-%d')}",
            f"Currency: {dcf_results.currency}",
            "",
            "VALUATION SUMMARY",
            "-" * 30,
            f"Share Price: ${dcf_results.share_price:.2f}",
            f"Enterprise Value: {dcf_results.enterprise_value:,.0f}",
            f"Equity Value: {dcf_results.equity_value:,.0f}",
            f"Shares Outstanding: {dcf_results.shares_outstanding:,.0f}",
            "",
            "DCF COMPONENTS",
            "-" * 20,
            f"PV of Forecast FCF: {dcf_results.pv_forecast_fcf:,.0f}",
            f"Terminal Value: {dcf_results.terminal_value:,.0f}",
            f"PV of Terminal Value: {dcf_results.pv_terminal_value:,.0f}",
            f"Terminal Value %: {dcf_results.pv_terminal_value/dcf_results.enterprise_value:.1%}",
            "",
            "COST OF CAPITAL",
            "-" * 20,
            f"WACC: {dcf_results.wacc:.2%}",
            f"Cost of Equity: {dcf_results.cost_of_equity:.2%}",
            f"After-tax Cost of Debt: {dcf_results.after_tax_cost_of_debt:.2%}",
            "",
            "KEY ASSUMPTIONS",
            "-" * 20,
            f"Risk-free Rate: {dcf_results.dcf_assumptions.risk_free_rate:.2%}",
            f"Market Risk Premium: {dcf_results.dcf_assumptions.market_risk_premium:.2%}",
            f"Beta: {dcf_results.dcf_assumptions.beta:.2f}",
            f"Terminal Growth Rate: {dcf_results.dcf_assumptions.terminal_growth_rate:.2%}",
            f"Target Debt Ratio: {dcf_results.dcf_assumptions.target_debt_ratio:.1%}",
            "",
            "PROJECTED FREE CASH FLOWS",
            "-" * 30
        ]

        # Add FCF projections
        for year, fcf in dcf_results.forecast_fcf.items():
            pv_fcf = dcf_results.pv_fcf_by_year[year]
            discount_factor = dcf_results.discount_factors[year]
            report_lines.append(
                f"{year}: FCF={fcf:,.0f}, PV={pv_fcf:,.0f}, DF={discount_factor:.3f}")

        report_lines.extend([
            "",
            "CALCULATION NOTES",
            "-" * 25
        ])

        for note in dcf_results.calculation_notes:
            report_lines.append(f"• {note}")

        with open(output_path, 'w') as f:
            f.write('\n'.join(report_lines))

        logger.info(f"DCF report saved to {output_path}")


# Example usage and testing functions
def main():
    """Example usage of DCF valuation"""

    from .data_fetch import DataFetcher
    from .data_clean import DataCleaner
    from .statement_linker import StatementLinker
    from .projections import ProjectionEngine, ProjectionAssumptions

    # Create sample data pipeline
    fetcher = DataFetcher(data_source="placeholder")
    raw_data = fetcher.fetch_company_data("NVDA", years=3)

    cleaner = DataCleaner()
    clean_data = cleaner.clean_financial_data(raw_data)

    linker = StatementLinker()
    historical_data = linker.create_linked_model(clean_data)

    # Create projections
    projection_assumptions = ProjectionAssumptions()
    projection_engine = ProjectionEngine()
    projections = projection_engine.project_statements(
        historical_data, projection_assumptions)

    # Perform DCF valuation
    dcf_assumptions = DCFAssumptions(
        risk_free_rate=0.025,
        market_risk_premium=0.06,
        beta=1.5,
        terminal_growth_rate=0.025
    )

    dcf_engine = DCFValuation()
    dcf_results = dcf_engine.calculate_dcf_valuation(
        projections, dcf_assumptions)

    print(f"\nDCF Valuation Results for {dcf_results.ticker}")
    print(f"Share Price: ${dcf_results.share_price:.2f}")
    print(f"Enterprise Value: {dcf_results.enterprise_value:,.0f}")
    print(f"WACC: {dcf_results.wacc:.2%}")

    # Generate report
    dcf_engine.generate_dcf_report(dcf_results)

    # Sensitivity analysis
    sensitivity_ranges = {
        'wacc': [0.08, 0.09, 0.10, 0.11, 0.12],
        'terminal_growth_rate': [0.015, 0.020, 0.025, 0.030, 0.035]
    }

    sensitivity_results = dcf_engine.sensitivity_analysis(
        projections, dcf_assumptions, sensitivity_ranges)
    print("\nSensitivity Analysis (sample):")
    print(sensitivity_results.head())


if __name__ == "__main__":
    main()
